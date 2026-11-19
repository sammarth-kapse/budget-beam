"""Overhead and cost of the method: model calls, the instrumented pass, the cost step."""
import json

import numpy as np
import pytest

from budget_beam import _core, cli
from budget_beam.experiments.cost import run_cost
from budget_beam.model import train_models
from budget_beam.model.gbdt import FlatForest
from budget_beam.timing import KernelRun, instrumented_pass, time_runs

F = _core.NUM_FEATURES
HORIZONS = [1, 2, 4, 8]


def _gain_forest() -> FlatForest:
    """Predicts a gain of 1 for horizons 4 and 8 (log2 >= 2), and 0 otherwise."""
    return FlatForest(feature=np.array([F, -1, -1], np.int32),
                      threshold=np.array([1.5, 0, 0], np.float64),
                      left=np.array([1, -1, -1], np.int32),
                      right=np.array([2, -1, -1], np.int32),
                      value=np.array([0.0, 0.0, 1.0]), nan_left=np.ones(3, np.uint8),
                      roots=np.array([0], np.int32))


def _trace(n_stages: int, n: int = 3):
    feats = np.zeros((n, n_stages, F), np.float32)
    work = np.full((n, n_stages, 2), 100, np.uint32)
    return feats, work


@pytest.mark.parametrize("n_stages", [2, 3])
def test_budget_beam_counts_the_horizons_it_evaluates(n_stages):
    """Step mode stops evaluating at the first horizon worth the price."""
    forest = _gain_forest().core
    mult = np.full((n_stages, 4), 2.0, np.float32)  # extra work = ndist = 100
    feats, work = _trace(n_stages)
    cheap = _core.BudgetBeamPolicy(forest, HORIZONS, mult, 1e-3)  # gain / work = 0.01 passes
    dear = _core.BudgetBeamPolicy(forest, HORIZONS, mult, 1.0)    # nothing passes
    # horizon 4 is the third evaluated; every checkpoint but the last continues
    assert _core.model_calls(cheap, feats, work).tolist() == [3 * (n_stages - 1)] * 3
    assert _core.model_calls(dear, feats, work).tolist() == [4] * 3  # all four, then stop
    jump = _core.BudgetBeamPolicy(forest, HORIZONS, mult, 1e-3, True)
    assert _core.model_calls(jump, feats, work).tolist() == [4] * 3  # jumps to the end
    capped = _core.BudgetBeamPolicy(forest, HORIZONS, mult, 1e-3, False, 1.0, 0)
    assert _core.model_calls(capped, feats, work).tolist() == [0] * 3


def test_model_calls_of_every_rule(workspace):
    specs, test = workspace.specs(), workspace.test
    last = len(workspace.config.grid)
    for name, spec in specs.items():
        knob = spec.knobs()[len(spec.knobs()) // 2]
        calls = spec.model_calls(test, knob)
        if name in ("fixed", "patience"):
            assert not calls.any()
        elif name in ("one_shot", "one_shot_staged"):
            assert (calls == 1).all()
        elif name == "recall_target":  # one call per checkpoint before the last stage
            assert np.array_equal(calls, np.minimum(spec.stops(test, knob) + 1, last - 1))
        else:
            stops = spec.stops(test, knob)
            checks = np.minimum(stops + 1, last - 1)
            assert np.all(calls >= checks) and np.all(calls <= 4 * checks)


@pytest.mark.parametrize("name", ["fixed", "one_shot", "one_shot_staged", "recall_target",
                                  "patience", "budget_beam"])
def test_instrumented_pass_takes_the_timed_path(any_k_workspace, name):
    """The probed loop is a copy of the timed one: same stops, work, policy calls."""
    ws = any_k_workspace
    spec = ws.specs()[name]
    knob = spec.knobs()[len(spec.knobs()) // 2]
    picked = ws.half_b[:120]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    run = KernelRun(spec.schedule(knob), spec.build(knob))
    timed = time_runs(ws.graph, queries, kth, {name: run}, ws.config.k, reps=1, warmup=5)[name]
    probe = instrumented_pass(ws.graph, queries, run, ws.config.k, warmup=5)
    assert np.array_equal(probe["final_list"], timed["final_list"])
    assert np.array_equal(probe["ndist"], timed["ndist"])
    assert np.array_equal(probe["nexp"], timed["nexp"])
    assert np.array_equal(probe["n_checks"], timed["n_checks"])
    assert np.array_equal(probe["model_calls"], spec.model_calls(ws.test.subset(picked), knob))
    assert np.all(probe["feature_s"] >= 0) and np.all(probe["policy_s"] >= 0)
    assert np.all(probe["feature_s"] + probe["policy_s"] <= probe["seconds"])
    if name == "fixed":
        assert not probe["feature_s"].any() and not probe["policy_s"].any()
    else:
        assert probe["policy_s"].sum() > 0 and probe["feature_s"].sum() > 0


def test_train_models_reports_each_fit(workspace):
    timings = {}
    train_models(workspace.train.subset(np.arange(300)), workspace.config.search,
                 timings=timings, n_estimators=5)
    assert set(timings) == {"gain", "recall", "need"} and min(timings.values()) > 0


def test_cost_step_measures_and_reproduces_the_caches(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = run_cost(workspace)
    record = json.loads((workspace.config.results_dir / "cost" / "method.json").read_text())
    assert record["n_train_queries"] == len(workspace.bundle.train)
    assert record["n_calibration_queries"] == len(workspace.half_a)
    assert all(record["reproduces_cache"].values())
    assert set(record["seconds"]) == {
        "ground_truth_train", "ground_truth_calibration", "trace_train", "trace_calibration",
        "fixed_calibration", "train_gain", "train_recall", "train_need"}
    assert min(record["seconds"].values()) > 0
    gain = record["models"]["gain"]
    assert gain["trees"] == 30 and gain["leaves"] <= 30 * 15 and gain["bytes"] > 0
    assert record["git_sha"] and "config" in record
    table = cli.format_table("cost", rows)
    assert "cost: model size" in table and "ground_truth_train" in table


@pytest.mark.parametrize("name", ["fixed", "one_shot", "one_shot_staged", "recall_target",
                                  "patience", "budget_beam"])
def test_instrumented_stages_follow_the_trace(workspace, name):
    """The per-checkpoint clocks (task U1) take the timed path: the same stop and work as
    run_pass, every checkpoint's work equals the cached trace's, and times only grow."""
    ws = workspace
    spec = ws.specs()[name]
    knob = spec.knobs()[len(spec.knobs()) // 2]
    session = _core.TimedSearch(ws.graph.core, ws.config.k, ws.config.grid[-1])
    for row in ws.half_b[:40]:
        query = np.ascontiguousarray(ws.bundle.test[[row]], np.float32)
        timed = session.run_pass(query, spec.schedule(knob), spec.build(knob))
        out = session.run_instrumented_stages(query, spec.schedule(knob), spec.build(knob))
        assert out["final_list"] == timed["final_list"][0]
        assert (out["ndist"], out["nexp"]) == tuple(timed["work"][0])
        assert out["n_checks"] == timed["n_checks"][0]
        s = out["stage_seconds"]
        assert len(s) and np.all(np.diff(s) >= 0) and s[-1] <= out["seconds"]
        if len(spec.schedule(knob)) == len(ws.config.grid):  # staged: checkpoints = grid
            trace = ws.test.subset(np.array([row]))
            assert np.array_equal(out["stage_work"], trace.work[0, out["stage"]])
    plain = session.run_instrumented_stages(query, list(ws.config.grid), None)
    assert plain["stage"].tolist() == list(range(len(ws.config.grid)))
    assert plain["feature_s"] == 0 and plain["policy_s"] == 0
