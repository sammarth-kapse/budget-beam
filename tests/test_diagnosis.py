"""Task M0's diagnosis: the decomposition must match the policy it explains."""
import numpy as np

from budget_beam import diagnosis as dg
from budget_beam.experiments.diagnose import TARGETS, run_diagnose
from budget_beam.policies import oracle_outcome


def _parts(ws):
    traces = ws.test.subset(ws.half_a)
    x = dg.gain_inputs(traces, ws.config.horizons, ws.models.work_mult)
    return traces, dg.predicted_gain(ws.models.gain, x)


def test_rebuilt_scores_equal_the_cpp_budget_beam_scores(workspace):
    traces, pred = _parts(workspace)
    spec = workspace.specs()["budget_beam"]
    ours = dg.scores(pred, dg.expected_extra(traces, workspace.models.work_mult))
    cpp = spec._scores(traces, lambda: spec.build(1.0))
    last = traces.recall.shape[1] - 1  # the live loop always stops at the last checkpoint
    assert np.allclose(ours[:, :last], cpp[:, :last], rtol=1e-5, atol=1e-12)
    for price in (1e-3, 1e-4, 3e-5, 1e-5):
        same = dg.stops(ours, price) == spec.stops(traces, price)
        assert same.mean() > 0.999


def test_true_gain_and_own_work_over_every_horizon_is_the_oracle(workspace):
    traces = workspace.test.subset(workspace.half_a)
    every = tuple(range(1, traces.recall.shape[1]))
    score = dg.scores(dg.true_gain(traces, every), dg.own_extra(traces, every))
    rows = np.arange(len(traces))
    for price in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
        greedy = dg.stops(score, price)
        oracle = oracle_outcome(traces, price)
        value = traces.recall[rows, greedy] - price * traces.ndist[rows, greedy]
        best = oracle.recall - price * oracle.ndist
        assert np.allclose(value, best, atol=1e-5)  # ties may stop at a later equal stage


def test_stop_groups_split_the_loss_exactly():
    rng = np.random.default_rng(0)
    from budget_beam.traces import Traces
    n, stages = 200, 6
    recall = np.sort(rng.integers(0, 11, (n, stages)) / 10, axis=1).astype(np.float32)
    work = np.cumsum(rng.integers(10, 100, (n, stages)), axis=1)
    traces = Traces(np.zeros((n, stages, 1), np.float32), np.zeros((n, stages, 1), np.int32),
                    np.zeros((n, stages, 1), np.float32),
                    np.stack([work, work // 10], -1).astype(np.uint32), recall)
    price = 2e-3
    oracle = (traces.recall - price * traces.ndist).argmax(1)
    stop = rng.integers(0, stages, n)
    out = dg.stop_groups(traces, stop, oracle, price)
    assert np.isclose(sum(out[f"{g}_share"] for g in dg.GROUPS), 1.0)
    assert np.isclose(sum(out[f"{g}_loss_per_query"] for g in dg.GROUPS), out["loss_per_query"])
    assert np.isclose(out["loss_per_query"],
                      out["extra_dist_per_query"] + out["mismatch_per_query"])
    assert out["loss_per_query"] >= 0 and out["right_loss_per_query"] == 0


def test_the_oracle_on_the_current_grid_from_list_curves_equals_the_trace_oracle(workspace):
    traces = workspace.test.subset(workspace.half_a)
    from_lists = dg.grid_oracle(traces, workspace.config.grid)
    from_traces = dg.sweep_oracle(traces)
    assert np.array_equal(from_lists.stop, from_traces.stop)


def test_plateaus_count_gains_after_more_than_the_longest_horizon():
    from budget_beam.traces import Traces
    recall = np.array([[0.8, 0.8, 0.8, 0.8, 0.9, 1.0],    # gain after 4 flat stages
                       [0.9, 1.0, 1.0, 1.0, 1.0, 1.0]], np.float32)
    traces = Traces(np.zeros((2, 6, 1), np.float32), np.zeros((2, 6, 1), np.int32),
                    np.zeros((2, 6, 1), np.float32), np.zeros((2, 6, 2), np.uint32), recall)
    out = dg.plateaus(traces, 3)
    assert out["share_of_queries"] == 0.5 and np.isclose(out["recall_per_query"], 0.05)
    assert dg.plateaus(traces, 4)["share_of_queries"] == 0.0


def test_conditional_spearman_ignores_what_the_prediction_already_holds():
    rng = np.random.default_rng(0)
    used, unused = rng.normal(size=20000), rng.normal(size=20000)
    outcome = used + unused
    assert abs(dg.conditional_spearman(used, outcome, used)) < 0.15  # leftover within a bin
    assert dg.conditional_spearman(unused, outcome, used) > 0.8


def test_ranks_and_auc():
    assert dg.ranks(np.array([3.0, 1.0, 1.0, 2.0])).tolist() == [4.0, 1.5, 1.5, 3.0]
    assert dg.auc(np.array([0.1, 0.2, 0.9, 0.8]), np.array([0, 0, 1, 1])) == 1.0
    assert dg.auc(np.zeros(4), np.array([0, 1, 0, 1])) == 0.5
    assert dg.auc(np.zeros(3), np.zeros(3)) is None


def test_diagnose_step_writes_every_view(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    records = run_diagnose(workspace)
    kinds = {r["kind"] for r in records}
    assert kinds >= {"diagnosis_rules", "diagnosis_stops", "diagnosis_calibration_stage",
                     "diagnosis_calibration_horizon", "diagnosis_calibration_bin",
                     "diagnosis_work", "diagnosis_importance", "diagnosis_grid",
                     "diagnosis_scale", "diagnosis_plateau", "diagnosis_query_scale"}
    assert all(r["query_set"] == "half_a" for r in records)
    rules = {(r["target"], r["rule"]): r for r in records if r["kind"] == "diagnosis_rules"}
    for t in TARGETS:
        if np.isfinite(rules[(t, "oracle")]["dist_at_target"]):
            assert np.isclose(rules[(t, "oracle")]["oracle_share"], 1.0)
            assert np.isclose(rules[(t, "fixed")]["oracle_share"], 0.0)
    for r in records:
        if r["kind"] == "diagnosis_stops":
            assert r["loss_per_query"] >= -1e-9
            assert np.isclose(r["early_share"] + r["right_share"] + r["late_share"], 1.0)
    grid = [r for r in records if r["kind"] == "diagnosis_grid" and r["grid"] == "current"]
    assert all(np.isclose(r["oracle_vs_current_grid"], 1.0) for r in grid
               if np.isfinite(r["oracle_dist_at_target"]))
    assert (workspace.config.results_dir / "diagnose" / "rules_0.95_budget_beam.json").exists()
