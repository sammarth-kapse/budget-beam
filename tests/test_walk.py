"""_core.walk: one query searched exactly as _core.search searches it, with every
expansion logged (the app's search walk, round 2 Step 2)."""
import numpy as np
import pytest

from budget_beam import _core
from budget_beam.metrics import recall_limit
from budget_beam.policies import BudgetBeam

N_QUERIES = 40


def _knobs(spec) -> list:
    knobs = np.asarray(spec.knobs())
    picks = sorted({0, len(knobs) // 3, len(knobs) // 2, (2 * len(knobs)) // 3, len(knobs) - 1})
    return [knobs[i] for i in picks]


def _cases(ws):
    specs = dict(ws.specs())
    # path-dependent stops: a jumping Budget Beam skips checkpoints (run_query still
    # runs the skipped stages), and a growing price
    specs["budget_beam_jump"] = BudgetBeam(ws.config.search, ws.models, jump=True)
    specs["budget_beam_growth"] = BudgetBeam(ws.config.search, ws.models, price_growth=1.5)
    for name, spec in specs.items():
        for knob in _knobs(spec):
            yield name, spec, knob


def _check(ws, spec, knob, queries, limits):
    schedule, policy, k = spec.schedule(knob), spec.build(knob), ws.config.k
    batch = _core.search(ws.graph.core, queries, schedule, policy, k, 1)
    for i, q in enumerate(queries):
        w = _core.walk(ws.graph.core, q, schedule, policy, k, float(limits[i]))
        assert w["final_list"] == batch["final_list"][i]
        assert w["stop_stage"] == batch["stop_stage"][i]
        assert np.array_equal(w["work"], batch["work"][i])
        assert np.array_equal(w["ids"], batch["ids"][i])
        assert np.array_equal(w["dists"], batch["dists"][i])
        steps = len(w["expanded_ids"])
        assert steps == w["work"][1] and len(w["ndist"]) == len(w["hits"]) == steps + 1
        assert w["ndist"][-1] == w["work"][0] and np.all(np.diff(w["ndist"].astype(int)) >= 0)
        hits = int(np.sum(w["dists"] <= limits[i]))
        assert w["hits"][-1] == hits
        yield w, schedule


def test_walk_equals_search_for_every_policy_and_knob(any_workspace):
    ws = any_workspace
    queries = np.ascontiguousarray(ws.bundle.test[:N_QUERIES], np.float32)
    limits = recall_limit(ws.bundle.kth_test[:N_QUERIES])
    seen = {"finish": 0, "staged": 0}
    for name, spec, knob in _cases(ws):
        for w, schedule in _check(ws, spec, knob, queries, limits):
            stop, stage, end = w["stop_stage"], w["stage"], w["stage_end"]
            assert np.all(end[stop + 1:] == -1) and np.all(end[: stop + 1] >= 0)
            assert np.all(np.diff(end[: stop + 1]) >= 0)
            finished = w["final_list"] > schedule[stop]
            seen["finish"] += finished
            seen["staged"] += stop > 0
            if not finished:
                assert end[stop] == len(stage) and np.all(stage >= 0)
            else:
                assert np.all(stage[end[stop]:] == _core.WALK_FINISH_STAGE)
            for s in range(stop + 1):  # stage s is exactly its expansions
                lo = end[s - 1] if s else 0
                assert np.all(stage[lo:end[s]] == s), (name, knob, s)
    assert seen["finish"] and seen["staged"]  # both kinds of walk were exercised


def test_walk_steps_are_the_plain_search_order_and_the_traced_work(workspace):
    """A plain walk's expansions are expansion_order's; a full staged walk ends every
    stage at the trace's work at that checkpoint."""
    ws, k, grid = workspace, workspace.config.k, list(workspace.config.grid)
    for i in range(10):
        q = np.ascontiguousarray(ws.bundle.test[i], np.float32)
        limit = float(recall_limit(ws.bundle.kth_test[i:i + 1])[0])
        plain = _core.walk(ws.graph.core, q, [grid[-1]], None, k, limit)
        assert plain["expanded_ids"].tolist() == _core.expansion_order(ws.graph.core, q,
                                                                       grid[-1], k)
        staged = _core.walk(ws.graph.core, q, grid, None, k, limit)  # never stops early
        assert staged["expanded_ids"].tolist() == plain["expanded_ids"].tolist()
        end = staged["stage_end"]
        assert np.array_equal(end, ws.test.work[i, :, 1])
        assert np.array_equal(staged["ndist"][end], ws.test.work[i, :, 0])
        assert np.array_equal(staged["hits"][end], np.rint(ws.test.recall[i] * k))


def test_walk_refuses_bad_input(workspace):
    ws = workspace
    q = np.zeros(ws.graph.core.dim + 1, np.float32)
    with pytest.raises(ValueError, match="graph's dim"):
        _core.walk(ws.graph.core, q, [32], None, 10, 1.0)
    with pytest.raises(ValueError, match="at least k"):
        _core.walk(ws.graph.core, q[:-1], [4], None, 10, 1.0)
