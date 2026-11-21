"""The closed-loop server (task B1) returns what a direct search returns, for every policy
kind, never has more requests in flight than users, and stops sending at its time limit."""
import numpy as np
import pytest

from budget_beam import _core
from budget_beam.metrics import tie_aware_recall
from budget_beam.policies import OneShot


def _specs(ws):
    specs = dict(ws.specs())
    specs["one_shot_cap128"] = OneShot(ws.config.search, ws.models, max_list=128)
    return specs


def _in_flight(out, n):
    times = np.r_[out["send"][:n], out["finish"][:n]]
    step = np.r_[np.ones(n, np.int64), -np.ones(n, np.int64)]
    return int(np.cumsum(step[np.lexsort((step, times))]).max())


@pytest.mark.parametrize("clients", [1, 3])
def test_closed_loop_matches_direct_search(any_workspace, clients):
    ws = any_workspace
    queries = np.ascontiguousarray(ws.bundle.test, np.float32)
    which = np.random.default_rng(3).integers(0, len(queries), 600).astype(np.int32)
    for name, spec in _specs(ws).items():
        knob = spec.knobs()[len(spec.knobs()) // 2]
        schedule, policy = spec.schedule(knob), spec.build(knob)
        out = _core.serve_closed(ws.graph.core, queries, which, schedule, policy, 10, 2,
                                 clients)
        direct = _core.search(ws.graph.core, queries, schedule, policy, 10, 2)
        assert out["n_sent"] == len(which), name
        for key in ("ids", "stop_stage", "final_list", "work", "dists"):
            assert np.array_equal(out[key], direct[key][which]), (name, key)
        assert np.all(out["start"] >= out["send"]) and np.all(out["finish"] >= out["start"])
        assert set(np.unique(out["client"])) <= set(range(clients))
        assert _in_flight(out, len(which)) <= clients, name
        # each user's requests one after another: the next is sent after the answer
        for c in range(clients):
            mine = np.flatnonzero(out["client"] == c)
            assert np.all(out["send"][mine[1:]] >= out["finish"][mine[:-1]]), name


def test_closed_loop_stops_sending_at_its_time_limit(workspace):
    queries = np.ascontiguousarray(workspace.bundle.test, np.float32)
    which = np.zeros(10_000_000, np.int32)
    out = _core.serve_closed(workspace.graph.core, queries, which, [64], None, 10, 2, 4,
                             seconds=0.05)
    n = out["n_sent"]
    assert 0 < n < len(which)
    assert out["send"][:n].max() < 0.05 and np.all(out["send"][n:] == -1)
    assert np.all(out["client"][n:] == -1)


def test_answer_distances_are_the_search_distances(any_workspace):
    ws = any_workspace
    queries = np.ascontiguousarray(ws.bundle.test, np.float32)
    which = np.random.default_rng(5).integers(0, len(queries), 300).astype(np.int32)
    direct = _core.search(ws.graph.core, queries, [96], None, 10, 2)
    ids = direct["ids"][which]
    got = _core.answer_distances(ws.graph.core, queries, which, ids, 2)
    assert np.array_equal(got, direct["dists"][which])
    recall = tie_aware_recall(got, ws.bundle.kth_test[which])
    assert np.array_equal(recall, tie_aware_recall(direct["dists"][which],
                                                   ws.bundle.kth_test[which]))
    with pytest.raises(ValueError):
        _core.answer_distances(ws.graph.core, queries, which, np.full_like(ids, ws.graph.core.n))
    with pytest.raises(ValueError):
        _core.serve_closed(ws.graph.core, queries, which, [64], None, 10, 2, 0)
