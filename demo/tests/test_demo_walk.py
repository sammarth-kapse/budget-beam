"""demo/walk.py: each method's walk is the checked live search's (stop, work, top-k),
every expansion is accounted for, and the picture is one deterministic projection.
The server's endpoint is tested in app/tests/test_server.py."""
import numpy as np
import pytest

from budget_beam import _core

import demo.walk as W
from demo.export import write
from demo.live import Live, LiveMismatch
from demo.methods import METHODS
from demo.wording import MATCHED_NOTE

from .conftest import CONFIG


@pytest.fixture(scope="module")
def live(demo_doc, demo_data, config_file):
    write(demo_doc, CONFIG["name"])
    return Live(CONFIG["name"], config_file, progress=lambda text: None)


@pytest.fixture(scope="module")
def walker(live):
    return W.Walker(live)


def _queries(live, n=3):
    return [int(i) for i in live.half_b[:n]]


def test_every_method_walks_where_the_checked_search_stops(live, walker):
    for key in ("0.95", "0.99"):
        for q in _queries(live):
            got = walker.walk(key, list(METHODS), test_index=q)
            answer = live.query(key, q)
            assert got["methods_requested"] == list(METHODS)
            adj, shown = live.ws.graph.adj, {n["id"] for n in got["nodes"]}
            for m in METHODS:
                w, checked = got["methods"][m], answer["methods"][m]
                if checked["stop"] is None:
                    assert w["status"] != "run" and w["expansions"] is None
                    continue
                stop = w["stop"]
                assert stop["final_list"] == checked["stop"]["stop"]
                assert (stop["dist"], stop["exp"]) == (checked["stop"]["dist"],
                                                       checked["stop"]["exp"])
                assert [r["id"] for r in w["topk"]["list"]] == \
                    [r["id"] for r in answer["results"][m]["list"]]
                steps = w["expansions"]
                assert len(steps) == w["n_expanded"] == stop["exp"]
                assert [s["step"] for s in steps] == list(range(1, len(steps) + 1))
                so_far = [w["start"]["dist"]] + [s["dist_so_far"] for s in steps]
                assert np.all(np.diff(so_far) >= 0) and so_far[-1] == stop["dist"]
                assert steps[-1]["hits_so_far"] == w["topk"]["hits"]
                assert steps[0]["discovered_by"] is None
                order = [s["node"] for s in steps]
                lists = {u: set(adj[u].tolist()) for u in order}
                for i, s in enumerate(steps):
                    assert s["node"] in shown
                    if i:  # the first earlier expansion whose neighbour list holds it
                        assert s["discovered_by"] == next(u for u in order[:i]
                                                          if s["node"] in lists[u])
                ends = [st["steps_end"] for st in w["stages"]]
                assert len(ends) == stop["stop_stage"] + 1
                for st in w["stages"]:
                    lo = ends[st["stage"] - 1] if st["stage"] else 0
                    assert all(x["stage"] == st["stage"] and x["phase"] == "stage"
                               for x in steps[lo:st["steps_end"]])
                if w["finish"]:
                    assert all(x["phase"] == "finish" and x["stage"] is None
                               for x in steps[w["finish"]["from_step"] - 1:])
                if m == "fixed_matched":
                    assert w["note"] == MATCHED_NOTE
            for e in got["exact"]["list"]:
                assert e["id"] in shown
            for u, v in got["edges"]:
                assert u in shown and v in shown and v in adj[u]
            assert got["projection"]["label"] == W.PROJECTION
            assert got["projection"]["fitted_on"] == len(got["nodes"])


def test_the_walk_is_deterministic_and_defaults_to_two_methods(live, walker):
    q = _queries(live, 1)[0]
    a, b = walker.walk("0.95", None, test_index=q), walker.walk("0.95", "", test_index=q)
    assert a == b and a["methods_requested"] == ["budget_beam", "fixed_matched"]
    assert walker.walk("0.95", "fixed_matched,budget_beam,budget_beam", test_index=q)[
        "methods_requested"] == ["fixed_matched", "budget_beam"]


def test_projection_signs_do_not_depend_on_row_order():
    rng = np.random.default_rng(3)
    x, q = rng.normal(size=(200, 16)).astype(np.float32), rng.normal(size=16)
    perm = rng.permutation(200)
    xy, qxy, share = W.project(x, q)
    xy_p, qxy_p, _ = W.project(x[perm], q)
    assert np.allclose(xy[perm], xy_p, atol=1e-9) and np.allclose(qxy, qxy_p, atol=1e-9)
    assert 0 < share[1] <= share[0] < 1


def test_refusals(live, walker, monkeypatch):
    q = _queries(live, 1)[0]
    with pytest.raises(ValueError, match="unknown method"):
        walker.walk("0.95", "budget_beam,nope", test_index=q)
    with pytest.raises(KeyError, match="not one of the test queries"):
        walker.walk("0.95", None, test_index=int(live.ws.half_a[0]))
    with pytest.raises(KeyError, match="not a curve target"):
        walker.walk("0.5", None, test_index=q)
    with pytest.raises(ValueError, match="not both"):
        walker.walk("0.95", None)

    class Shifted:  # a walk that ends one list size away from the checked search
        def __getattr__(self, name):
            return getattr(_core, name)

        @staticmethod
        def walk(*args, **kwargs):
            out = _core.walk(*args, **kwargs)
            return {**out, "final_list": out["final_list"] + 1}

    monkeypatch.setattr(W, "_core", Shifted())
    with pytest.raises(LiveMismatch, match="differs from the checked search"):
        walker.walk("0.95", None, test_index=q)


def test_capabilities_say_walk(live):
    assert live.capabilities()["walk"] is True
    for t in live.experiment_info()["targets"].values():
        assert t["matched_note"] == MATCHED_NOTE


def test_snapshots_end_at_the_checked_stop_in_step_order(live, walker):
    """For every policy: the final snapshot is the checked search's top-k at its stop, the
    others close each completed stage in step order, and every id has coordinates."""
    grid, seen_provisional, seen_finish = list(live.grid), False, False
    for key in ("0.95", "0.99"):
        for q in _queries(live):
            got = walker.walk(key, list(METHODS), test_index=q)
            answer = live.query(key, q)
            xy = {n["id"]: (n["x"], n["y"]) for n in got["nodes"]}
            assert "snapshots" in got["fields"]
            for m in METHODS:
                w = got["methods"][m]
                if w["status"] != "run":
                    assert w["snapshots"] is None
                    continue
                snaps, stop = w["snapshots"], w["stop"]
                final = snaps[-1]
                assert final["kind"] == "final"
                assert [s["kind"] for s in snaps[:-1]] == ["provisional"] * (len(snaps) - 1)
                assert [r["id"] for r in final["ranked"]] == \
                    [r["id"] for r in answer["results"][m]["list"]]
                assert final["ranked"] == w["topk"]["list"]
                assert (final["after_step"], final["dist_so_far"], final["list_size"]) == \
                    (stop["exp"], stop["dist"], stop["final_list"])
                assert final["hits"] == w["topk"]["hits"]
                steps = [s["after_step"] for s in snaps]
                assert steps == sorted(steps) and steps[-1] == w["n_expanded"]
                stages = w["stages"]
                if w["finish"]:
                    seen_finish = True
                    assert final["stage"] is None and final["phase"] == "finish"
                    assert len(snaps) == len(stages) + 1
                else:
                    assert final["stage"] == stop["stop_stage"] and final["phase"] == "stage"
                    assert len(snaps) == len(stages)
                for snap, st in zip(snaps, stages):
                    assert (snap["stage"], snap["list_size"], snap["after_step"],
                            snap["dist_so_far"], snap["hits"]) == \
                        (st["stage"], st["list_size"], st["steps_end"], st["dist_end"],
                         st["hits_end"])
                    i = snap["after_step"]
                    if i:
                        assert w["expansions"][i - 1]["dist_so_far"] == snap["dist_so_far"]
                        assert w["expansions"][i - 1]["hits_so_far"] == snap["hits"]
                if len(w["rule"]["schedule"]) == 1:  # fixed ef and the oracle
                    assert len(snaps) == 1
                seen_provisional |= len(snaps) > 1
                for snap in snaps:
                    assert all(r["id"] in xy for r in snap["ranked"])
                    assert [r["rank"] for r in snap["ranked"]] == \
                        list(range(1, len(snap["ranked"]) + 1))
                    if snap["phase"] == "stage" and snap["list_size"] in grid:
                        s = grid.index(snap["list_size"])
                        cached = live.ws.test.subset(np.array([q]))
                        assert sorted(r["id"] for r in snap["ranked"]) == \
                            sorted(int(i) for i in cached.ids[0, s] if i >= 0)
            assert got["projection"]["fitted_on"] == len(got["nodes"])
    assert seen_provisional and seen_finish


def test_a_snapshot_that_disagrees_with_the_walk_is_refused(live, walker, monkeypatch):
    q = _queries(live, 1)[0]

    class Reversed:  # a plain search whose top-k comes back in another order
        def __getattr__(self, name):
            return getattr(_core, name)

        @staticmethod
        def search(*args, **kwargs):
            out = _core.search(*args, **kwargs)
            return {**out, "ids": out["ids"][:, ::-1].copy()}

    monkeypatch.setattr(W, "_core", Reversed())
    with pytest.raises(LiveMismatch, match="traces|final snapshot|hits"):
        walker.walk("0.95", "fixed_matched", test_index=q)
