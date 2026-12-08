"""demo/live.py: a live search that equals the export's replay (or an error, never a
number) on the synthetic space, any half-B query and nothing else, and the instrumented
pass's checkpoint times for the app's time axis. The server's own tests are in
app/tests/test_server.py."""
import json

import numpy as np
import pytest

from demo.export import write
from demo.live import MIN_RUNS, PROBE_RUNS, Live, LiveMismatch
from demo.methods import METHODS

from .conftest import CONFIG


@pytest.fixture(scope="module")
def exported(demo_doc, demo_data):
    write(demo_doc, CONFIG["name"])
    return demo_doc


@pytest.fixture(scope="module")
def live(exported, config_file):
    return Live(CONFIG["name"], config_file, progress=lambda text: None)


def test_live_equals_the_exported_replay(exported, live):
    key = next(k for k, t in exported["targets"].items() if t["picks"]["typical"])
    for q in exported["queries"][:6]:
        got = live.query(key, q["test_index"])
        assert got["matches_export"] is True and got["runs"] == MIN_RUNS
        assert got["decisions"] == q["decisions"][key] and got["path"] == q["path"]
        for m in METHODS:
            stored, run = q["rules"][key][m], got["methods"][m]
            assert (stored is None) == (run["stop"] is None), m
            if stored is not None:
                assert run["stop"] == stored
                t = run["time"]
                assert t["runs"] == MIN_RUNS and 0 < t["p10_ms"] <= t["median_ms"] <= t["p90_ms"]


def test_live_answers_any_half_b_query_and_refuses_others(demo_ws, live):
    stored = {q["test_index"] for q in live.export["queries"].values()}
    other = next(int(i) for i in np.sort(demo_ws.half_b) if int(i) not in stored)
    assert live.query("0.95", other)["matches_export"] is None
    with pytest.raises(KeyError, match="not one of the test queries"):
        live.query("0.95", int(demo_ws.half_a[0]))
    with pytest.raises(KeyError, match="not a curve target"):
        live.query("0.5", other)
    with pytest.raises(ValueError, match="at least 100"):
        live.query("0.95", other, runs=10)


def test_a_load_that_reads_other_rivals_than_the_export_is_refused(exported, config_file,
                                                                   demo_data):
    doc = json.loads(json.dumps(exported))
    doc["meta"]["rivals_error"] = None  # as if the export had read committed rival records
    write(doc, CONFIG["name"])
    try:
        with pytest.raises(LiveMismatch, match="tuned rivals"):
            Live(CONFIG["name"], config_file, progress=lambda text: None)
    finally:
        write(exported, CONFIG["name"])


def test_a_disagreement_is_an_error_never_a_number(exported, live):
    q = exported["queries"][0]
    key = next(iter(q["rules"]))
    tampered = json.loads(json.dumps(live.export["queries"][q["test_index"]]))
    tampered["rules"][key]["budget_beam"]["dist"] += 1
    saved = live.export["queries"][q["test_index"]]
    live.export["queries"][q["test_index"]] = tampered
    try:
        with pytest.raises(LiveMismatch, match="budget_beam"):
            live.query(key, q["test_index"])
    finally:
        live.export["queries"][q["test_index"]] = saved


def test_checkpoint_times_come_from_the_instrumented_pass(exported, live):
    """The path is the plain staged search over the whole grid on the cached trace; every
    run method has its own checkpoint times, ending at its checked stop."""
    q = exported["queries"][0]
    key = next(iter(q["rules"]))
    got = live.query(key, q["test_index"])
    probe = got["probe"]
    assert probe["runs"] == PROBE_RUNS and "instrumented pass" in probe["note"]
    path = probe["path"]
    assert path["list"] == list(live.grid) and path["dist"] == got["checkpoints"]["dist"]
    assert path["hits"] == got["checkpoints"]["hits"]
    assert path["runs"] == PROBE_RUNS and len(path["stage_us"]) == len(live.grid)
    # Each checkpoint is timed as its own block (UI-3c), so neighbouring checkpoints a few
    # microseconds apart can dip; a dip is kept as measured and named, never smoothed.
    dips = [f"L {live.grid[i]}" for i in range(1, len(live.grid))
            if path["stage_us"][i] < path["stage_us"][i - 1]]
    if dips:
        assert probe["path_note"] == ("checkpoint times measured separately; not monotone at "
                                      + ", ".join(dips))
    else:
        assert "path_note" not in probe
    for m, run in got["methods"].items():
        if run["stop"] is None:
            assert m not in probe["methods"], m
            continue
        p = probe["methods"][m]
        assert p["runs"] == PROBE_RUNS and p["stage_us"][-1] <= p["total_us"]
        assert p["p10_us"] <= p["total_us"] <= p["p90_us"]
        assert p["list"][-1] <= run["stop"]["stop"]


def test_an_instrumented_run_off_the_trace_is_refused(exported, live, monkeypatch):
    q = exported["queries"][0]
    key = next(iter(q["rules"]))
    real = live.session.run_instrumented_stages

    def shifted(query, schedule, policy):
        out = real(query, schedule, policy)
        if policy is None and len(schedule) > 1:
            out["stage_work"] = out["stage_work"] + 1
        return out

    class Session:  # the C++ object's attributes are read-only: wrap it
        def __init__(self, inner):
            self.inner = inner

        def __getattr__(self, name):
            return shifted if name == "run_instrumented_stages" else getattr(self.inner, name)

    monkeypatch.setattr(live, "session", Session(live.session))
    with pytest.raises(LiveMismatch, match="cached trace's path"):
        live.query(key, q["test_index"])


def test_ranked_results_are_the_checked_search_and_exact_reference(exported, live, demo_ws):
    """Every method's ranked list is its own checked search's top-k, sorted by distance,
    with the tie-aware hit count equal to its recall; the exact list is the bundle's."""
    q = exported["queries"][0]
    key = next(iter(exported["targets"]))
    got = live.query(key, q["test_index"])
    ws, i = demo_ws, q["test_index"]
    assert got["identity"] == {"kind": "held_out", "experiment": CONFIG["name"],
                               "target": got["target"], "test_index": i,
                               "population": "half_b", "benchmark": True}
    exact = got["exact"]
    ed = [(r["distance"], r["id"]) for r in exact["list"]]
    assert ed == sorted(ed)
    assert set(r["id"] for r in exact["list"]) == set(ws.bundle.gt_test[i].tolist())
    assert exact["kth_distance"] == pytest.approx(float(ws.bundle.kth_test[i]))
    for m, res in got["results"].items():
        stop = got["methods"][m]["stop"]
        assert res["recall"] == pytest.approx(stop["recall"]) and res["stop"] == stop["stop"]
        d = [r["distance"] for r in res["list"]]
        assert d == sorted(d) and [r["rank"] for r in res["list"]] == list(range(1, len(d) + 1))
        assert res["hits"] == sum(r["within_kth"] for r in res["list"])
    assert got["result_default"] == "budget_beam" and "budget_beam" in got["results"]
    assert got["text"]["status"] == "unavailable"  # the synthetic bundle has no text
    assert got["query_text"]["status"] == "unavailable"
    caps = live.capabilities()
    assert caps["held_out_ranked"] and caps["custom_text"]["status"] == "unavailable"


def test_custom_text_path_runs_every_method_with_its_own_exact_list(live, demo_ws,
                                                                    monkeypatch):
    """With an embedder stubbed to return a held-out vector, the typed path equals that
    query's held-out answer method by method and is labelled as not a benchmark query."""
    from demo.live import CustomUnavailable
    with pytest.raises(CustomUnavailable):
        live.custom("0.95", "anything")
    i = int(np.sort(demo_ws.half_b)[3])
    monkeypatch.setattr(live, "custom_status", lambda: {"status": "available"})
    monkeypatch.setattr(live, "_embed", lambda text: np.ascontiguousarray(
        demo_ws.bundle.test[[i]], np.float32))
    monkeypatch.setitem(live.ws.bundle.meta, "model", "stub")
    monkeypatch.setitem(live.ws.bundle.meta, "query_prefix", "stub: ")
    got = live.custom("0.95", "  a   typed query ")
    ref = live.query("0.95", i)
    assert got["identity"]["kind"] == "custom" and got["identity"]["benchmark"] is False
    assert got["identity"]["text"] == "a typed query" and got["test_index"] is None
    for m in ref["results"]:
        assert [r["id"] for r in got["results"][m]["list"]] == \
            [r["id"] for r in ref["results"][m]["list"]], m
        assert got["methods"][m]["stop"] == ref["methods"][m]["stop"], m
    assert [r["id"] for r in got["exact"]["list"]] == [r["id"] for r in ref["exact"]["list"]]
    with pytest.raises(ValueError):
        live.custom("0.95", "   ")
