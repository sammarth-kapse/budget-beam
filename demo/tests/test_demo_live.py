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
    with pytest.raises(KeyError, match="not a half-B query"):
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
    assert np.all(np.diff(path["stage_us"]) >= 0) and path["runs"] == PROBE_RUNS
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
