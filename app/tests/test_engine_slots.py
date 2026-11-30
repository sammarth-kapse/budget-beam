"""Task UI-3 (4a): the live engine keeps its resident experiments (MS MARCO HNSW and NSG by
default) loaded, loads any other one into a single extra slot, and never times a live
search while an engine is loading. A fake loader stands in for `demo.live.load_timed`."""
import threading
import time

import pytest

from app.server import __main__ as cli
from app.server.engine import EXPERIMENTS, RESIDENT, Engine


class FakeLive:
    def __init__(self, experiment: str):
        self.experiment = experiment

    def experiment_info(self) -> dict:
        return {"experiment": self.experiment, "half_b_indices": [1, 2], "k": 10}

    def query(self, target, query, runs) -> dict:
        return {"experiment": self.experiment, "target": target, "test_index": query}


class Loader:
    """Counts loads; `gate`, when set, holds each load until released."""

    def __init__(self, gate: threading.Event | None = None):
        self.calls: list[str] = []
        self.gate = gate

    def __call__(self, experiment, config, progress):
        self.calls.append(experiment)
        progress("loading")
        if self.gate is not None:
            assert self.gate.wait(10)
        return FakeLive(experiment), 0.1


def engine(loader, resident=RESIDENT) -> Engine:
    return Engine({k: (v, None) for k, v in EXPERIMENTS.items()}, loader=loader,
                  resident=resident)


def settle(e: Engine) -> dict:
    for _ in range(500):
        state = e.snapshot()
        if not state["loading"] and not state["queued"]:
            return state
        time.sleep(0.01)
    raise AssertionError(f"still loading: {e.snapshot()}")


def test_the_default_resident_experiments_are_hnsw_and_nsg():
    assert RESIDENT == ("msmarco1m", "msmarco1m_nsg")


def test_both_resident_experiments_load_in_order_at_start_and_report_memory():
    loader = Loader()
    e = engine(loader)
    e.start()
    assert e.resident_ready.wait(5)
    state = settle(e)
    assert loader.calls == ["msmarco1m", "msmarco1m_nsg"]  # one after the other, in order
    assert state["ready"] == ["msmarco1m", "msmarco1m_nsg"] and state["resident"] == list(RESIDENT)
    assert state["loaded"] == "msmarco1m_nsg"  # the most recent, for older callers
    assert set(state["infos"]) == {"msmarco1m", "msmarco1m_nsg"}
    assert state["info"]["experiment"] == "msmarco1m_nsg"


def test_switching_between_the_resident_experiments_needs_no_load():
    loader = Loader()
    e = engine(loader)
    e.start()
    settle(e)
    for exp in ("msmarco1m", "msmarco1m_nsg", "msmarco1m", "msmarco1m_nsg"):
        assert e.load(exp)["ready"] == ["msmarco1m", "msmarco1m_nsg"]
        status, body = e.query(exp, "0.95", 1, 3)
        assert status == 200 and body["experiment"] == exp
    assert loader.calls == ["msmarco1m", "msmarco1m_nsg"]


def test_another_experiment_replaces_only_the_extra_slot():
    loader = Loader()
    e = engine(loader)
    e.start()
    settle(e)
    e.load("msmarco1m_vamana")
    assert settle(e)["ready"] == ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana"]
    e.load("msmarco1m_vamana_ssd")
    state = settle(e)
    assert state["ready"] == ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana_ssd"]
    assert e.query("msmarco1m_vamana", "0.95", 1, 3)[0] == 409  # evicted from the extra slot
    for exp in ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana_ssd"):
        assert e.query(exp, "0.95", 1, 3)[0] == 200
    assert loader.calls == ["msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana",
                            "msmarco1m_vamana_ssd"]


def test_a_live_search_waits_while_any_engine_loads():
    gate = threading.Event()
    loader = Loader(gate)
    e = engine(loader, resident=("msmarco1m",))
    e.start()
    gate.set()
    settle(e)
    gate.clear()
    e.load("gist1m")
    for _ in range(500):
        if loader.calls[-1:] == ["gist1m"]:
            break
        time.sleep(0.01)
    assert e.snapshot()["loading"] == "gist1m"
    assert e.query("gist1m", "0.95", 1, 3)[0] == 409  # its own engine is loading
    done: list = []
    worker = threading.Thread(target=lambda: done.append(e.query("msmarco1m", "0.95", 1, 3)))
    worker.start()
    time.sleep(0.2)
    assert not done  # waiting for gist1m's load: no timing during a load
    gate.set()
    worker.join(5)
    assert done and done[0][0] == 200
    assert settle(e)["ready"] == ["msmarco1m", "gist1m"]


def test_a_failed_resident_load_is_reported_and_does_not_block_the_others():
    def loader(experiment, config, progress):
        if experiment == "msmarco1m":
            raise RuntimeError("no cache")
        return FakeLive(experiment), 0.1
    e = engine(loader)
    e.start()
    assert e.resident_ready.wait(5)
    state = settle(e)
    assert state["ready"] == ["msmarco1m_nsg"]
    assert state["errors"] == {"msmarco1m": "RuntimeError: no cache"}


def test_no_resident_experiments_keeps_one_slot():
    loader = Loader()
    e = engine(loader, resident=())
    assert e.resident_ready.is_set()
    e.load("msmarco1m")
    settle(e)
    e.load("gist1m")
    assert settle(e)["ready"] == ["gist1m"]


def test_the_cli_loads_hnsw_and_nsg_by_default_and_refuses_unknown_ids(monkeypatch, tmp_path):
    from app.server import main as server
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("x")
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "msmarco1m.json").write_text("{}")
    monkeypatch.setattr(server, "WEB", web)
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    started: list = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(Engine, "start", lambda self: started.append(self.resident))
    cli.main(["--port", "8797"])
    assert started == [("msmarco1m", "msmarco1m_nsg")]
    cli.main(["--port", "8797", "--load", ""])
    assert started == [("msmarco1m", "msmarco1m_nsg")]  # '' loads nothing
    with pytest.raises(SystemExit, match="unknown experiment"):
        cli.main(["--port", "8797", "--load", "msmarco1m,nope"])
