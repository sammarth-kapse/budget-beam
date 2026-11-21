"""The Load Test endpoints (task B1, part D): read-only, with or without the live search,
never an npz file, never an experiment loaded; strict names, 404 otherwise."""
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.server import main as server
from app.server.engine import EXPERIMENTS, Engine
from demo import realload as R
from demo.load import REPO
from demo.loadplan import Plan
from demo.loadrec import recorded
from demo.loadview import run_view


def fake_quiet(when):
    return {"when": when, "ok_to_start": True, "not_ok_because": [], "load_average_1m": 0.5,
            "busy_processes": [], "running": {}}


@pytest.fixture(scope="module")
def clients(demo_ws, tmp_path_factory):
    base = tmp_path_factory.mktemp("lt")
    web, data = base / "dist", base / "data" / "demo"
    web.mkdir()
    data.mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>app</title>")
    plan = Plan(experiment="demo_unit", target=0.95, workers=2, load_gain=0.0,
                methods=("fixed",), levels=(0.5,), clients=(1,), warmup=0.02, seconds=0.05,
                closed_seconds=0.05, repeats=1, idle=0.0, run_id="r1")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(R.M, "CAPACITY_N", 2000)
        folder = R.run(demo_ws, plan, progress=lambda s: None, root=base / "data" / "app" /
                       "loadtest", quiet=fake_quiet)
    engine = Engine({k: (v, None) for k, v in EXPERIMENTS.items()})
    return (TestClient(server.create_app(data, engine, web=web)),
            TestClient(server.create_app(data, None, web=web)), engine, folder)


def test_recorded_runs_and_run_view_with_and_without_live(clients):
    live, off, engine, folder = clients
    for client in (live, off):
        assert client.get("/api/loadtest/recorded").json() == recorded(REPO)
        runs = client.get("/api/loadtest/runs").json()
        assert runs["schema"] == "bb.loadtest/1"
        assert [(r["exp"], r["run_id"], r["status"]) for r in runs["runs"]] == \
            [("demo_unit", "r1", "complete")]
        res = client.get("/api/loadtest/runs/demo_unit/r1")
        assert res.status_code == 200 and res.json() == json.loads(json.dumps(run_view(folder)))
        assert res.headers["cache-control"] == "no-store"
    assert engine.snapshot()["loaded"] is None and engine.snapshot()["loading"] is None


@pytest.mark.parametrize("path", ["/api/loadtest/runs/demo_unit/nope",
                                  "/api/loadtest/runs/nope/r1",
                                  "/api/loadtest/runs/demo_unit/r1/requests_0.npz",
                                  "/api/loadtest/runs/demo_unit/requests_0.npz",
                                  "/api/loadtest/runs/demo_unit/%2e%2e",
                                  "/api/loadtest/runs/..%2fdemo_unit/r1",
                                  "/api/loadtest/runs/demo.unit/r1", "/api/loadtest/nope"])
def test_anything_else_is_404(clients, path):
    live, off, _, _ = clients
    assert live.get(path).status_code == 404 and off.get(path).status_code == 404


# Task B2: the small live load run, end to end on the synthetic workspace.

@pytest.fixture(scope="module")
def live_app(demo_doc, demo_data, clients, tmp_path_factory):
    import yaml
    from demo.tests.conftest import CONFIG
    _, _, _, folder = clients
    path = tmp_path_factory.mktemp("live_cfg") / "demo_unit.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, "load": {"target": 0.95, "workers": 2,
                                                       "load_gain": 0.5}}))
    engine = Engine({"demo_unit": ("synthetic", path), "gist1m": ("GIST1M", None)})
    client = TestClient(server.create_app(demo_data / "demo", engine))
    assert client.post("/api/load", json={"experiment": "demo_unit"}).status_code == 202
    for _ in range(1200):
        state = client.get("/api/experiments").json()
        if state["loaded"] or state["error"]:
            break
        time.sleep(0.1)
    assert state["loaded"] == "demo_unit", state
    assert state["info"]["capabilities"]["loadtest_live"] is True
    return client, engine, run_view(folder)


class Gate:
    """A quiet check that blocks until released: the job then holds the search lock."""

    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()

    def __call__(self, when):
        self.entered.set()
        assert self.release.wait(30)
        return {**fake_quiet(when), "busy_processes": [{"name": "busy", "cpu_percent": 55.0,
                                                        "pid": 1}]}


def _wait(client, job, seen=None):
    for _ in range(1200):
        body = client.get(f"/api/loadtest/live/{job}").json()
        if seen is not None:
            seen.append(body["status"])
        if body["status"] in ("complete", "stopped", "failed"):
            return body
        time.sleep(0.05)
    raise AssertionError(body)


def test_live_job_end_to_end(live_app, demo_ws, monkeypatch):
    from demo import loadlive
    client, engine, stored = live_app
    monkeypatch.setattr(loadlive, "WARMUP_S", 0.05)
    monkeypatch.setattr(loadlive, "CAPACITY_S", 0.2)
    gate = Gate()
    engine.load_quiet = gate
    res = client.post("/api/loadtest/live", json={"experiment": "demo_unit", "seconds": 0.2})
    assert res.status_code == 202, res.json()
    job = res.json()["job"]
    assert res.json()["status"] in ("queued", "running")
    assert res.json()["request"]["methods"] == ["budget_beam", "budget_beam+load_control",
                                                "fixed"]
    assert gate.entered.wait(30)
    # the job holds the search lock: every search and a second job answer 409
    q = demo_ws.half_b[0]
    busy = {"error": "busy: a live load run is in progress"}
    assert client.get(f"/api/query?exp=demo_unit&target=0.95&query={q}").json() == busy
    assert client.get(f"/api/query?exp=demo_unit&target=0.95&query={q}").status_code == 409
    assert client.get(f"/api/walk?exp=demo_unit&target=0.95&query={q}").status_code == 409
    assert client.post("/api/search", json={"experiment": "demo_unit", "target": "0.95",
                                            "text": "x"}).status_code == 409
    assert client.post("/api/load", json={"experiment": "gist1m"}).status_code == 409
    assert client.post("/api/loadtest/live", json={"experiment": "demo_unit"}).status_code == 409
    running = client.get(f"/api/loadtest/live/{job}").json()
    assert running["status"] == "running" and running["phase"] == "quiet check"
    assert running["result"] is None
    seen = []
    gate.release.set()
    body = _wait(client, job, seen)
    assert body["status"] == "complete" and body["progress"] == 1.0, body["reason"]
    assert "running" in seen and seen[-1] == "complete"
    view = body["result"]
    # the same page-view shape as a stored run, plus the live block
    assert set(view) - set(stored) == {"live"} and set(stored) <= set(view)
    for key in ("open_loop", "closed_loop", "capacity", "ratios", "overload_rule"):
        assert set(stored[key]) <= set(view[key]), key
    point = view["open_loop"]["series"]["budget_beam"][0]
    assert set(point) == set(stored["open_loop"]["series"]["fixed"][0])
    assert set(view["runs"][0]) == set(stored["runs"][0])
    assert view["status"] == "complete" and view["label"] == \
        "live, this laptop, a few seconds, not a quiet machine"
    assert view["quiet"] is False and view["live"]["machine_looked_busy"] is True
    assert view["live"]["busy_because"] == ["busy at 55% CPU"]
    assert view["live"]["written_to_disk"] is False
    assert view["plan"]["levels"] == [0.5, 0.95, 1.2] and view["closed_loop"]["series"] == {
        m: [] for m in ("budget_beam", "budget_beam+load_control", "fixed")}
    assert view["closed_loop"]["reason"] == "not run: the live run is open loop only"
    assert len(view["runs"]) == 9
    for r in view["runs"]:
        assert r["kind"] == "open_loop"
        if r["method"] != "budget_beam+load_control":
            assert r["checks"]["live_equals_replay"].startswith("equal")
            assert r["measures"]["recall_gap_vs_fixed"] >= 0
    assert view["capacity"]["fixed"]["median_per_s"] > 0
    assert view["capacity"]["budget_beam"]["reason"].startswith("not run: the live run")
    assert view["ratios"]["capacity_vs_fixed"]["budget_beam"]["value"] is None
    # the lock is free again
    assert client.get(f"/api/query?exp=demo_unit&target=0.95&query={q}").status_code == 200


def test_live_job_stop_and_failed_check(live_app, monkeypatch):
    from demo import loadlive
    from demo import loadmeasure as M
    client, engine, _ = live_app
    monkeypatch.setattr(loadlive, "WARMUP_S", 0.05)
    monkeypatch.setattr(loadlive, "CAPACITY_S", 0.2)
    gate = Gate()
    engine.load_quiet = gate
    job = client.post("/api/loadtest/live", json={"experiment": "demo_unit",
                                                  "seconds": 0.2}).json()["job"]
    assert gate.entered.wait(30)
    res = client.post(f"/api/loadtest/live/{job}/stop")
    assert res.status_code == 202 and res.json()["stop_requested"] is True
    gate.release.set()
    body = _wait(client, job)
    assert body["status"] == "stopped" and body["reason"] == "stopped by request"
    assert body["result"]["status"] == "stopped" and body["result"]["runs"] == []
    assert client.post(f"/api/loadtest/live/{job}/stop").status_code == 200
    # a failed check ends the job as failed with the reason, and no numbers
    real = M.Served.check_method

    def broken(self, m):
        out = real(self, m)
        if m.id == "fixed" and self.expected:
            out["hits"] = out["hits"].copy() + 1
        return out

    monkeypatch.setattr(M.Served, "check_method", broken)
    engine.load_quiet = fake_quiet
    job = client.post("/api/loadtest/live", json={"experiment": "demo_unit",
                                                  "seconds": 0.2}).json()["job"]
    body = _wait(client, job)
    assert body["status"] == "failed" and "live equals replay" in body["reason"]
    assert body["result"] is None


@pytest.mark.parametrize("body,status,words", [
    ({"experiment": "demo_unit", "methods": ["fixed", "budget_beam", "one_shot",
                                             "one_shot_chosen", "budget_beam+load_control"]},
     422, "at most 4 methods"),
    ({"experiment": "demo_unit", "levels": [0.2, 0.4, 0.6, 0.8, 1.0]}, 422, "1 to 4 load levels"),
    ({"experiment": "demo_unit", "seconds": 6}, 422, "at most 5 s per run"),
    ({"experiment": "demo_unit", "methods": ["fixed", "budget_beam", "one_shot", "one_shot_chosen"],
      "levels": [0.5, 1.0, 1.5, 2.0], "seconds": 5}, 422, "the limit is about 60 s"),
    ({"experiment": "demo_unit", "levels": [3.0]}, 422, "at most 2"),
    ({"experiment": "demo_unit", "methods": ["budget_beam"]}, 422, "must include fixed"),
    ({"experiment": "demo_unit", "methods": ["nope", "fixed"]}, 422, "unknown methods"),
    ({"experiment": "demo_unit", "methods": "fixed"}, 400, "list"),
    ({"experiment": "gist1m"}, 409, "gist1m is not loaded"),
    ({"experiment": "nope"}, 400, "unknown experiment"),
    ({"methods": ["fixed"]}, 400, "experiment"),
])
def test_live_job_limits_and_refusals(live_app, body, status, words):
    client, _, _ = live_app
    res = client.post("/api/loadtest/live", json=body)
    assert res.status_code == status and words in res.json()["error"], res.json()


def test_live_job_needs_live_and_a_known_job(clients, live_app):
    _, off, _, _ = clients
    client, _, _ = live_app
    assert off.post("/api/loadtest/live", json={"experiment": "demo_unit"}).status_code == 503
    assert off.get("/api/loadtest/live/live-1").status_code == 503
    assert off.post("/api/loadtest/live/live-1/stop").status_code == 503
    assert client.get("/api/loadtest/live/live-000000-999").status_code == 404
    assert client.get("/api/loadtest/live/..%2fx").status_code == 404
