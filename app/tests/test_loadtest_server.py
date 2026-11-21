"""The Load Test endpoints (task B1, part D): read-only, with or without the live search,
never an npz file, never an experiment loaded; strict names, 404 otherwise."""
import json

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


# Task B3: the small live load run was removed with the page's live panel.

@pytest.mark.parametrize("method,path", [("post", "/api/loadtest/live"),
                                         ("get", "/api/loadtest/live/live-1"),
                                         ("post", "/api/loadtest/live/live-1/stop")])
def test_the_retired_live_load_routes_are_gone(clients, method, path):
    live, off, engine, _ = clients
    for client in (live, off):
        res = getattr(client, method)(path, json={"experiment": "demo_unit"}) \
            if method == "post" else client.get(path)
        assert res.status_code == 404 and res.json() == {"error": "no such endpoint"}
    assert not hasattr(engine, "jobs") and not hasattr(engine, "busy")
