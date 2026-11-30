"""app/server: the loopback address only, no network pages, the exports and nothing else
from the data folder, records copied for the Overview, unknown experiments refused, and a
live search that equals the export's replay (or an error, never a number)."""
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.server import __main__ as cli
from app.server import main as server
from app.server.engine import EXPERIMENTS, Engine
from app.server.overview import (CURVE_GRAPHS, CURVE_TARGETS, SEPARATE_DESCRIPTION,
                                  SEPARATE_NOTE, TARGETS, overview)
from demo.wording import HEADLINE_GRAPHS
from demo.export import write
from demo.load import REPO

from .conftest import CONFIG


@pytest.fixture
def static(tmp_path):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    (web / "assets").mkdir(parents=True)
    data.mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>app</title>")
    (web / "assets" / "a.js").write_text("console.log(1)")
    (data / "gist1m.json").write_text('{"meta": 1}')
    (data / "msmarco1m.json").write_text('{"meta": 2}')
    (tmp_path / "data" / "secret.json").write_text("{}")
    (tmp_path / "secret.txt").write_text("no")
    engine = Engine({k: (v, None) for k, v in EXPERIMENTS.items()})
    return TestClient(server.create_app(data, engine, web=web)), TestClient(
        server.create_app(data, None, web=web))


def test_serves_the_app_the_exports_and_client_routes(static):
    client, _ = static
    assert client.get("/data/index.json").json() == {"exports": ["msmarco1m", "gist1m"],
                                                     "groups": [], "curated": [],
                                                     "replays": [], "results_only": {}}
    assert client.get("/data/gist1m.json").json() == {"meta": 1}
    assert client.get("/api/health").json() == {"app": "budget-beam", "live": True}
    for route in ("/", "/results", "/live", "/load-test", "/lab"):
        res = client.get(route)
        assert res.status_code == 200 and "<title>app</title>" in res.text, route
    assert client.get("/assets/a.js").text == "console.log(1)"


@pytest.mark.parametrize("path", ["/data/nope.json", "/data/../secret.json",
                                  "/data/%2e%2e/secret.json", "/data/demo.txt",
                                  "/%2e%2e/secret.txt", "/assets/../../secret.txt",
                                  "/assets/missing.js", "/api/nope"])
def test_serves_nothing_else(static, path):
    client, _ = static
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_no_pages_that_load_from_the_network(static, path):
    client, _ = static
    res = client.get(path)
    assert "swagger" not in res.text.lower() and "redoc" not in res.text.lower()
    assert "openapi" not in res.text.lower()


def test_without_live_search_the_api_says_so(static):
    _, off = static
    assert off.get("/api/experiments").status_code == 503
    assert off.post("/api/load", json={"experiment": "gist1m"}).status_code == 503
    assert off.get("/api/query?exp=gist1m&target=0.95&query=1").status_code == 503


def test_unknown_experiment_and_bad_requests_are_refused(static):
    client, _ = static
    assert client.post("/api/load", json={"experiment": "nope"}).status_code == 400
    assert client.post("/api/load", content=b"not json").status_code == 400
    assert client.get("/api/query?exp=nope&target=0.95&query=1").status_code == 400
    assert client.get("/api/query?exp=gist1m&target=0.95").status_code == 400
    res = client.get("/api/query?exp=gist1m&target=0.95&query=1")
    assert res.status_code == 409 and "not loaded" in res.json()["error"]


def test_main_binds_the_loopback_address(monkeypatch, tmp_path):
    bound = {}
    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("x")
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "msmarco1m.json").write_text("{}")
    monkeypatch.setattr(server, "WEB", web)
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kw: bound.update(kw))
    cli.main(["--port", "8799", "--no-live"])
    assert (bound["host"], bound["port"]) == ("127.0.0.1", 8799)
    cli.main(["--port", "8798", "--load", ""])  # live engine, nothing loaded at start
    assert bound["host"] == "127.0.0.1" and server.HOST == "127.0.0.1"
    assert Path.cwd() == REPO  # records are read from results/ under the repository root


def test_overview_copies_the_records():
    doc = overview(REPO)
    assert [e["id"] for e in doc["experiments"]] == list(HEADLINE_GRAPHS)
    # the SSD experiment is a separate, labelled row below the four, never in the headline
    assert [e["id"] for e in doc["separate"]] == ["msmarco1m_vamana_ssd"]
    assert doc["separate"][0]["in_headline"] is False and doc["separate"][0]["note"] == SEPARATE_NOTE
    assert doc["separate_note"] == SEPARATE_DESCRIPTION == ("A separate experiment, not part of "
                                                            "the headline range.")
    assert "not DiskANN" in SEPARATE_NOTE and "Nov 22" in SEPARATE_NOTE
    assert doc["separate"][0]["label"] == "MS MARCO 1M · Vamana · SSD, real reads"
    assert list(EXPERIMENTS) == list(HEADLINE_GRAPHS) + ["msmarco1m_vamana_ssd"]
    for e in doc["experiments"] + doc["separate"]:
        for row in e["rows"]:
            assert row["target"] in TARGETS
            bb = REPO / row["sources"][0]["path"]
            if not bb.exists():
                assert row["status"] == "no record"
                continue
            record = json.loads(bb.read_text())
            assert row["time_speedup"] == record["time_speedup"]
            assert row["dist_speedup_vs_fixed"] == record["dist_speedup_vs_fixed"]
            assert row["baseline"] == record["baseline"]
            rule = json.loads((REPO / row["sources"][1]["path"]).read_text())
            assert row["vs_rule"] == {"rival": rule["rival"], "ratio": rule["ratio"],
                                      "verdict": rule["verdict"]}


def test_overview_curves_copy_every_pareto_target():
    """Task UI-3 (3b): Budget Beam's record at every curve target on the MS MARCO graphs."""
    doc = overview(REPO)
    assert doc["curve_targets"] == list(CURVE_TARGETS) == [0.9, 0.92, 0.95, 0.97, 0.98, 0.99]
    assert [c["id"] for c in doc["curves"]] == list(CURVE_GRAPHS) == [
        "msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "msmarco1m_vamana_ssd"]
    for curve in doc["curves"]:
        assert curve["in_headline"] == (curve["id"] != "msmarco1m_vamana_ssd")
        assert [p["target"] for p in curve["points"]] == list(CURVE_TARGETS)
        for p in curve["points"]:
            path = REPO / p["source"]["path"]
            assert p["source"]["path"] == f"results/{curve['id']}/pareto/{p['target']}_budget_beam.json"
            if not path.exists():
                assert p["status"] == "no record"
                continue
            record = json.loads(path.read_text())
            assert p["status"] == ("recorded" if record["target_in_range"] else "out of range")
            assert p["time_speedup"] == record["time_speedup"]
            assert p["dist_speedup_vs_fixed"] == record["dist_speedup_vs_fixed"]
    point = {(c["id"], p["target"]): p for c in doc["curves"] for p in c["points"]}
    rounded = lambda r: [None if v is None else round(v, 3) for v in r]  # noqa: E731
    assert point["msmarco1m_vamana", 0.9]["status"] == "out of range"
    assert rounded(point["msmarco1m_vamana", 0.92]["time_speedup"]) == [1.004, None, None]
    assert rounded(point["msmarco1m_nsg", 0.99]["time_speedup"]) == [0.987, None, None]
    assert rounded(point["msmarco1m_vamana_ssd", 0.98]["time_speedup"]) == [1.932, 1.745, 2.094]


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def test_live_search_over_http_equals_the_replay(demo_doc, config_file, demo_data):
    write(demo_doc, CONFIG["name"])
    engine = Engine({CONFIG["name"]: ("synthetic", config_file)})
    client = TestClient(server.create_app(demo_data / "demo", engine))
    before, results = _snapshot(demo_data), _snapshot(REPO / "results")
    q = demo_doc["queries"][0]
    key = next(iter(q["rules"]))
    url = f"/api/query?exp={CONFIG['name']}&target={key}&query={q['test_index']}"
    assert client.get(url).status_code == 409  # not loaded
    res = client.post("/api/load", json={"experiment": CONFIG["name"]})
    assert res.status_code == 202 and res.json()["loading"] == CONFIG["name"]
    for _ in range(600):
        state = client.get("/api/experiments").json()
        if state["loaded"] or state["error"]:
            break
        time.sleep(0.1)
    assert state["loaded"] == CONFIG["name"] and state["error"] is None, state
    assert state["info"]["half_b_indices"] and state["info"]["k"] == demo_doc["meta"]["k"]
    res = client.get(url)
    body = res.json()
    assert res.status_code == 200 and body["matches_export"] is True
    for m, stored in q["rules"][key].items():
        assert body["methods"][m]["stop"] == stored, m
    assert body["probe"]["path"]["dist"] == q["checkpoints"]["dist"]
    bad = f"/api/query?exp={CONFIG['name']}&target={key}&query=-1"
    assert client.get(bad).status_code == 400
    # any test query is accepted, stored in the export or not; a calibration query is not
    tests, calibration = state["info"]["half_b_indices"], engine.live.ws.half_a
    for index in (min(tests), max(tests)):
        got = client.get(f"/api/query?exp={CONFIG['name']}&target={key}&query={index}")
        assert got.status_code == 200 and got.json()["test_index"] == index
    other = client.get(f"/api/query?exp={CONFIG['name']}&target={key}"
                       f"&query={int(calibration[0])}")
    assert other.status_code == 400 and "not one of the test queries" in other.json()["error"]
    assert _snapshot(demo_data) == before and _snapshot(REPO / "results") == results


def test_serves_groups_files_read_only(tmp_path):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    (data / "groups").mkdir(parents=True)
    web.mkdir()
    (web / "index.html").write_text("<!doctype html>")
    (data / "msmarco1m.json").write_text('{"meta": 2}')
    (data / "groups" / "msmarco1m.json").write_text('{"schema": "bb.groups/1"}')
    client = TestClient(server.create_app(data, None, web=web))
    assert client.get("/data/index.json").json()["groups"] == ["msmarco1m"]
    assert client.get("/data/groups/msmarco1m.json").json() == {"schema": "bb.groups/1"}
    res = client.get("/data/groups/gist1m.json")
    assert res.status_code == 404 and "demo.groups --exp gist1m" in res.json()["generate"]
    assert client.get("/data/groups/..%2Fmsmarco1m.json").status_code == 404


def test_typed_search_needs_live_and_a_loaded_experiment(tmp_path):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    data.mkdir(parents=True)
    web.mkdir()
    (web / "index.html").write_text("<!doctype html>")
    off = TestClient(server.create_app(data, None, web=web))
    assert off.post("/api/search", json={"experiment": "msmarco1m", "target": "0.95",
                                         "text": "x"}).status_code == 503
    engine = Engine({k: (v, None) for k, v in EXPERIMENTS.items()})
    on = TestClient(server.create_app(data, engine, web=web))
    assert on.post("/api/search", json={"experiment": "msmarco1m"}).status_code == 400
    assert on.post("/api/search", json={"experiment": "nope", "target": "0.95",
                                        "text": "x"}).status_code == 400
    assert on.post("/api/search", json={"experiment": "msmarco1m", "target": "0.95",
                                        "text": "x"}).status_code == 409


def test_serves_replays_read_only_and_refuses_other_ids(tmp_path):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    store = data / "replays" / "msmarco1m"
    store.mkdir(parents=True)
    web.mkdir()
    (web / "index.html").write_text("<!doctype html>")
    (store / "12.json").write_text('{"test_index": 12}')
    (store / "index.json").write_text('{"schema": "bb.replays/1"}')
    (data / "replays" / "secret.json").write_text("{}")
    client = TestClient(server.create_app(data, None, web=web))  # works with --no-live
    assert client.get("/data/index.json").json()["replays"] == ["msmarco1m"]
    assert client.get("/data/replays/msmarco1m/12.json").json() == {"test_index": 12}
    assert client.get("/data/replays/msmarco1m/0012.json").json() == {"test_index": 12}
    assert client.get("/data/replays/msmarco1m/index.json").json()["schema"] == "bb.replays/1"
    missing = client.get("/data/replays/msmarco1m/13.json")
    assert missing.status_code == 404
    assert "demo.replays --exp msmarco1m" in missing.json()["generate"]
    other = client.get("/data/replays/gist1m/1.json")
    assert other.status_code == 404 and "--exp gist1m" in other.json()["generate"]
    for bad in ("abc", "-1", "1e3", "12.5", "..%2Fsecret"):
        assert client.get(f"/data/replays/msmarco1m/{bad}.json").status_code in (400, 404)
    assert client.get("/data/replays/msmarco1m/abc.json").status_code == 400
    assert client.get("/data/replays/..%2Fdemo/12.json").status_code == 404
    assert client.get("/data/replays/secret.json").status_code == 404
    assert client.post("/data/replays/msmarco1m/12.json").status_code in (404, 405)


def test_walk_needs_live_search_and_a_loaded_experiment(static):
    client, off = static
    assert off.get("/api/walk?exp=gist1m&target=0.95&query=1").status_code == 503
    assert off.post("/api/walk", json={"experiment": "msmarco1m", "target": "0.95",
                                       "text": "x"}).status_code == 503
    assert client.get("/api/walk?exp=gist1m&target=0.95").status_code == 400
    assert client.get("/api/walk?exp=gist1m&target=0.95&query=abc").status_code == 400
    assert client.get("/api/walk?exp=nope&target=0.95&query=1").status_code == 400
    res = client.get("/api/walk?exp=gist1m&target=0.95&query=1")
    assert res.status_code == 409 and "not loaded" in res.json()["error"]
    assert client.post("/api/walk", json={"experiment": "msmarco1m"}).status_code == 400
    assert client.post("/api/walk", json={"experiment": "msmarco1m", "target": "0.95",
                                          "text": "x", "methods": 3}).status_code == 400
    assert client.post("/api/walk", json={"experiment": "msmarco1m", "target": "0.95",
                                          "text": "x"}).status_code == 409


def test_walk_over_http_stops_where_the_live_search_does(demo_doc, config_file, demo_data,
                                                         monkeypatch):
    write(demo_doc, CONFIG["name"])
    engine = Engine({CONFIG["name"]: ("synthetic", config_file)})
    client = TestClient(server.create_app(demo_data / "demo", engine))
    before, results = _snapshot(demo_data), _snapshot(REPO / "results")
    client.post("/api/load", json={"experiment": CONFIG["name"]})
    for _ in range(600):
        state = client.get("/api/experiments").json()
        if state["loaded"] or state["error"]:
            break
        time.sleep(0.1)
    assert state["info"]["capabilities"]["walk"] is True
    q = demo_doc["queries"][0]["test_index"]
    base = f"/api/walk?exp={CONFIG['name']}&target=0.95&query={q}"
    res = client.get(base)
    body = res.json()
    assert res.status_code == 200 and body["schema"] == "bb.walk/1"
    assert body["methods_requested"] == ["budget_beam", "fixed_matched"]
    answer = client.get(f"/api/query?exp={CONFIG['name']}&target=0.95&query={q}").json()
    shown = {n["id"] for n in body["nodes"]}
    for m in body["methods_requested"]:
        w = body["methods"][m]
        assert w["stop"]["final_list"] == answer["methods"][m]["stop"]["stop"]
        assert w["snapshots"][-1]["kind"] == "final"
        assert w["snapshots"][-1]["ranked"] == w["topk"]["list"]
        assert all(r["id"] in shown for snap in w["snapshots"] for r in snap["ranked"])
    assert "snapshots" in body["fields"]
    assert client.get(base + "&methods=oracle,fixed").json()["methods_requested"] == \
        ["oracle", "fixed"]
    assert client.get(base + "&methods=nope").status_code == 400
    assert client.post("/api/walk", json={"experiment": CONFIG["name"], "target": "0.95",
                                          "text": "seasickness"}).status_code == 501
    import demo.walk as W

    class Shifted:
        def __getattr__(self, name):
            return getattr(W._core, name)

        @staticmethod
        def walk(*args, **kwargs):
            from budget_beam import _core
            out = _core.walk(*args, **kwargs)
            return {**out, "ids": out["ids"][::-1].copy()}

    monkeypatch.setattr(W, "_core", Shifted())
    res = client.get(base)
    assert res.status_code == 422 and "differs from the checked search" in res.json()["error"]
    from budget_beam import _core as core

    class Unsorted:  # stage-end top-k in another order than the walk's own
        def __getattr__(self, name):
            return getattr(core, name)

        @staticmethod
        def search(*args, **kwargs):
            out = core.search(*args, **kwargs)
            return {**out, "ids": out["ids"][:, ::-1].copy()}

    monkeypatch.setattr(W, "_core", Unsorted())
    res = client.get(base)
    assert res.status_code == 422 and "walk refused" in res.json()["error"]
    assert _snapshot(demo_data) == before and _snapshot(REPO / "results") == results


def test_serves_curated_lists_read_only(tmp_path):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    (data / "curated").mkdir(parents=True)
    web.mkdir()
    (web / "index.html").write_text("<!doctype html>")
    (data / "curated" / "msmarco1m.json").write_text('{"schema": "bb.curated/1"}')
    client = TestClient(server.create_app(data, None, web=web))  # works with --no-live
    assert client.get("/data/index.json").json()["curated"] == ["msmarco1m"]
    assert client.get("/data/curated/msmarco1m.json").json() == {"schema": "bb.curated/1"}
    res = client.get("/data/curated/gist1m.json")
    assert res.status_code == 404
    assert res.json()["generate"] == ("PYTHONPATH=python ./.venv/bin/python -m demo.curated "
                                      "--exp gist1m")
    assert client.get("/data/curated/..%2Fmsmarco1m.json").status_code == 404
    assert client.post("/data/curated/msmarco1m.json").status_code in (404, 405)


def test_bge_base_exports_are_results_only(static, tmp_path):
    """Task UI-EB: index.json lists a bge-base export with its sibling; the live engine,
    the Overview and the Load Test page never list or load it."""
    from demo.embedding import SIBLINGS
    from demo.wording import EMBEDDING_LABELS, EMBEDDING_NOTE
    client, _ = static
    (tmp_path / "data" / "demo" / "msmarco1m_bgebase.json").write_text('{"meta": 3}')
    index = client.get("/data/index.json").json()
    assert "msmarco1m_bgebase" in index["exports"]
    assert index["results_only"] == {"msmarco1m_bgebase": {
        "label": EMBEDDING_LABELS["msmarco1m_bgebase"], "sibling": "msmarco1m",
        "note": EMBEDDING_NOTE}}
    assert not set(SIBLINGS) & set(EXPERIMENTS)
    got = client.post("/api/load", json={"experiment": "msmarco1m_bgebase"})
    assert got.status_code == 400
    doc = overview(REPO)
    assert not set(SIBLINGS) & {e["id"] for e in doc["experiments"] + doc["separate"]}
    from demo.loadrec import EXPERIMENTS as LOAD_EXPERIMENTS
    assert not set(SIBLINGS) & set(LOAD_EXPERIMENTS)
