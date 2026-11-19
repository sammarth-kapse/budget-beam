"""demo/serve.py: the loopback address only, the exports and nothing else from the data
folder, unknown experiments refused, and a live search that equals the export's replay
(or an error, never a number) on the synthetic space."""
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from demo import serve
from demo.export import write
from demo.live import MIN_RUNS, Live, LiveMismatch
from demo.load import REPO
from demo.methods import METHODS

from .conftest import CONFIG


def _get(url):
    with urllib.request.urlopen(url) as res:
        return res.status, json.loads(res.read() or b"null")


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as res:
        return res.status, json.loads(res.read())


def _status(call):
    try:
        return call()[0]
    except urllib.error.HTTPError as err:
        return err.code


@pytest.fixture
def static_server(tmp_path, monkeypatch):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    web.mkdir()
    data.mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>demo</title>")
    (data / "gist1m.json").write_text('{"meta": 1}')
    (data / "msmarco1m.json").write_text('{"meta": 2}')
    (tmp_path / "data" / "secret.json").write_text("{}")
    monkeypatch.setattr(serve, "WEB", web)
    httpd = serve.make_server(0, data, None)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_lists_and_serves_exports(static_server):
    status, body = _get(f"{static_server}/data/index.json")
    assert status == 200 and body == {"exports": ["msmarco1m", "gist1m"]}
    assert _get(f"{static_server}/data/gist1m.json")[1] == {"meta": 1}
    with urllib.request.urlopen(f"{static_server}/") as res:
        assert b"<title>demo</title>" in res.read()


@pytest.mark.parametrize("path", ["/data/nope.json", "/data/../secret.json",
                                  "/data/%2e%2e/secret.json", "/data/demo.txt"])
def test_serves_nothing_else_from_the_data_folder(static_server, path):
    assert _status(lambda: _get(f"{static_server}{path}")) == 404


def test_without_live_search_the_api_says_so(static_server):
    assert _status(lambda: _get(f"{static_server}/api/experiments")) == 503


def test_main_binds_the_loopback_address(monkeypatch, tmp_path):
    bound = {}

    class Fake:
        def __init__(self, address, handler):
            bound["address"] = address

        def serve_forever(self):
            raise KeyboardInterrupt

    web = tmp_path / "dist"
    web.mkdir()
    (web / "index.html").write_text("x")
    (tmp_path / "demo").mkdir()
    (tmp_path / "demo" / "msmarco1m.json").write_text("{}")
    monkeypatch.setattr(serve, "WEB", web)
    monkeypatch.setattr(serve, "ThreadingHTTPServer", Fake)
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    serve.main(["--port", "8799", "--no-live"])
    assert bound["address"] == ("127.0.0.1", 8799)
    serve.main(["--port", "8798", "--load", ""])  # live engine, nothing loaded at start
    assert bound["address"] == ("127.0.0.1", 8798)
    assert serve.HOST == "127.0.0.1"
    assert Path.cwd() == REPO  # records are read from results/ under the repository root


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


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


def test_server_loads_answers_and_refuses_over_http(exported, config_file, demo_data):
    engine = serve.Engine({CONFIG["name"]: ("synthetic", config_file)})
    httpd = serve.make_server(0, demo_data / "demo", engine)
    assert httpd.server_address[0] == "127.0.0.1"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"
    before, results = _snapshot(demo_data), _snapshot(REPO / "results")
    try:
        q = exported["queries"][0]
        key = next(iter(q["rules"]))
        query = f"{url}/api/query?exp={CONFIG['name']}&target={key}&query={q['test_index']}"
        assert _status(lambda: _get(query)) == 409  # not loaded
        assert _status(lambda: _post(f"{url}/api/load", {"experiment": "nope"})) == 400
        assert _status(lambda: _get(f"{url}/api/query?exp=nope&target={key}&query=1")) == 400
        status, state = _post(f"{url}/api/load", {"experiment": CONFIG["name"]})
        assert status == 202 and state["loading"] == CONFIG["name"]
        for _ in range(600):
            state = _get(f"{url}/api/experiments")[1]
            if state["loaded"] or state["error"]:
                break
            time.sleep(0.1)
        assert state["loaded"] == CONFIG["name"] and state["error"] is None, state
        status, body = _get(query)
        assert status == 200 and body["matches_export"] is True
        assert body["methods"]["budget_beam"]["stop"] == q["rules"][key]["budget_beam"]
        bad = f"{url}/api/query?exp={CONFIG['name']}&target={key}&query=-1"
        assert _status(lambda: _get(bad)) == 400
    finally:
        httpd.shutdown()
    assert _snapshot(demo_data) == before and _snapshot(REPO / "results") == results
