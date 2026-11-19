"""demo/serve.py serves the built app and the exported JSON on the loopback address only."""
import json
import threading
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer

import pytest

from demo import serve


@pytest.fixture
def server(tmp_path, monkeypatch):
    web, data = tmp_path / "dist", tmp_path / "data" / "demo"
    web.mkdir()
    data.mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><title>demo</title>")
    (data / "gist1m.json").write_text('{"meta": 1}')
    (data / "msmarco1m.json").write_text('{"meta": 2}')
    (tmp_path / "data" / "secret.json").write_text("{}")
    monkeypatch.setattr(serve, "WEB", web)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(serve.Handler, data=data))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as res:
        return res.status, res.read()


def test_lists_and_serves_exports(server):
    status, body = _get(f"{server}/data/index.json")
    assert status == 200 and json.loads(body) == {"exports": ["msmarco1m", "gist1m"]}
    assert json.loads(_get(f"{server}/data/gist1m.json")[1]) == {"meta": 1}
    assert b"<title>demo</title>" in _get(f"{server}/")[1]


@pytest.mark.parametrize("path", ["/data/nope.json", "/data/../secret.json",
                                  "/data/%2e%2e/secret.json", "/data/demo.txt"])
def test_serves_nothing_else_from_the_data_folder(server, path):
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(f"{server}{path}")
    assert err.value.code == 404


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
    serve.main(["--port", "8799"])
    assert bound["address"] == ("127.0.0.1", 8799)
