"""Serves the demo screen on 127.0.0.1: the built app, the exported JSON and a live
search of one half-B query (task D3).

    PYTHONPATH=python python demo/serve.py          # http://127.0.0.1:8765

Endpoints (JSON):
  GET  /data/index.json, /data/<exp>.json   the exports in $BUDGET_BEAM_DATA/demo/
  GET  /api/experiments                     the four experiments, the loaded one, the state
  POST /api/load {"experiment": <exp>}      load one experiment (read-only, in the background)
  GET  /api/query?exp=&target=&query=       every method on one half-B query, live
                                            (`live.Live.query`); 409 while loading, 422 with
                                            the reason when live and replay disagree

Binds the loopback address only, needs no network, writes nothing (no records, no
caches). One experiment is held at a time; loading another drops it first.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import threading
import traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):  # `python demo/serve.py`: make `demo` and the core importable
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "python")]

WEB = HERE / "web" / "dist"
NAME = re.compile(r"^/data/([A-Za-z0-9_]+)\.json$")
EXPERIMENTS = {"msmarco1m": "MS MARCO 1M · HNSW", "msmarco1m_nsg": "MS MARCO 1M · NSG",
               "msmarco1m_vamana": "MS MARCO 1M · Vamana", "gist1m": "GIST1M · HNSW"}
HOST = "127.0.0.1"


def data_folder() -> Path:
    return Path(os.environ.get("BUDGET_BEAM_DATA", "data")) / "demo"


def exports(folder: Path, order=tuple(EXPERIMENTS)) -> list[str]:
    names = sorted(p.stem for p in folder.glob("*.json") if NAME.match(f"/data/{p.name}"))
    return [n for n in order if n in names] + [n for n in names if n not in order]


class Engine:
    """Holds at most one loaded experiment; loads in a background thread."""

    def __init__(self, experiments: dict[str, tuple[str, Path | None]], loader=None):
        self.experiments = experiments  # id -> (label, config path or None for the default)
        self.loader = loader
        self.live = None
        self.state = {"loaded": None, "loading": None, "progress": "", "error": None,
                      "load_seconds": None}
        self.lock = threading.Lock()        # guards state and live
        self.search_lock = threading.Lock()  # one live query at a time (one timed search)

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.state,
                    "experiments": [{"id": k, "label": label}
                                    for k, (label, _) in self.experiments.items()],
                    "info": self.live.experiment_info() if self.live is not None else None}

    def load(self, experiment: str) -> dict:
        if experiment not in self.experiments:
            raise KeyError(f"unknown experiment {experiment!r}")
        with self.lock:
            if self.state["loading"] or self.state["loaded"] == experiment:
                return {**self.state}
            self.live = None
            self.state.update(loaded=None, loading=experiment, progress="starting",
                              error=None, load_seconds=None)
        gc.collect()
        threading.Thread(target=self._load, args=(experiment,), daemon=True).start()
        return {**self.state}

    def _progress(self, text: str) -> None:
        with self.lock:
            self.state["progress"] = text

    def _load(self, experiment: str) -> None:
        from demo.live import load_timed  # the core loads only when an experiment does
        try:
            config = self.experiments[experiment][1]
            live, seconds = (self.loader or load_timed)(experiment, config, self._progress)
        except Exception as err:  # reported to the screen, never a number
            traceback.print_exc()
            with self.lock:
                self.state.update(loading=None, error=f"{type(err).__name__}: {err}")
            return
        with self.lock:
            self.live = live
            self.state.update(loaded=experiment, loading=None, progress="ready",
                              load_seconds=round(seconds, 1))

    def query(self, experiment: str, target: str, query: int, runs: int) -> tuple[int, dict]:
        if experiment not in self.experiments:
            return 400, {"error": f"unknown experiment {experiment!r}"}
        with self.lock:
            live, state = self.live, dict(self.state)
        if state["loaded"] != experiment or live is None:
            why = ("loading" if state["loading"] == experiment else "not loaded")
            return 409, {"error": f"{experiment} is {why}", "state": state}
        from demo.live import LiveMismatch
        with self.search_lock:
            try:
                return 200, live.query(target, query, runs)
            except LiveMismatch as err:
                return 422, {"error": f"live search refused: {err}"}
            except (KeyError, ValueError) as err:
                return 400, {"error": str(err).strip("'\"")}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, data: Path, engine: Engine | None = None, **kwargs):
        self.data, self.engine = data, engine
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self) -> None:  # noqa: N802 (http.server's name)
        url = urlsplit(self.path)
        path = url.path
        if path == "/data/index.json":
            return self._json(200, {"exports": exports(self.data)})
        if path.startswith("/data/"):
            match = NAME.match(path)
            file = self.data / f"{match.group(1)}.json" if match else None
            if file is None or not file.is_file():
                return self.send_error(404, "no such export")
            return self._send(200, file.read_bytes())
        if path.startswith("/api/"):
            if self.engine is None:
                return self._json(503, {"error": "the live search is off (--no-live)"})
            if path == "/api/experiments":
                return self._json(200, self.engine.snapshot())
            if path == "/api/query":
                q = parse_qs(url.query)
                try:
                    exp, target = q["exp"][0], q["target"][0]
                    query, runs = int(q["query"][0]), int(q.get("runs", ["100"])[0])
                except (KeyError, ValueError):
                    return self._json(400, {"error": "exp, target and query are required"})
                return self._json(*self.engine.query(exp, target, query, runs))
            return self._json(404, {"error": "no such endpoint"})
        return super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/api/load" or self.engine is None:
            return self._json(404, {"error": "no such endpoint"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            return self._json(202, self.engine.load(str(body["experiment"])))
        except KeyError as err:
            return self._json(400, {"error": str(err).strip("'\"")})
        except ValueError:
            return self._json(400, {"error": "the body must be JSON with an experiment"})

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload, allow_nan=False).encode())

    def _send(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (http.server's name)
        """Quiet: a request log would scroll over the terminal during the talk."""


def make_server(port: int, data: Path, engine: Engine | None) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((HOST, port), partial(Handler, data=data, engine=engine))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the demo screen on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--load", default="msmarco1m", help="experiment to load at start")
    parser.add_argument("--no-live", action="store_true",
                        help="serve the build and exports only (no search)")
    args = parser.parse_args(argv)
    os.chdir(HERE.parent)  # records are read from results/ under the repository root
    if not (WEB / "index.html").exists():
        raise SystemExit(f"{WEB} has no build; run `npm run build` in demo/web first")
    data = data_folder()
    if not exports(data):
        raise SystemExit(f"no exports in {data}; run `python -m demo.export` first")
    engine = None if args.no_live else Engine({k: (v, None) for k, v in EXPERIMENTS.items()})
    if engine is not None and args.load:
        engine.load(args.load)
    server = make_server(args.port, data, engine)
    print(f"serving {WEB} and {data}/*.json ({', '.join(exports(data))}) on "
          f"http://{HOST}:{args.port}" + ("" if engine is None else "; live search on"))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
