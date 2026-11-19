"""Serves the demo screen on 127.0.0.1: the built app and the exported JSON, nothing else.

    python demo/serve.py            # http://127.0.0.1:8765

The screen draws only from $BUDGET_BEAM_DATA/demo/<exp>.json. This server runs no
search, times nothing, calls no API and binds to the loopback address only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web" / "dist"
NAME = re.compile(r"^/data/([A-Za-z0-9_]+)\.json$")
ORDER = ("msmarco1m", "gist1m")  # G switches between these when both are exported


def data_folder() -> Path:
    return Path(os.environ.get("BUDGET_BEAM_DATA", "data")) / "demo"


def exports(folder: Path) -> list[str]:
    names = sorted(p.stem for p in folder.glob("*.json") if NAME.match(f"/data/{p.name}"))
    return [n for n in ORDER if n in names] + [n for n in names if n not in ORDER]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, data: Path, **kwargs):
        self.data = data
        super().__init__(*args, directory=str(WEB), **kwargs)

    def do_GET(self) -> None:  # noqa: N802 (http.server's name)
        path = self.path.split("?", 1)[0]
        if path == "/data/index.json":
            return self._json(json.dumps({"exports": exports(self.data)}).encode())
        if path.startswith("/data/"):
            match = NAME.match(path)
            file = self.data / f"{match.group(1)}.json" if match else None
            if file is None or not file.is_file():
                return self.send_error(404, "no such export")
            return self._json(file.read_bytes())
        return super().do_GET()

    def _json(self, body: bytes) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (http.server's name)
        """Quiet: a request log would scroll over the terminal during the talk."""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the demo screen on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not (WEB / "index.html").exists():
        raise SystemExit(f"{WEB} has no build; run `npm run build` in demo/web first")
    data = data_folder()
    if not exports(data):
        raise SystemExit(f"no exports in {data}; run `python -m demo.export` first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, data=data))
    print(f"serving {WEB} and {data}/*.json ({', '.join(exports(data))}) on "
          f"http://127.0.0.1:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
