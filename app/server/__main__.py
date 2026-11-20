"""`./.venv/bin/python -m app.server`: serve the app on 127.0.0.1."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:  # the core, without PYTHONPATH=python
    sys.path.insert(0, str(ROOT / "python"))

import uvicorn  # noqa: E402

from app.server import main as server  # noqa: E402
from app.server.engine import EXPERIMENTS, Engine  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the Budget Beam app on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=server.PORT)
    parser.add_argument("--load", default="msmarco1m", help="experiment to load at start "
                        "('' for none; the Live search page loads the one it shows)")
    parser.add_argument("--no-live", action="store_true",
                        help="serve the build, the exports and the records only (no search)")
    args = parser.parse_args(argv)
    os.chdir(ROOT)  # records are read from results/ under the repository root
    if not (server.WEB / "index.html").exists():
        raise SystemExit(f"{server.WEB} has no build; run `npm run build` in app/web first")
    data = server.data_folder()
    if not server.exports(data):
        raise SystemExit(f"no exports in {data}; run `PYTHONPATH=python ./.venv/bin/python -m demo.export` first")
    engine = None if args.no_live else Engine({k: (v, None) for k, v in EXPERIMENTS.items()})
    if engine is not None and args.load:
        engine.load(args.load)
    app = server.create_app(data, engine)
    print(f"serving {server.WEB} and {data} on http://{server.HOST}:{args.port}"
          + ("" if engine is None else "; live search on"), flush=True)
    uvicorn.run(app, host=server.HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
