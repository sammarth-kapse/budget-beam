"""`./.venv/bin/python -m app.server`: serve the app on 127.0.0.1."""
from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:  # the core, without PYTHONPATH=python
    sys.path.insert(0, str(ROOT / "python"))

import uvicorn  # noqa: E402

from app.server import main as server  # noqa: E402
from app.server.engine import EXPERIMENTS, RESIDENT, Engine, rss_mib  # noqa: E402


def _report_memory(engine: Engine) -> None:
    """Print resident memory once every experiment loaded at start is ready (or failed)."""
    engine.resident_ready.wait()
    state = engine.snapshot()
    rss = rss_mib()
    print(f"resident engines ready: {', '.join(state['ready']) or 'none'}"
          + (f"; failed: {', '.join(state['errors'])}" if state["errors"] else "")
          + ("" if rss is None else f"; resident memory (RSS) {rss:,.0f} MiB"), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Serve the Budget Beam app on 127.0.0.1.")
    parser.add_argument("--port", type=int, default=server.PORT)
    parser.add_argument("--load", default=",".join(RESIDENT),
                        help="comma-separated experiments to load at start, one after the "
                        "other in the background, and keep loaded ('' for none); any other "
                        "experiment the Live search page shows loads into one extra slot")
    parser.add_argument("--no-live", action="store_true",
                        help="serve the build, the exports and the records only (no search)")
    args = parser.parse_args(argv)
    os.chdir(ROOT)  # records are read from results/ under the repository root
    if not (server.WEB / "index.html").exists():
        raise SystemExit(f"{server.WEB} has no build; run `npm run build` in app/web first")
    data = server.data_folder()
    if not server.exports(data):
        raise SystemExit(f"no exports in {data}; run `PYTHONPATH=python ./.venv/bin/python -m demo.export` first")
    resident = tuple(e.strip() for e in args.load.split(",") if e.strip())
    unknown = [e for e in resident if e not in EXPERIMENTS]
    if unknown:
        raise SystemExit(f"--load: unknown experiment {unknown[0]!r} (known: {', '.join(EXPERIMENTS)})")
    engine = None if args.no_live else Engine({k: (v, None) for k, v in EXPERIMENTS.items()},
                                              resident=resident)
    if engine is not None and resident:
        engine.start()
        threading.Thread(target=_report_memory, args=(engine,), daemon=True).start()
    app = server.create_app(data, engine)
    print(f"serving {server.WEB} and {data} on http://{server.HOST}:{args.port}"
          + ("" if engine is None else "; live search on"), flush=True)
    uvicorn.run(app, host=server.HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
