"""The app's server (task U1): the built web app, the demo exports, the Overview's
copied records and the live search of one half-B query.

    PYTHONPATH=python ./.venv/bin/python -m app.server          # http://127.0.0.1:8770

Endpoints (JSON):
  GET  /api/health                          {"app": "budget-beam"}
  GET  /data/index.json, /data/<exp>.json   the exports in $BUDGET_BEAM_DATA/demo/
  GET  /data/groups/<exp>.json              the query groups (demo/groups.py, bb.groups/1);
                                            404 with the command when not generated
  GET  /data/replays/<exp>/<test_index>.json one test query's saved replay (demo/replays.py:
                                            an export queries[] entry plus meta); 400 for a
                                            non-numeric id, 404 with the command when missing
  GET  /data/replays/<exp>/index.json       the replay store's index (run count, commit)
  GET  /data/curated/<exp>.json             the curated Live Search lists (demo/curated.py,
                                            bb.curated/1); 404 with the command when missing
  GET  /api/overview                        headline numbers copied from records
  GET  /api/experiments                     the four experiments, the loaded one, the state
  POST /api/load {"experiment": <exp>}      load one experiment (read-only, in the background)
  GET  /api/query?exp=&target=&query=       every method on one half-B query, live
                                            (`demo.live.Live.query`); 409 while loading,
                                            422 with the reason when live and replay disagree;
                                            adds ranked results, the exact list and text
  POST /api/search {"experiment", "target", "text"[, "runs"]}
                                            typed MS MARCO text, every method live (not a
                                            held-out result); 501 when it cannot run here
  GET  /api/walk?exp=&target=&query=[&methods=budget_beam,fixed_matched]
                                            the search walk of one test query, made on demand
                                            (`demo.walk`): each method's expansions in order,
                                            bottom-layer edges, one 2D projection; 409 while
                                            loading, 422 if a walk differs from the checked
                                            search
  POST /api/walk {"experiment", "target", "text"[, "methods"]}
                                            the same for typed MS MARCO text; 501 when typed
                                            search cannot run here
  GET  /api/loadtest/recorded               the recorded `loaded` runs, copied (demo/loadrec.py,
                                            bb.loadtest/1)
  GET  /api/loadtest/runs                   the real-load runs in $BUDGET_BEAM_DATA/app/loadtest/
  GET  /api/loadtest/runs/<exp>/<run_id>    one run's page view (demo/loadview.py; run.json
                                            only, never the npz files); 404 otherwise
                                            The three work with --no-live and load nothing.
                                            The list marks each experiment's latest complete
                                            run `default: true`.
  POST /api/loadtest/live {"experiment"[, "methods", "levels", "seconds"]}
                                            a small live load run on the loaded experiment
                                            (demo/loadlive.py), in memory only; 202 with the
                                            job, 409 when another experiment is loaded or a
                                            job is running, 422 above a limit, 503 --no-live.
                                            While it runs, /api/query, /api/search,
                                            /api/walk and /api/load answer 409 "busy: ..."
  GET  /api/loadtest/live/<job>             its status (queued, running with phase and
                                            progress, complete, stopped, failed with reason)
                                            and, when complete or stopped, the result in a
                                            stored run's page-view shape
  POST /api/loadtest/live/<job>/stop        stops it at the next run boundary
Any other path serves the web app (its pages are client-side routes).

Binds the loopback address only, needs no network (no docs pages, which would load
scripts from a CDN) and writes nothing: no records, no caches, no exports.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from demo.load import REPO

from .engine import Busy, Engine
from .overview import overview

HOST = "127.0.0.1"
PORT = 8770
WEB = REPO / "app" / "web" / "dist"
NAME = re.compile(r"^[A-Za-z0-9_]+$")
DIGITS = re.compile(r"^[0-9]{1,9}$")
RUN_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")  # demo/realload.py names run folders so
NO_STORE = {"Cache-Control": "no-store"}


def data_folder() -> Path:
    return Path(os.environ.get("BUDGET_BEAM_DATA", "data")) / "demo"


def exports(folder: Path, order: tuple = ()) -> list[str]:
    names = sorted(p.stem for p in folder.glob("*.json") if NAME.match(p.stem))
    return [n for n in order if n in names] + [n for n in names if n not in order]


def _json(status: int, payload: dict) -> JSONResponse:
    return JSONResponse(payload, status_code=status, headers=NO_STORE)


def create_app(data: Path, engine: Engine | None, web: Path = WEB,
               repo: Path = REPO, loadtest: Path | None = None) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    loadtest = data.parent / "app" / "loadtest" if loadtest is None else loadtest
    order = tuple(engine.experiments) if engine is not None else ()

    @app.get("/api/health")
    def health():
        return _json(200, {"app": "budget-beam", "live": engine is not None})

    @app.get("/data/index.json")
    def index():
        stores = sorted(p.parent.name for p in (data / "replays").glob("*/index.json")
                        if NAME.match(p.parent.name))
        return _json(200, {"exports": exports(data, order),
                           "groups": exports(data / "groups", order),
                           "curated": exports(data / "curated", order),
                           "replays": [n for n in order if n in stores] +
                                      [n for n in stores if n not in order]})

    @app.get("/data/replays/{name}/{test_index}.json")
    def replay(name: str, test_index: str):
        if not NAME.match(name):
            return _json(404, {"error": "no such experiment", "generate": None})
        generate = f"PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp {name}"
        if test_index != "index" and not DIGITS.match(test_index):
            return _json(400, {"error": "the test index must be a non-negative integer"})
        stem = "index" if test_index == "index" else str(int(test_index))
        file = data / "replays" / name / f"{stem}.json"
        if not file.is_file():
            return _json(404, {"error": f"no saved replay for {name} test query {stem}" if
                               stem != "index" else f"no replay store for {name}",
                               "generate": generate})
        return Response(file.read_bytes(), media_type="application/json", headers=NO_STORE)

    @app.get("/data/groups/{name}.json")
    def groups(name: str):
        file = data / "groups" / f"{name}.json"
        if not NAME.match(name) or not file.is_file():
            return _json(404, {"error": "no groups file for this experiment",
                               "generate": f"PYTHONPATH=python ./.venv/bin/python -m demo.groups "
                                           f"--exp {name}" if NAME.match(name) else None})
        return Response(file.read_bytes(), media_type="application/json", headers=NO_STORE)

    @app.get("/data/curated/{name}.json")
    def curated(name: str):
        file = data / "curated" / f"{name}.json"
        if not NAME.match(name) or not file.is_file():
            return _json(404, {"error": "no curated lists for this experiment",
                               "generate": f"PYTHONPATH=python ./.venv/bin/python -m "
                                           f"demo.curated --exp {name}" if NAME.match(name)
                               else None})
        return Response(file.read_bytes(), media_type="application/json", headers=NO_STORE)

    @app.get("/data/{name}.json")
    def export(name: str):
        file = data / f"{name}.json"
        if not NAME.match(name) or not file.is_file():
            return _json(404, {"error": "no such export"})
        return Response(file.read_bytes(), media_type="application/json", headers=NO_STORE)

    @app.get("/api/overview")
    def headline():
        return _json(200, overview(repo))

    @app.get("/api/experiments")
    def experiments():
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        return _json(200, engine.snapshot())

    @app.post("/api/load")
    async def load(request: Request):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        try:
            body = await request.json()
            return _json(202, engine.load(str(body["experiment"])))
        except Busy as err:
            return _json(409, {"error": str(err)})
        except KeyError as err:
            return _json(400, {"error": str(err).strip("'\"")})
        except (ValueError, TypeError):
            return _json(400, {"error": "the body must be JSON with an experiment"})

    @app.get("/api/query")
    def query(exp: str | None = None, target: str | None = None, query: str | None = None,
              runs: str = "100"):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        try:
            if exp is None or target is None or query is None:
                raise ValueError
            index, n = int(query), int(runs)
        except ValueError:
            return _json(400, {"error": "exp, target and query are required"})
        return _json(*engine.query(exp, target, index, n))

    @app.post("/api/search")
    async def search(request: Request):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        try:
            body = await request.json()
            exp, target, text = str(body["experiment"]), str(body["target"]), body["text"]
            runs = int(body.get("runs", 100))
        except KeyError as err:
            return _json(400, {"error": f"missing {str(err).strip(chr(39))}"})
        except (ValueError, TypeError, AttributeError):
            return _json(400, {"error": "the body must be JSON with experiment, target, text"})
        return _json(*engine.custom(exp, target, text, runs))

    @app.get("/api/walk")
    def walk(exp: str | None = None, target: str | None = None, query: str | None = None,
             methods: str | None = None):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        if exp is None or target is None or query is None or not DIGITS.match(query):
            return _json(400, {"error": "exp, target and query (a test index) are required"})
        return _json(*engine.walk(exp, target, methods, test_index=int(query)))

    @app.post("/api/walk")
    async def walk_typed(request: Request):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        try:
            body = await request.json()
            exp, target, text = str(body["experiment"]), str(body["target"]), body["text"]
            methods = body.get("methods")
            if methods is not None and not isinstance(methods, (str, list)):
                raise TypeError
        except KeyError as err:
            return _json(400, {"error": f"missing {str(err).strip(chr(39))}"})
        except (ValueError, TypeError, AttributeError):
            return _json(400, {"error": "the body must be JSON with experiment, target, text"})
        return _json(*engine.walk(exp, target, methods, text=text))

    @app.get("/api/loadtest/recorded")
    def loadtest_recorded():
        from demo.loadrec import recorded
        return _json(200, recorded(repo))

    @app.get("/api/loadtest/runs")
    def loadtest_runs():
        from demo.loadview import SCHEMA, list_runs
        return _json(200, {"schema": SCHEMA, "root": "$BUDGET_BEAM_DATA/app/loadtest",
                           "runs": list_runs(loadtest, NAME, RUN_ID)})

    @app.get("/api/loadtest/runs/{exp}/{run_id}")
    def loadtest_run(exp: str, run_id: str):
        from demo.loadview import run_view
        folder = loadtest / exp / run_id
        if not (NAME.match(exp) and RUN_ID.match(run_id)) or not (folder / "run.json").is_file():
            return _json(404, {"error": "no such load-test run"})
        return _json(200, run_view(folder))

    @app.post("/api/loadtest/live")
    async def loadtest_live(request: Request):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        try:
            body = await request.json()
            if not isinstance(body, dict) or "experiment" not in body:
                raise ValueError
        except ValueError:
            return _json(400, {"error": "the body must be JSON with an experiment"})
        return _json(*engine.start_load_run(body))

    @app.get("/api/loadtest/live/{job}")
    def loadtest_live_job(job: str):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        if not RUN_ID.match(job):
            return _json(404, {"error": "no such live load job"})
        return _json(*engine.load_job(job))

    @app.post("/api/loadtest/live/{job}/stop")
    def loadtest_live_stop(job: str):
        if engine is None:
            return _json(503, {"error": "the live search is off (--no-live)"})
        if not RUN_ID.match(job):
            return _json(404, {"error": "no such live load job"})
        return _json(*engine.stop_job(job))

    @app.api_route("/api/{rest:path}", methods=["GET", "POST"])
    def unknown(rest: str):
        return _json(404, {"error": "no such endpoint"})

    @app.get("/{rest:path}")
    def page(rest: str):
        root = web.resolve()
        file = (root / rest).resolve()
        if rest and file.is_file() and file.is_relative_to(root):
            return FileResponse(file)
        if rest.startswith(("data/", "assets/")) or Path(rest).suffix:
            return _json(404, {"error": "not found"})
        return FileResponse(root / "index.html", headers=NO_STORE)

    return app
