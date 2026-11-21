"""The live engine: at most one experiment loaded at a time, loaded read-only in a
background thread so the app can show its progress (`demo.live.Live`); and the small live
load run (`demo.loadlive`), which holds the search lock for its whole length."""
from __future__ import annotations

import gc
import threading
import traceback
from contextlib import contextmanager
from pathlib import Path

from demo.wording import GRAPH_LABELS

EXPERIMENTS = dict(GRAPH_LABELS)
BUSY = "busy: a live load run is in progress"


class Busy(RuntimeError):
    """A live load run holds the search lock."""


class Engine:
    """Holds at most one loaded experiment; loading another drops the first."""

    def __init__(self, experiments: dict[str, tuple[str, Path | None]], loader=None):
        self.experiments = experiments  # id -> (label, config path or None for the default)
        self.loader = loader
        self.live = None
        self.state = {"loaded": None, "loading": None, "progress": "", "error": None,
                      "load_seconds": None}
        self.lock = threading.Lock()         # guards state and live
        self.search_lock = threading.Lock()  # one live query at a time (one timed search)
        self.jobs = None                     # demo.loadlive.Jobs, made on the first job
        self.load_quiet = None               # the quiet check a live load run uses (tests)

    def busy(self) -> bool:
        with self.lock:
            return self.jobs is not None and self.jobs.active() is not None

    @contextmanager
    def searching(self):
        """The search lock for one query, or Busy while a live load run has (or waits for)
        it; a query already searching finishes first."""
        while True:
            if self.busy():
                raise Busy(BUSY)
            if self.search_lock.acquire(timeout=0.05):
                break
        try:
            if self.busy():
                raise Busy(BUSY)
            yield
        finally:
            self.search_lock.release()

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.state,
                    "experiments": [{"id": k, "label": label}
                                    for k, (label, _) in self.experiments.items()],
                    "info": self.live.experiment_info() if self.live is not None else None}

    def load(self, experiment: str) -> dict:
        if experiment not in self.experiments:
            raise KeyError(f"unknown experiment {experiment!r}")
        if self.busy():
            raise Busy(BUSY)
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
        except Exception as err:  # reported to the app, never a number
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
            why = "loading" if state["loading"] == experiment else "not loaded"
            return 409, {"error": f"{experiment} is {why}", "state": state}
        from demo.live import LiveMismatch
        try:
            with self.searching():
                return 200, live.query(target, query, runs)
        except Busy as err:
            return 409, {"error": str(err)}
        except LiveMismatch as err:
            return 422, {"error": f"live search refused: {err}"}
        except (KeyError, ValueError) as err:
            return 400, {"error": str(err).strip("'\"")}

    def custom(self, experiment: str, target: str, text: str, runs: int) -> tuple[int, dict]:
        """Typed text (MS MARCO only): every method, live; never a held-out result."""
        if experiment not in self.experiments:
            return 400, {"error": f"unknown experiment {experiment!r}"}
        with self.lock:
            live, state = self.live, dict(self.state)
        if state["loaded"] != experiment or live is None:
            why = "loading" if state["loading"] == experiment else "not loaded"
            return 409, {"error": f"{experiment} is {why}", "state": state}
        from demo.live import CustomUnavailable, LiveMismatch
        try:
            with self.searching():
                return 200, live.custom(target, text, runs)
        except Busy as err:
            return 409, {"error": str(err)}
        except CustomUnavailable as err:
            return 501, {"error": f"typed search unavailable: {err}"}
        except LiveMismatch as err:
            return 422, {"error": f"live search refused: {err}"}
        except (KeyError, ValueError) as err:
            return 400, {"error": str(err).strip("'\"")}

    def walk(self, experiment: str, target: str, methods, test_index: int | None = None,
             text: str | None = None) -> tuple[int, dict]:
        """The search walk of one query (a test index or typed text), made on demand
        (`demo.walk`); 422 if a walk's stop or top-k differs from the checked search."""
        if experiment not in self.experiments:
            return 400, {"error": f"unknown experiment {experiment!r}"}
        with self.lock:
            live, state = self.live, dict(self.state)
        if state["loaded"] != experiment or live is None:
            why = "loading" if state["loading"] == experiment else "not loaded"
            return 409, {"error": f"{experiment} is {why}", "state": state}
        from demo.live import CustomUnavailable, LiveMismatch
        from demo.walk import Walker
        try:
            with self.searching():
                return 200, Walker(live).walk(target, methods, test_index, text)
        except Busy as err:
            return 409, {"error": str(err)}
        except CustomUnavailable as err:
            return 501, {"error": f"typed search unavailable: {err}"}
        except LiveMismatch as err:
            return 422, {"error": f"walk refused: {err}"}
        except (KeyError, ValueError) as err:
            return 400, {"error": str(err).strip("'\"")}

    def _loaded(self, experiment: str):
        """(live, None) for the loaded experiment, else (None, (status, payload)) as the
        other live endpoints answer."""
        if experiment not in self.experiments:
            return None, (400, {"error": f"unknown experiment {experiment!r}"})
        with self.lock:
            live, state = self.live, dict(self.state)
        if state["loaded"] != experiment or live is None:
            why = "loading" if state["loading"] == experiment else "not loaded"
            return None, (409, {"error": f"{experiment} is {why}", "state": state})
        return live, None

    def start_load_run(self, body: dict) -> tuple[int, dict]:
        """POST /api/loadtest/live: a small live load run on the loaded experiment, in a
        background thread holding the search lock; one job at a time."""
        from demo import loadlive, realload
        live, refused = self._loaded(str(body.get("experiment")))
        if refused:
            return refused
        try:
            req = loadlive.parse(body)
            loadlive.make_plan(live.ws, req, "check")
        except loadlive.LimitError as err:
            return 422, {"error": str(err), "limits": loadlive.LIMITS}
        except (TypeError, ValueError) as err:
            return 400, {"error": str(err)}
        except realload.Refused as err:
            return 409, {"error": f"refused: {err}"}
        with self.lock:
            if self.jobs is None:
                self.jobs = loadlive.Jobs()
            if self.jobs.active() is not None:
                return 409, {"error": BUSY, "job": self.jobs.active().id}
            job = self.jobs.new(live.ws.config.name, req)
        threading.Thread(target=self._run_job, args=(job, live), daemon=True).start()
        return 202, job.describe()

    def _run_job(self, job, live) -> None:
        with self.search_lock:  # waits for a query already searching, then holds it
            self.jobs.run(job, live.ws, quiet=self.load_quiet)

    def load_job(self, job_id: str) -> tuple[int, dict]:
        with self.lock:
            job = self.jobs.jobs.get(job_id) if self.jobs is not None else None
        if job is None:
            return 404, {"error": "no such live load job (results are kept in memory for "
                                  "the last 5 jobs only)"}
        return 200, job.describe()

    def stop_job(self, job_id: str) -> tuple[int, dict]:
        with self.lock:
            job = self.jobs.jobs.get(job_id) if self.jobs is not None else None
        if job is None:
            return 404, {"error": "no such live load job"}
        if job.status in ("queued", "running"):
            job.stop.set()
            return 202, job.describe()
        return 200, job.describe()
