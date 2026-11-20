"""The live engine: at most one experiment loaded at a time, loaded read-only in a
background thread so the app can show its progress (`demo.live.Live`)."""
from __future__ import annotations

import gc
import threading
import traceback
from pathlib import Path

EXPERIMENTS = {"msmarco1m": "MS MARCO 1M · HNSW", "msmarco1m_nsg": "MS MARCO 1M · NSG",
               "msmarco1m_vamana": "MS MARCO 1M · Vamana", "gist1m": "GIST1M · HNSW"}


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
        with self.search_lock:
            try:
                return 200, live.query(target, query, runs)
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
        with self.search_lock:
            try:
                return 200, live.custom(target, text, runs)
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
        with self.search_lock:
            try:
                return 200, Walker(live).walk(target, methods, test_index, text)
            except CustomUnavailable as err:
                return 501, {"error": f"typed search unavailable: {err}"}
            except LiveMismatch as err:
                return 422, {"error": f"walk refused: {err}"}
            except (KeyError, ValueError) as err:
                return 400, {"error": str(err).strip("'\"")}
