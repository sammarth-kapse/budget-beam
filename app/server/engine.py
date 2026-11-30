"""The live engine: the resident experiments (by default MS MARCO HNSW and NSG, loaded one
after the other in the background at start and never evicted) and one extra slot for any
other experiment, replaced when another is loaded (`demo.live.Live`). Loads and searches
share one lock, so no live timing is ever taken while an engine is loading."""
from __future__ import annotations

import gc
import os
import subprocess
import threading
import traceback
from collections import deque
from pathlib import Path
from typing import Any

from demo.wording import GRAPH_LABELS

EXPERIMENTS = dict(GRAPH_LABELS)
RESIDENT = ("msmarco1m", "msmarco1m_nsg")


def rss_mib() -> float | None:
    """This process's resident memory now (ps reports KiB), or None when ps is unavailable."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True,
                             text=True, timeout=5, check=True).stdout
        return int(out.strip()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


class Engine:
    """Resident experiments stay loaded; every other one shares a single extra slot."""

    def __init__(self, experiments: dict[str, tuple[str, Path | None]], loader=None,
                 resident: tuple[str, ...] = ()):
        unknown = [e for e in resident if e not in experiments]
        if unknown:
            raise KeyError(f"unknown experiment {unknown[0]!r}")
        self.experiments = experiments  # id -> (label, config path or None for the default)
        self.loader = loader
        self.resident = tuple(dict.fromkeys(resident))
        self.slots: dict[str, Any] = {}  # id -> Live, resident ones and at most one extra
        self.extra: str | None = None       # the id in the extra slot (loaded or loading)
        self.queue: deque[str] = deque()
        self.state = {"loaded": None, "loading": None, "progress": "", "error": None,
                      "load_seconds": None}
        self.errors: dict[str, str] = {}
        self.lock = threading.Lock()         # guards state, slots and the queue
        self.search_lock = threading.Lock()  # one live query or one load at a time
        self.resident_ready = threading.Event()
        self._worker: threading.Thread | None = None
        if not self.resident:
            self.resident_ready.set()

    @property
    def live(self):
        """The most recently loaded experiment's engine (callers of the one-slot engine)."""
        with self.lock:
            return self.slots.get(self.state["loaded"])

    def snapshot(self) -> dict:
        with self.lock:
            ready = [e for e in self.experiments if e in self.slots]
            infos = {e: self.slots[e].experiment_info() for e in ready}
            return {**self._state_locked(), "resident": list(self.resident),
                    "errors": dict(self.errors),
                    "experiments": [{"id": k, "label": label}
                                    for k, (label, _) in self.experiments.items()],
                    "info": infos.get(self.state["loaded"]), "infos": infos}

    def start(self) -> None:
        """Queue the resident experiments, in order (they load one after the other)."""
        for experiment in self.resident:
            self.load(experiment)

    def load(self, experiment: str) -> dict:
        if experiment not in self.experiments:
            raise KeyError(f"unknown experiment {experiment!r}")
        with self.lock:
            busy = (experiment in self.slots or self.state["loading"] == experiment
                    or experiment in self.queue)
            if not busy:
                if experiment not in self.resident:
                    # a newer request for the extra slot replaces one still waiting
                    self.queue = deque(e for e in self.queue if e in self.resident)
                self.errors.pop(experiment, None)
                self.queue.append(experiment)
                if self.state["error"] and not self.state["loading"]:
                    self.state["error"] = None
                if self._worker is None or not self._worker.is_alive():
                    self._worker = threading.Thread(target=self._drain, daemon=True)
                    self._worker.start()
            return self._state_locked()

    def _state_locked(self) -> dict:
        nxt = self.state["loading"] or (self.queue[0] if self.queue else None)
        return {**self.state, "loading": nxt, "ready": [e for e in self.experiments
                                                         if e in self.slots],
                "queued": list(self.queue)}

    def _progress(self, text: str) -> None:
        with self.lock:
            self.state["progress"] = text

    def _drain(self) -> None:
        while True:
            with self.lock:
                if not self.queue:
                    self._worker = None
                    return
                experiment = self.queue.popleft()
                self.state.update(loading=experiment, progress="waiting for a live search to finish",
                                  load_seconds=None)
            with self.search_lock:  # never load while a live search is timed, or the reverse
                self._load(experiment)

    def _load(self, experiment: str) -> None:
        from demo.live import load_timed  # the core loads only when an experiment does
        with self.lock:
            self.state["progress"] = "starting"
            if experiment not in self.resident and self.extra is not None:
                self.slots.pop(self.extra, None)  # the extra slot holds one experiment
                if self.state["loaded"] == self.extra:
                    self.state["loaded"] = next((e for e in self.resident if e in self.slots), None)
            if experiment not in self.resident:
                self.extra = experiment
        gc.collect()
        try:
            config = self.experiments[experiment][1]
            live, seconds = (self.loader or load_timed)(experiment, config, self._progress)
        except Exception as err:  # reported to the app, never a number
            traceback.print_exc()
            with self.lock:
                message = f"{type(err).__name__}: {err}"
                self.errors[experiment] = message
                if self.extra == experiment:
                    self.extra = None
                self.state.update(loading=None, error=message, progress="")
            self._check_resident()
            return
        with self.lock:
            self.slots[experiment] = live
            self.state.update(loaded=experiment, loading=None, progress="ready", error=None,
                              load_seconds=round(seconds, 1))
        self._check_resident()

    def _check_resident(self) -> None:
        with self.lock:
            done = all(e in self.slots or e in self.errors for e in self.resident)
        if done:
            self.resident_ready.set()

    def _run(self, experiment: str, call) -> tuple[int, dict]:
        """Run one live call on a ready experiment, after any load in progress finishes."""
        if experiment not in self.experiments:
            return 400, {"error": f"unknown experiment {experiment!r}"}
        with self.lock:
            ready = experiment in self.slots
            state = self._state_locked()
        if not ready:
            why = "loading" if experiment == state["loading"] or experiment in state["queued"] \
                else "not loaded"
            return 409, {"error": f"{experiment} is {why}", "state": state}
        with self.search_lock:
            with self.lock:  # the extra slot may have been replaced while this call waited
                live = self.slots.get(experiment)
                state = self._state_locked()
            if live is None:
                return 409, {"error": f"{experiment} is not loaded", "state": state}
            return call(live)

    def query(self, experiment: str, target: str, query: int, runs: int) -> tuple[int, dict]:
        from demo.live import LiveMismatch

        def call(live):
            try:
                return 200, live.query(target, query, runs)
            except LiveMismatch as err:
                return 422, {"error": f"live search refused: {err}"}
            except (KeyError, ValueError) as err:
                return 400, {"error": str(err).strip("'\"")}
        return self._run(experiment, call)

    def custom(self, experiment: str, target: str, text: str, runs: int) -> tuple[int, dict]:
        """Typed text (MS MARCO only): every method, live; never a held-out result."""
        from demo.live import CustomUnavailable, LiveMismatch

        def call(live):
            try:
                return 200, live.custom(target, text, runs)
            except CustomUnavailable as err:
                return 501, {"error": f"typed search unavailable: {err}"}
            except LiveMismatch as err:
                return 422, {"error": f"live search refused: {err}"}
            except (KeyError, ValueError) as err:
                return 400, {"error": str(err).strip("'\"")}
        return self._run(experiment, call)

    def walk(self, experiment: str, target: str, methods, test_index: int | None = None,
             text: str | None = None) -> tuple[int, dict]:
        """The search walk of one query (a test index or typed text), made on demand
        (`demo.walk`); 422 if a walk's stop or top-k differs from the checked search."""
        from demo.live import CustomUnavailable, LiveMismatch
        from demo.walk import Walker

        def call(live):
            try:
                return 200, Walker(live).walk(target, methods, test_index, text)
            except CustomUnavailable as err:
                return 501, {"error": f"typed search unavailable: {err}"}
            except LiveMismatch as err:
                return 422, {"error": f"walk refused: {err}"}
            except (KeyError, ValueError) as err:
                return 400, {"error": str(err).strip("'\"")}
        return self._run(experiment, call)
