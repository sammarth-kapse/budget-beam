"""A small live load run from the app (task B2): a few seconds of real load on the
experiment the live engine has loaded, open loop only, with the runner's own steps and
checks (demo/realload.py, loadplan.py, loadmeasure.py; nothing re-implemented). Nothing is
written to disk: the result is a run document in memory, shown by demo/loadview.py exactly
as a stored run is.

Steps: quiet check (stored, never a reason to refuse); one untimed pass of every method
(live against replay); fixed ef's capacity, all requests released at once, sized to about
2 s by a short pilot (the pilot's requests are not counted); the open-loop rates from it;
equal recall on the counted requests (the runner's rule); every level and method once, in
increasing load, each run checked (live equals replay without load control) and measured.
"""
from __future__ import annotations

import math
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

from budget_beam.experiments.setup import Workspace

from . import loadmeasure as M
from . import quiet as Q
from . import realload as R
from .load import REPO
from .loadplan import Plan, build_methods
from .loadview import doc_view, quiet_summary
from .methods import LOADTEST_METHODS
from .wording import LOADTEST_LIVE

DEFAULTS = {"methods": ("fixed", "budget_beam", "budget_beam+load_control"),
            "levels": (0.5, 0.95, 1.2), "seconds": 3.0}
WARMUP_S, REPEATS = 1.0, 1
CAPACITY_S, PILOT_N = 2.0, 512
LIMITS = {"methods": 4, "levels": 4, "seconds": 5.0, "total_seconds": 60.0, "max_level": 2.0}
KEEP_JOBS = 5
CAPACITY_NOT_RUN = ("not run: the live run measures fixed ef's capacity only (it sets the "
                    "rates)")
CLOSED_NOT_RUN = "not run: the live run is open loop only"


class LimitError(ValueError):
    """The request is above a limit (422)."""


def parse(body: dict) -> dict:
    """The request with defaults, or LimitError saying the limit; TypeError when malformed."""
    methods = body.get("methods", DEFAULTS["methods"])
    levels = body.get("levels", DEFAULTS["levels"])
    seconds = body.get("seconds", DEFAULTS["seconds"])
    if isinstance(methods, str) or not all(isinstance(m, str) for m in methods):
        raise TypeError("methods must be a list of method ids")
    if isinstance(levels, str) or isinstance(seconds, (str, bool)):
        raise TypeError("levels must be a list of numbers and seconds a number")
    levels, seconds = [float(v) for v in levels], float(seconds)
    unknown = [m for m in methods if m not in LOADTEST_METHODS]
    if unknown:
        raise LimitError(f"unknown methods {unknown}; choose from {list(LOADTEST_METHODS)}")
    if "fixed" not in methods:
        raise LimitError("methods must include fixed (every rate and recall is fixed ef's)")
    if len(set(methods)) > LIMITS["methods"]:
        raise LimitError(f"at most {LIMITS['methods']} methods")
    if not levels or len(set(levels)) > LIMITS["levels"]:
        raise LimitError(f"1 to {LIMITS['levels']} load levels")
    if not all(0 < v <= LIMITS["max_level"] for v in levels):
        raise LimitError(f"load levels above 0 and at most {LIMITS['max_level']:g} (a fraction "
                         "of fixed ef's capacity)")
    if not 0 < seconds <= LIMITS["seconds"]:
        raise LimitError(f"at most {LIMITS['seconds']:g} s per run")
    out = {"methods": [m for m in LOADTEST_METHODS if m in methods],
           "levels": sorted(set(levels)), "seconds": seconds, "warmup": WARMUP_S,
           "repeats": REPEATS}
    out["estimate_seconds"] = estimate(out)
    if out["estimate_seconds"] > LIMITS["total_seconds"]:
        raise LimitError(f"about {out['estimate_seconds']:.0f} s in total; the limit is about "
                         f"{LIMITS['total_seconds']:g} s (fewer methods, levels or seconds)")
    return out


def estimate(req: dict) -> float:
    """Capacity plus every run, each lengthened by its queue drain if the level is above 1
    (as if every method had fixed ef's capacity); untimed passes and checks not included."""
    run = (req["warmup"] + req["seconds"]) * sum(max(1.0, lv) for lv in req["levels"])
    return CAPACITY_S + len(req["methods"]) * run


def make_plan(ws: Workspace, req: dict, job_id: str) -> Plan:
    load = ws.config.load
    plan = Plan(experiment=ws.config.name, target=float(load["target"]),
                workers=int(load["workers"]), load_gain=float(load.get("load_gain", 0.0)),
                methods=tuple(req["methods"]), levels=tuple(req["levels"]), clients=(),
                warmup=req["warmup"], seconds=req["seconds"], closed_seconds=0.0,
                repeats=req["repeats"], idle=0.0, not_quiet=True, run_id=job_id)
    if plan.workers > R.max_workers():
        raise R.Refused(f"{plan.workers} workers > performance cores - 1 = {R.max_workers()}")
    return plan


def looked_busy(check: dict) -> tuple[bool, list[str]]:
    why = list(check.get("not_ok_because") or []) + [
        f"{p['name']} at {p['cpu_percent']:.0f}% CPU" for p in check.get("busy_processes") or []]
    return bool(why), why


def run_live(ws: Workspace, plan: Plan, status=lambda phase, done: None,
             stop: threading.Event | None = None, quiet=None, repo: Path = REPO,
             doc: dict | None = None) -> dict:
    """The whole live run; returns its run document (run.json's shape plus `live`). Raises
    R.Stopped (doc kept, status "stopped") or M.CheckFailed / RuntimeError (a failed check).
    `status(phase, fraction done)` is called as it goes."""
    quiet = quiet or Q.quiet_check
    gate = quiet("live run, start")
    busy, because = looked_busy(gate)
    doc = doc if doc is not None else {}
    doc.update(R.new_doc(ws, plan, gate, LOADTEST_LIVE, quiet=False))
    doc.update(capacity_reasons={}, closed_loop_reason=CLOSED_NOT_RUN,
               live={"label": LOADTEST_LIVE, "written_to_disk": False,
                     "quiet_check": quiet_summary(gate), "machine_looked_busy": busy,
                     "busy_because": because,
                     "quiet_note": "stored, never a reason to refuse a live run",
                     "capacity_seconds_target": CAPACITY_S, "capacity_pilot": None})
    methods = build_methods(ws, plan, repo)
    served = M.Served(ws)
    running = [m for m in methods.values() if m.status == "run"]
    doc["methods"] = {m.id: m.describe() for m in methods.values()}
    weights = {"warm-up": 1.0, "capacity of fixed ef": CAPACITY_S, "matching": 0.5,
               **{f"open loop {m.id} load {lv:g}": (plan.warmup + plan.seconds) * max(1.0, lv)
                  for lv in plan.levels for m in running}}
    total, done = sum(weights.values()), [0.0]

    def phase(name: str) -> None:
        if stop is not None and stop.is_set():
            raise R.Stopped
        status(name, done[0] / total)

    def finished(name: str) -> None:
        done[0] += weights.get(name, 0.0)

    phase("warm-up")
    doc["warm_up"] = R.warm_up(served, running)
    finished("warm-up")
    phase("capacity of fixed ef")
    fixed = methods["fixed"]
    pilot = M.capacity(served, fixed, plan.workers, PILOT_N)
    n = max(PILOT_N, int(math.ceil(CAPACITY_S * pilot)))
    value = M.capacity(served, fixed, plan.workers, n)
    doc["live"]["capacity_pilot"] = {"requests": PILOT_N, "per_s": pilot, "counted": False}
    doc["capacity"]["fixed"] = [{"repeat": 0, "per_s": value, "quiet_check": 0, "requests": n}]
    doc["capacity_reasons"] = {m.id: CAPACITY_NOT_RUN for m in running if m.id != "fixed"}
    finished("capacity of fixed ef")
    phase("matching")
    rates, open_plans = R.set_rates(ws, plan, doc, value)
    running = R.match(ws, plan, methods, served, open_plans, doc, progress=lambda s: None)
    doc["capacity_reasons"] = {m.id: CAPACITY_NOT_RUN for m in running if m.id != "fixed"}
    finished("matching")
    names = [m.id for m in running]
    for li, lv in enumerate(plan.levels):
        which, arrival = open_plans[li, 0]
        for mid in plan.order(names, 0):
            name = f"open loop {mid} load {lv:g}"
            phase(name)
            _, entry = R.serve_run(served, plan, methods[mid], "open_loop", which, arrival, lv,
                                   rates[lv])
            doc["runs"].append({"n": len(doc["runs"]), "kind": "open_loop", "method": mid,
                                "load": lv, "clients": None, "repeat": 0,
                                "seed": plan.open_seed(li, 0), "quiet_check": 0, "file": None,
                                **entry})
            finished(name)
    doc.update(status="complete", finished=datetime.now().isoformat(timespec="seconds"))
    return doc


class Job:
    def __init__(self, job_id: str, experiment: str, req: dict):
        self.id, self.experiment, self.req = job_id, experiment, req
        self.status, self.progress = "queued", 0.0
        self.phase: str | None = None
        self.reason: str | None = None
        self.created = _now()
        self.started: str | None = None
        self.finished: str | None = None
        self.stop = threading.Event()
        self.doc: dict = {}
        self.result: dict | None = None

    def describe(self) -> dict:
        return {"job": self.id, "experiment": self.experiment, "status": self.status,
                "phase": self.phase, "progress": round(self.progress, 4),
                "reason": self.reason, "request": self.req, "label": LOADTEST_LIVE,
                "created": self.created, "started": self.started, "finished": self.finished,
                "stop_requested": self.stop.is_set(), "result": self.result}


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Jobs:
    """The live load jobs in memory (the last KEEP_JOBS), one running at a time."""

    def __init__(self):
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.count = 0

    def new(self, experiment: str, req: dict) -> Job:
        self.count += 1
        job = Job(f"live-{datetime.now():%H%M%S}-{self.count}", experiment, req)
        self.jobs[job.id] = job
        while len(self.jobs) > KEEP_JOBS:
            oldest = next(j for j in self.jobs.values())
            if oldest.status in ("queued", "running"):
                break
            self.jobs.pop(oldest.id)
        return job

    def active(self) -> Job | None:
        return next((j for j in self.jobs.values() if j.status in ("queued", "running")), None)

    def run(self, job: Job, ws: Workspace, quiet=None, repo: Path = REPO) -> None:
        """Runs the job to its end in this thread (the engine holds its search lock)."""
        job.status, job.started, job.phase = "running", _now(), "quiet check"

        def status(phase, fraction):
            job.phase, job.progress = phase, fraction

        try:
            plan = make_plan(ws, job.req, job.id)
            run_live(ws, plan, status, job.stop, quiet, repo, doc=job.doc)
        except R.Stopped:
            job.doc.update(status="stopped", status_reason="stopped by request",
                           finished=_now())
            job.status, job.reason = "stopped", "stopped by request"
            job.result = doc_view(job.doc)
        except Exception as err:  # a failed check (or any error) ends the job: no numbers
            job.status, job.reason = "failed", f"{type(err).__name__}: {err}"
        else:
            job.status, job.progress, job.phase = "complete", 1.0, "done"
            job.result = doc_view(job.doc)
        job.finished = _now()
