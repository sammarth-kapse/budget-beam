"""The load test's plan (task B1): its parameters, the request timetables, the methods at
their knobs, equal recall before the measured runs, and a run-time estimate. Nothing
here is timed.

Equal recall (DECISIONS 29, one rule for every adaptive method): a method starts at its
knob calibrated on half A and moves only towards more thorough knobs until its hits on
the requests counted at every load level and repeat are at least fixed ef's on the same
requests. Without load control a query's stop does not depend on load, so this is known
from the cached half-B traces before any request is served. The counted requests of a
level are those whose scheduled arrival falls in the measured window, so they depend on
the rate, which is a fraction of fixed ef's measured capacity: fixed ef's capacity is
therefore measured first (it does not depend on any adaptive knob), then the knobs are
matched, then the other methods' capacities are measured at their matched knobs.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from budget_beam.calibrate import calibrate
from budget_beam.experiments.loaded import RecallMismatch
from budget_beam.experiments.setup import Workspace
from budget_beam.experiments.tuned_caps import cap_spec
from budget_beam.policies import BudgetBeam, FixedEf, OneShot, PolicySpec
from budget_beam.server import poisson_arrivals, request_plan

from .methods import LOADTEST_METHODS, TUNED
from .wording import LOADTEST_KNOB_SOURCE, LOADTEST_LABELS

CAPACITY_SEED, CAPACITY_N = 99, 30000  # as experiments/loaded.py::_saturated_throughput
# Untimed work after each run (answer distances, checks, npz compression), for estimates.
BOOKKEEPING_S, BOOKKEEPING_PER_REQUEST_S = 0.5, 1.5e-6


@dataclass
class Plan:
    experiment: str
    target: float
    workers: int
    load_gain: float
    methods: tuple = LOADTEST_METHODS
    levels: tuple = (0.5, 0.8, 0.95, 1.2, 1.5, 1.8)
    clients: tuple = (1, 2, 4, 7, 14, 28)
    warmup: float = 3.0
    seconds: float = 30.0
    closed_seconds: float = 15.0
    repeats: int = 3
    idle: float = 2.0
    not_quiet: bool = False
    run_id: str = ""

    def __post_init__(self):
        unknown = [m for m in self.methods if m not in LOADTEST_METHODS]
        if unknown:
            raise ValueError(f"unknown methods {unknown}; choose from {LOADTEST_METHODS}")
        if "fixed" not in self.methods:
            raise ValueError("--methods must include fixed (every rate and recall is fixed ef's)")
        self.methods = tuple(m for m in LOADTEST_METHODS if m in self.methods)
        self.levels, self.clients = tuple(sorted(self.levels)), tuple(sorted(self.clients))
        if self.repeats < 1 or self.workers < 1 or any(c < 1 for c in self.clients):
            raise ValueError("repeats, workers and clients must be at least 1")

    def open_seed(self, level_index: int, repeat: int) -> int:
        """Request plan seed (arrivals use seed + 1, as server/load.run_load)."""
        return 1000 + 100 * level_index + 2 * repeat

    def closed_seed(self, clients_index: int, repeat: int) -> int:
        return 5000 + 100 * clients_index + 2 * repeat

    def order(self, names: list[str], repeat: int) -> list[str]:
        """The method order, rotated every repeat."""
        if not names:
            return []
        shift = repeat % len(names)
        return names[shift:] + names[:shift]

    def as_dict(self) -> dict:
        return {**asdict(self), "seeds": {
            "open_loop": "request plan 1000 + 100 * level index + 2 * repeat (arrivals: + 1)",
            "closed_loop": "request plan 5000 + 100 * clients index + 2 * repeat",
            "capacity": f"{CAPACITY_N} requests drawn with default_rng({CAPACITY_SEED}), the "
                        "same every repeat"}}


def open_requests(n_queries: int, rate: float, plan: Plan, seed: int):
    """Which query each request runs and its scheduled arrival (seconds), for every request
    arriving before the window ends. Prefixes of server/load's plan and arrivals."""
    horizon = plan.warmup + plan.seconds
    n = int(rate * horizon + 8 * math.sqrt(rate * horizon) + 64)
    while True:
        arrival = poisson_arrivals(rate, n, seed + 1)
        if arrival[-1] >= horizon:
            break
        n *= 2
    n = int(np.searchsorted(arrival, horizon))
    return request_plan(n_queries, n, seed), np.ascontiguousarray(arrival[:n])


def counted_open(arrival: np.ndarray, plan: Plan) -> np.ndarray:
    return (arrival >= plan.warmup) & (arrival < plan.warmup + plan.seconds)


def matched_knob(spec: PolicySpec, traces_b, start, fixed_hits: np.ndarray,
                 plans: list[np.ndarray]):
    """loaded.matched_knob for any policy: the cheapest knob from `start` towards more
    thorough ones whose hits on every plan are at least fixed ef's. Sums are taken as
    per-query counts times hits (exact integers), so long plans stay cheap."""
    knobs, k = spec.knobs(), traces_b.ids.shape[-1]
    counts = np.stack([np.bincount(p, minlength=len(traces_b)) for p in plans]).astype(np.int64)
    need = counts @ np.asarray(fixed_hits, np.int64)
    for knob in knobs[int(np.flatnonzero(knobs == start)[0]):]:
        hits = np.rint(spec.outcome(traces_b, knob).recall * k).astype(np.int64)
        if np.all(counts @ hits >= need):
            return knob
    raise RecallMismatch(f"no {spec.name} knob reaches fixed ef's recall on the served requests")


@dataclass
class Method:
    id: str
    label: str
    tuned: bool
    status: str = "run"           # "run" or "skipped"
    reason: str | None = None
    spec: PolicySpec | None = field(default=None, repr=False)
    load_gain: float = 0.0
    knob_half_a: float | None = None
    knob: float | None = None
    knob_source: str | None = None
    cap: int | str | None = None
    calibration: dict = field(default_factory=dict)

    def schedule_policy(self):
        return self.spec.schedule(self.knob), self.spec.build(self.knob)

    def describe(self) -> dict:
        num = (lambda v: None if v is None else float(v))
        return {"id": self.id, "label": self.label, "tuned": self.tuned, "status": self.status,
                "reason": self.reason, "load_gain": self.load_gain,
                "knob_calibration": num(self.knob_half_a), "knob": num(self.knob),
                "knob_moved": None if self.knob is None else bool(self.knob != self.knob_half_a),
                "knob_source": self.knob_source, "cap": self.cap,
                "calibration": self.calibration}


def _nearest(spec: PolicySpec, knob: float):
    knobs = spec.knobs()
    return knobs[int(np.argmin(np.abs(knobs - knob)))]


def chosen_cap(repo: Path, experiment: str, target: float) -> tuple[int | str | None, str | None]:
    """one_shot's cap from the committed tuned_caps choice record, or (None, why not)."""
    path = repo / "results" / experiment / "tuned/caps" / f"choice_{target}_one_shot.json"
    if not path.exists():
        return None, f"skipped: no tuned_caps record for this target ({path.relative_to(repo)})"
    cap = json.loads(path.read_text()).get("chosen_cap")
    if cap is None:
        return None, "skipped: no cap chosen for this target on the calibration queries"
    return cap, None


def build_methods(ws: Workspace, plan: Plan, repo: Path) -> dict[str, Method]:
    """Every planned method at its knob calibrated on half A (`calibrate`)."""
    cfg, traces_a = ws.config, ws.test.subset(ws.half_a)
    out = {}
    for mid in plan.methods:
        m = Method(mid, LOADTEST_LABELS[mid], mid in TUNED)
        if mid == "fixed":
            m.spec = FixedEf(cfg.search)
        elif mid in ("budget_beam", "budget_beam+load_control"):
            m.spec = BudgetBeam(cfg.search, ws.models, **cfg.budget_beam)
        elif mid == "one_shot":
            m.spec = OneShot(cfg.search, ws.models)
        else:
            cap, why = chosen_cap(repo, cfg.name, plan.target)
            if why:
                m.status, m.reason = "skipped", why
            else:
                m.cap = cap
                m.spec = cap_spec(ws, "one_shot", None if cap == "none" else int(cap))
        if mid == "budget_beam+load_control":
            m.load_gain = float(plan.load_gain)
            if m.load_gain <= 0:
                m.status, m.reason = "skipped", "skipped: load control is off in this " \
                                                "configuration (load_gain 0)"
        if m.spec is not None:
            cal = calibrate(m.spec, traces_a, plan.target)
            m.knob_half_a = _nearest(m.spec, cal.knob) if mid != "fixed" else cal.knob
            m.knob = m.knob_half_a
            m.knob_source = LOADTEST_KNOB_SOURCE["calibration"]
            m.calibration = {"margin": cal.margin, "reached": bool(cal.reachable)}
        out[mid] = m
    return out


def match_methods(ws: Workspace, methods: dict[str, Method], plans: list[np.ndarray]) -> None:
    """Sets every adaptive method's knob by the equal-recall rule. The load-control row is
    Budget Beam's spec from Budget Beam's half-A knob, so it gets Budget Beam's matched knob
    (checked when both run); under load it gives up recall by design."""
    traces_b, k = ws.test.subset(ws.half_b), ws.config.k
    fixed = methods["fixed"]
    fixed_hits = np.rint(fixed.spec.outcome(traces_b, fixed.knob).recall * k)
    for mid, m in methods.items():
        if mid == "fixed" or m.status != "run":
            continue
        try:
            knob = matched_knob(m.spec, traces_b, m.knob_half_a, fixed_hits, plans)
        except RecallMismatch as err:
            m.status, m.reason, m.knob = "skipped", f"skipped: {err}", None
            continue
        m.knob = knob
        m.knob_source = LOADTEST_KNOB_SOURCE[
            "load_control" if mid == "budget_beam+load_control" else
            "matched" if knob != m.knob_half_a else "calibration"]
    bb, lc = methods.get("budget_beam"), methods.get("budget_beam+load_control")
    if bb is not None and lc is not None and lc.knob is not None and lc.knob != bb.knob:
        raise RuntimeError("the load-control row's knob differs from Budget Beam's")


def mean_dist(ws: Workspace, m: Method) -> float:
    return float(m.spec.outcome(ws.test.subset(ws.half_b), m.knob).ndist.mean())


def estimate(plan: Plan, capacity: dict[str, float | None]) -> dict:
    """Requests and run time from a capacity per method (requests per second); a drain
    after an overloaded window takes (offered / capacity - 1) x the window."""
    fixed = capacity.get("fixed")
    if not fixed:
        return {"available": False, "reason": "no capacity estimate (no recorded loaded run; "
                "give --capacity-guess)"}
    run = [m for m, c in capacity.items() if c]
    horizon, closed = plan.warmup + plan.seconds, plan.warmup + plan.closed_seconds
    open_s = drain = open_req = closed_req = 0.0
    for level in plan.levels:
        rate = level * fixed
        for m in run:
            d = max(0.0, rate / capacity[m] - 1.0) * horizon
            drain += d * plan.repeats
            open_s += (horizon + d + plan.idle) * plan.repeats
            open_req += rate * horizon * plan.repeats
    closed_s = len(plan.clients) * len(run) * plan.repeats * (closed + plan.idle)
    for c in plan.clients:
        for m in run:
            closed_req += min(1.0, c / plan.workers) * capacity[m] * closed * plan.repeats
    cap_s = sum(CAPACITY_N / capacity[m] + plan.idle for m in run) * plan.repeats
    checks = plan.repeats * 4 + 1
    n_runs = (len(plan.levels) + len(plan.clients)) * len(run) * plan.repeats
    bookkeeping = n_runs * BOOKKEEPING_S + (open_req + closed_req) * BOOKKEEPING_PER_REQUEST_S
    total = open_s + closed_s + cap_s + checks * 1.0 + bookkeeping
    return {"available": True, "open_loop_requests": int(open_req),
            "closed_loop_requests": int(closed_req), "open_loop_seconds": open_s,
            "of_which_queue_drain_seconds": drain, "closed_loop_seconds": closed_s,
            "capacity_seconds": cap_s, "quiet_check_seconds": checks * 1.0,
            "bookkeeping_seconds": bookkeeping, "n_runs": n_runs,
            "total_seconds": total, "disk_bytes_at_most": int((open_req + closed_req) * 26),
            "not_included": "loading the experiment, the untimed passes and matching knobs "
                            "(about a minute on MS MARCO 1M)"}
