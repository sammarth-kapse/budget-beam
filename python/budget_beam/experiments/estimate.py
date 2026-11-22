"""How long a step's timed passes will take, printed before they start.

The equal-recall steps time hundreds of ladder points over thousands of
queries, so a run can last hours. The estimate is each run's counted
distances on half B (offline, from the traces; a library reference is
charged fixed ef's distances at the same list size) times a cost per
distance measured on the spot: one short pass of each run at the middle of
its ladder. It is a guide for planning a quiet machine, not a result.
"""
from __future__ import annotations

import numpy as np

from ..policies import FixedEf
from ..timing import time_runs
from .ladders import LadderPlan, plan_ladders
from .setup import Workspace

PROBE_QUERIES = 200


def _distances(spec, traces, knob) -> float:
    return float(spec.outcome(traces, knob).ndist.sum())


def estimate_seconds(ws: Workspace, plan: LadderPlan) -> dict[str, float]:
    """{name: estimated seconds of timed passes for that run's whole ladder}."""
    specs, fixed = plan.specs, FixedEf(ws.config.search)
    n = min(PROBE_QUERIES, len(plan.picked))
    probe = np.arange(n)
    middle = {name: ladder[len(ladder) // 2] for name, ladder in plan.ladders.items()}
    probes = time_runs(ws.graph, plan.queries[:n], plan.kth[:n],
                       {name: plan.runs[name](knob) for name, knob in middle.items()},
                       ws.config.k, reps=1, warmup=min(50, n))
    reps, out = ws.config.timing["reps"], {}
    for name, ladder in plan.ladders.items():
        # a library reference is charged fixed ef's distances at the same list size
        spec = specs.get(name, fixed)
        traces = plan.traces.get(name, plan.traces_b)
        per_distance = probes[name]["svc_s"] * n / max(_distances(spec, traces.subset(probe),
                                                                   middle[name]), 1.0)
        out[name] = reps * per_distance * sum(_distances(spec, traces, knob)
                                              for knob in ladder)
    return out


def duration(seconds: float) -> str:
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds:.0f} s"


def plan_summary(step: str, plan: LadderPlan, reps: int,
                 estimates: dict[str, float] | None) -> str:
    """One line: ladder points per run, passes, queries, and the estimate."""
    counts = ", ".join(f"{name} {len(ladder)}" for name, ladder in plan.ladders.items())
    line = (f"{step}: {plan.n_points} ladder points ({counts}); {reps} passes over "
            f"{len(plan.picked)} queries")
    if estimates is None:
        return line
    each = ", ".join(f"{name} {duration(s)}" for name, s in estimates.items())
    return (line + f"; estimated {duration(sum(estimates.values()))} of timed passes "
            f"({each}), from a {min(PROBE_QUERIES, len(plan.picked))}-query probe "
            "at each ladder's middle point")


def print_plan(ws: Workspace, step: str, plan: LadderPlan) -> None:
    print(plan_summary(step, plan, ws.config.timing["reps"], estimate_seconds(ws, plan)),
          flush=True)


def plan_pareto(ws: Workspace) -> None:
    """The plan and estimate `run_pareto` prints before it times (its first two
    lines, references included), for `--plan-only`: nothing is timed or written."""
    print_plan(ws, "pareto", plan_ladders(ws, True))
