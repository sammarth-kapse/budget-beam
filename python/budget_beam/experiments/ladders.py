"""Knob ladders for the equal-recall views (pareto, disk), and their bracket check.

Each policy runs at
- a coarse ladder: the cheapest knob reaching each of 13 recall levels from
  0.90 to 0.99 on half A, which draws the whole curve;
- near each target: the knob closest to the target on each side, by its
  recall on half B, at most 0.3 recall points away. Fixed ef runs at every
  integer ef within 0.3 points of a target.
Placing the near-target points on B only decides where B's curve is
sampled, as reading the cost at exactly the target on B already does, and
every policy gets the same treatment. The offline recall on B equals the live
loop's (every run checks that it stopped where the replay says). A library
reference is placed the same way, from untimed searches on B.

A bracket wider than 0.3 recall points on either side of a target fails the
step: before timing (from the offline recall), and after it (from the live
recall, once the records are written).
"""
from __future__ import annotations

import numpy as np

from ..evaluate import BRACKET_MAX, bracket, bracket_ok
from ..metrics import tie_aware_recall
from ..policies import PolicySpec
from ..timing import KernelRun, ReferenceRun, time_runs
from ..traces import Traces
from .setup import Workspace

LADDER = np.linspace(0.90, 0.99, 13)  # recall levels on half A that pick the coarse knobs


class BracketError(RuntimeError):
    """A curve has no point within 0.3 recall points of a target on some side."""

    def __init__(self, message: str, records=()):
        super().__init__(message)
        self.records = list(records)


def coarse_ladder(recall_a: np.ndarray) -> list[int]:
    """Index of the cheapest candidate reaching each ladder level."""
    hits = [np.flatnonzero(recall_a >= level) for level in LADDER]
    return sorted({int(hit[0]) for hit in hits if len(hit)})


def near_targets(recall_b: np.ndarray, targets, every: bool = False,
                 window: float = BRACKET_MAX) -> list[int]:
    """Candidates within `window` of each target on half B: the nearest on
    each side (the cheapest among equals), or every one."""
    picks = set()
    for t in targets:
        inside = np.flatnonzero(np.abs(recall_b - t) <= window + 1e-12)
        if every:
            picks.update(int(i) for i in inside)
            continue
        below, above = inside[recall_b[inside] < t], inside[recall_b[inside] >= t]
        if len(below):
            picks.add(int(below[np.argmax(recall_b[below])]))
        if len(above):
            picks.add(int(above[np.argmin(recall_b[above])]))
    return sorted(picks)


def knob_ladder(spec: PolicySpec, traces_a: Traces, traces_b: Traces, targets,
                window: float = BRACKET_MAX) -> tuple[list, np.ndarray]:
    """A policy's ladder (cheapest first) and each knob's offline recall on B."""
    knobs = spec.ladder_knobs()
    recall_a = np.array([spec.outcome(traces_a, knob).recall.mean() for knob in knobs])
    recall_b = np.array([spec.outcome(traces_b, knob).recall.mean() for knob in knobs])
    picks = sorted(set(coarse_ladder(recall_a)) |
                   set(near_targets(recall_b, targets, spec.name == "fixed", window)))
    return [knobs[i] for i in picks], recall_b[picks]


def reference_ladder(ref, queries, kth, targets, grid, k: int,
                     window: float = BRACKET_MAX) -> tuple[list, np.ndarray]:
    """List sizes for a library's own search, placed on B by untimed searches.

    A reference has no calibration on half A, so its coarse part is also read
    on B: the first size of `grid` (fixed ef's fine grid) reaching each ladder
    level. Near each target, bisection between the grid sizes around it finds
    two consecutive list sizes on either side of the target.
    """
    seen: dict[int, float] = {}

    def recall(ef: int) -> float:
        if ef not in seen:
            seen[ef] = float(tie_aware_recall(ref.search(queries, k, ef)[1], kth).mean())
        return seen[ef]

    grid = [int(ef) for ef in grid]
    coarse = coarse_ladder(np.array([recall(ef) for ef in grid]))
    for t in targets:
        lo = max([ef for ef in grid if recall(ef) < t], default=None)
        above = [ef for ef in grid if recall(ef) >= t and (lo is None or ef > lo)]
        if lo is None or not above:
            continue  # the planned bracket check reports it
        hi = min(above)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if recall(mid) < t else (lo, mid)
    efs = np.array(sorted(seen))
    rec = np.array([seen[ef] for ef in efs])
    picks = sorted({int(np.searchsorted(efs, grid[i])) for i in coarse} |
                   set(near_targets(rec, targets, window=window)))
    return [int(efs[i]) for i in picks], rec[picks]


def _bracket_problems(recalls: dict, targets, limit: float) -> list[str]:
    return [f"{name} at {t}: {bracket(r, t)}" for name, r in recalls.items()
            for t in targets if not bracket_ok(bracket(r, t), limit)]


def check_brackets(records: list[dict], limit: float) -> None:
    """Raises BracketError (carrying the records) if any live curve misses the guard."""
    problems = [f"{r['policy']} at {r['target']}: {r['bracket']}" for r in records
                if not r["bracket_ok"]]
    if problems:
        raise BracketError(f"live curves do not bracket every target within {limit * 100:.1f} "
                           "recall points (records written): " + "; ".join(problems), records)


def measure_ladders(ws: Workspace, with_references: bool = False,
                    bracket_max: float = BRACKET_MAX):
    """Times every policy (and, if asked, every library reference) at each
    point of its ladder on half B, all in the same passes.

    Returns the picked query indices, {name: ladder}, {name: per-point timed
    results} and {name: live loop stopped where the replay said} (None for
    references). Shared by the pareto and disk steps. `bracket_max` is the
    guard; only tests on tiny synthetic graphs loosen it.
    """
    cfg, specs = ws.config, ws.specs()
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_a, traces_b = ws.test.subset(ws.half_a), ws.test.subset(picked)

    ladders, planned, kinds = {}, {}, {}
    for name, spec in specs.items():
        ladders[name], planned[name] = knob_ladder(spec, traces_a, traces_b, cfg.targets,
                                                   bracket_max)
        kinds[name] = lambda knob, spec=spec: KernelRun(spec.schedule(knob), spec.build(knob))
    for ref in ws.references() if with_references else []:
        ladders[ref.name], planned[ref.name] = reference_ladder(
            ref, queries, kth, cfg.targets, cfg.search.fixed_efs, cfg.k, bracket_max)
        kinds[ref.name] = lambda ef, ref=ref: ReferenceRun(ref, ef)
    problems = _bracket_problems(planned, cfg.targets, bracket_max)
    if problems:
        raise BracketError("ladders cannot bracket every target within "
                           f"{bracket_max * 100:.1f} recall points (nothing timed): "
                           + "; ".join(problems))

    # Round robin over the ladders, so each policy's points are spread over a pass.
    runs = {(name, i): kinds[name](ladders[name][i])
            for i in range(max(len(ladder) for ladder in ladders.values()))
            for name in ladders if i < len(ladders[name])}
    timed = time_runs(ws.graph, queries, kth, runs, cfg.k, cfg.timing["reps"])

    results, matches = {}, {}
    for name, ladder in ladders.items():
        results[name] = [timed[(name, i)] for i in range(len(ladder))]
        if name in specs:  # the live loop must stop exactly where the offline replay said
            matches[name] = all(
                bool(np.array_equal(r["final_list"], specs[name].stop_lists(traces_b, knob)))
                for r, knob in zip(results[name], ladder))
        else:
            matches[name] = None
    return picked, ladders, results, matches
