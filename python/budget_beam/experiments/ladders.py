"""Knob ladders for the equal-recall views (pareto, disk), and their bracket check.

Each policy runs at
- a coarse ladder: the cheapest knob reaching each of 13 recall levels from
  0.90 to 0.99 on half A, which draws the whole curve;
- near each target: the knob closest to the target on each side, by its
  recall on half B. Fixed ef and one_shot, whose stops are integer list
  sizes, also run at the next knob out on each side (`PolicySpec.side_points`
  = 2): the two list sizes that bracket the target plus one more each way,
  not every integer within 0.3 points (docs/DECISIONS.md row 40);
- beyond the lowest and the highest target: one knob at least 1 recall point
  further out, or the end of the knob range if none is that far (row 45), so
  that bootstrap draws, which move a curve by a few tenths of a point, still
  reach those targets.
Placing the near-target points on B only decides where B's curve is
sampled, as reading the cost at exactly the target on B already does, and
every policy gets the same treatment. The offline recall on B equals the live
loop's (every run checks that it stopped where the replay says). A library
reference is placed the same way, from untimed searches on B.

A bracket wider than 0.3 recall points on either side of a target fails the
step: before timing (from the offline recall), and after it (from the live
recall, once the records are written). Two cases are reported instead of
failing (docs/DECISIONS.md row 34), since no ladder could do better:
- out of range: the target lies outside the policy's knob range (below its
  cheapest knob's recall or above its most thorough one's, on half B). Every
  staged rule starts at the first checkpoint and no search goes past the last
  one: for example 0.99 on GIST1M, where a plain search at L = 1024 stays near
  0.98;
- knob limit: inside the range, but even the two candidate knobs nearest the
  target are farther apart than the guard (consecutive integer ef at small
  ef; many queries crossing a forest's discrete prediction at once). The
  ladder holds those two knobs, and the record gives the width.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..evaluate import BRACKET_MAX, bracket, bracket_ok, in_range
from ..metrics import tie_aware_recall
from ..policies import PolicySpec
from ..timing import KernelRun, ReferenceRun, time_runs
from ..traces import Traces
from .setup import Workspace

LADDER = np.linspace(0.90, 0.99, 13)  # recall levels on half A that pick the coarse knobs
OUTER = 0.01  # recall beyond the lowest and the highest target for one more ladder point


class BracketError(RuntimeError):
    """A curve has no point within 0.3 recall points of a target on some side."""

    def __init__(self, message: str, records=()):
        super().__init__(message)
        self.records = list(records)


def coarse_ladder(recall_a: np.ndarray) -> list[int]:
    """Index of the cheapest candidate reaching each ladder level."""
    hits = [np.flatnonzero(recall_a >= level) for level in LADDER]
    return sorted({int(hit[0]) for hit in hits if len(hit)})


def _cheapest_of_levels(recall_b: np.ndarray, side: np.ndarray, levels: np.ndarray) -> set:
    """The cheapest candidate (lowest index) of `side` at each recall level."""
    return {int(side[np.flatnonzero(recall_b[side] == level)[0]]) for level in levels}


def near_targets(recall_b: np.ndarray, targets, per_side: int = 1) -> list[int]:
    """For each target on half B: the `per_side` nearest distinct recall levels
    on each side, however far, and the cheapest candidate at each level.

    Distinct levels, so a run of knobs with the same outcome (one_shot offsets
    that pick the same list sizes) counts once. Compared in float64, as
    `bracket` does: in float32 a mean recall of float32(0.95) would count as
    reaching 0.95."""
    recall_b = np.asarray(recall_b, np.float64)
    picks = set()
    for t in targets:
        below, above = np.flatnonzero(recall_b < t), np.flatnonzero(recall_b >= t)
        if len(below):
            levels = np.unique(recall_b[below])[::-1][:per_side]
            picks |= _cheapest_of_levels(recall_b, below, levels)
        if len(above):
            levels = np.unique(recall_b[above])[:per_side]
            picks |= _cheapest_of_levels(recall_b, above, levels)
    return sorted(picks)


def outer_points(recall_b: np.ndarray, targets, margin: float = OUTER) -> list[int]:
    """Beyond the lowest target, the candidate nearest to `margin` below it;
    beyond the highest, the one nearest to `margin` above it; where no knob is
    that far out, the end of the knob range. The cheapest at its recall level.

    A ladder that ended at the nearest point to an end target missed that
    target in about half of the bootstrap draws."""
    recall_b = np.asarray(recall_b, np.float64)
    if not len(recall_b):
        return []
    lo, hi = min(targets) - margin, max(targets) + margin
    below, above = recall_b[recall_b <= lo], recall_b[recall_b >= hi]
    levels = np.array([below.max() if len(below) else recall_b.min(),
                       above.min() if len(above) else recall_b.max()])
    return sorted(_cheapest_of_levels(recall_b, np.arange(len(recall_b)), levels))


def span(recall: np.ndarray) -> tuple[float, float]:
    """(lowest, highest) mean recall over a set of candidate knobs."""
    return float(np.min(recall)), float(np.max(recall))


def knob_ladder(spec: PolicySpec, traces_a: Traces, traces_b: Traces,
                targets) -> tuple[list, np.ndarray, np.ndarray]:
    """A policy's ladder (cheapest first), each ladder knob's offline recall on
    B, and the recall on B of every candidate knob."""
    knobs = spec.ladder_knobs()
    recall_a = np.array([spec.outcome(traces_a, knob).recall.mean() for knob in knobs])
    recall_b = np.array([spec.outcome(traces_b, knob).recall.mean() for knob in knobs])
    picks = sorted(set(coarse_ladder(recall_a)) |
                   set(near_targets(recall_b, targets, spec.side_points)) |
                   set(outer_points(recall_b, targets)))
    return [knobs[i] for i in picks], recall_b[picks], recall_b


def reference_ladder(ref, queries, kth, targets, grid,
                     k: int) -> tuple[list, np.ndarray, np.ndarray]:
    """List sizes for a library's own search, placed on B by untimed searches,
    their recall, and the recall of every list size searched (the candidates).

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
                   set(near_targets(rec, targets)) | set(outer_points(rec, targets)))
    return [int(efs[i]) for i in picks], rec[picks], rec


def bracket_fields(candidates, target: float, limit: float = BRACKET_MAX) -> dict:
    """Record fields: whether any knob reaches `target` (`target_in_range`), the
    bracket of all candidate knobs (`knob_bracket`), and whether that bracket is
    already wider than the guard (`bracket_knob_limit`)."""
    if candidates is None or not len(candidates):
        return {"recall_range": None, "target_in_range": True, "knob_bracket": None,
                "bracket_knob_limit": False}
    candidates = np.asarray(candidates, np.float64)
    recall_span = span(candidates)
    reach = in_range(recall_span, target)
    knob = bracket(candidates, target)
    return {"recall_range": list(recall_span), "target_in_range": reach, "knob_bracket": knob,
            "bracket_knob_limit": bool(reach and not bracket_ok(knob, limit))}


def _same(a: dict | None, b: dict | None, tol: float = 1e-6) -> bool:
    return a is not None and b is not None and all(abs(a[s] - b[s]) <= tol for s in a)


def bracket_problem(b: dict | None, fields: dict, limit: float) -> bool:
    """A bracket wider than the guard for any reason but the knob's own range
    or resolution (then the ladder already holds the nearest candidates)."""
    if not fields.get("target_in_range", True) or bracket_ok(b, limit):
        return False
    return not (fields.get("bracket_knob_limit") and _same(b, fields.get("knob_bracket")))


def _bracket_problems(recalls: dict, candidates: dict, targets, limit: float) -> list[str]:
    return [f"{name} at {t}: {bracket(r, t)}" for name, r in recalls.items() for t in targets
            if bracket_problem(bracket(r, t), bracket_fields(candidates[name], t, limit), limit)]


def check_brackets(records: list[dict], limit: float) -> None:
    """Raises BracketError (carrying the records) if a live curve misses the
    guard at a target for any reason but a reported range or knob limit."""
    problems = [f"{r['policy']} at {r['target']}: {r['bracket']}" for r in records
                if bracket_problem(r["bracket"], r, limit)]
    if problems:
        raise BracketError(f"live curves do not bracket every target within {limit * 100:.1f} "
                           "recall points (records written): " + "; ".join(problems), records)


@dataclass
class LadderPlan:
    """What a step will time: the queries of half B and every run's ladder."""
    picked: np.ndarray          # test-query indices (half B, up to max_queries)
    queries: np.ndarray
    kth: np.ndarray
    traces_b: Traces            # the default grid's traces of the picked queries
    ladders: dict               # {name: knobs, cheapest first}
    candidates: dict            # {name: recall on B of every candidate knob}
    runs: dict = field(repr=False)  # {name: knob -> KernelRun | ReferenceRun}
    specs: dict = field(default_factory=dict, repr=False)   # {policy name: PolicySpec}
    # {policy name: its traces of the picked queries}, on that policy's own grid
    traces: dict = field(default_factory=dict, repr=False)

    @property
    def n_points(self) -> int:
        return sum(len(ladder) for ladder in self.ladders.values())


def plan_ladders(ws: Workspace, with_references: bool = False,
                 bracket_max: float = BRACKET_MAX, rows: dict | None = None) -> LadderPlan:
    """Places every policy's (and, if asked, every library reference's) ladder
    on half B and checks the brackets before anything is timed.

    Shared by the pareto and disk steps, at the targets `cfg.curve_targets`.
    `bracket_max` is the guard; only tests on tiny synthetic graphs loosen it.
    `rows` ({name: (spec, traces of every test query)}) lets a policy run on
    traces of its own checkpoint grid (the tuned steps); by default every
    configured policy runs on the workspace's test traces.
    """
    cfg = ws.config
    if rows is None:
        rows = {name: (spec, ws.test) for name, spec in ws.specs().items()}
    targets = cfg.curve_targets
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_b = ws.test.subset(picked)

    ladders, planned, candidates, kinds, specs, row_traces = {}, {}, {}, {}, {}, {}
    for name, (spec, test) in rows.items():
        specs[name], row_traces[name] = spec, test.subset(picked)
        ladders[name], planned[name], candidates[name] = knob_ladder(
            spec, test.subset(ws.half_a), row_traces[name], targets)
        kinds[name] = lambda knob, spec=spec: KernelRun(spec.schedule(knob), spec.build(knob))
    for ref in ws.references() if with_references else []:
        ladders[ref.name], planned[ref.name], candidates[ref.name] = reference_ladder(
            ref, queries, kth, targets, cfg.search.fixed_efs, cfg.k)
        kinds[ref.name] = lambda ef, ref=ref: ReferenceRun(ref, ef)
    problems = _bracket_problems(planned, candidates, targets, bracket_max)
    if problems:
        raise BracketError("ladders cannot bracket every target within "
                           f"{bracket_max * 100:.1f} recall points (nothing timed): "
                           + "; ".join(problems))
    for name, ladder in ladders.items():
        fields = {t: bracket_fields(candidates[name], t, bracket_max) for t in targets}
        lo, hi = span(candidates[name])
        out = [t for t, f in fields.items() if not f["target_in_range"]]
        limit = [t for t, f in fields.items() if f["bracket_knob_limit"]]
        print(f"{name}: {len(ladder)} ladder points; recall on B spans {lo:.4f} to {hi:.4f}"
              + (f"; out of range at {out}" if out else "")
              + (f"; knob limit at {limit}" if limit else ""))
    return LadderPlan(picked, queries, kth, traces_b, ladders, candidates, kinds, specs,
                      row_traces)


def time_ladders(ws: Workspace, plan: LadderPlan) -> dict:
    """Times every run at each point of its ladder, all in the same passes:
    {name: per-point timed results}."""
    ladders = plan.ladders
    # Round robin over the ladders, so each policy's points are spread over a pass.
    runs = {(name, i): plan.runs[name](ladders[name][i])
            for i in range(max(len(ladder) for ladder in ladders.values()))
            for name in ladders if i < len(ladders[name])}
    timed = time_runs(ws.graph, plan.queries, plan.kth, runs, ws.config.k,
                      ws.config.timing["reps"])
    return {name: [timed[(name, i)] for i in range(len(ladder))]
            for name, ladder in ladders.items()}


def replay_matches(ws: Workspace, plan: LadderPlan, results: dict) -> dict:
    """{name: the live loop stopped exactly where the offline replay said at
    every ladder point} (None for library references)."""
    specs = plan.specs
    return {name: all(bool(np.array_equal(r["final_list"],
                                          specs[name].stop_lists(plan.traces[name], knob)))
                      for r, knob in zip(results[name], ladder)) if name in specs else None
            for name, ladder in plan.ladders.items()}
