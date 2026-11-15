"""Knob ladders for the equal-recall views (pareto, disk), and their bracket check.

Each policy runs at
- a coarse ladder: the cheapest knob reaching each of 13 recall levels from
  0.90 to 0.99 on half A, which draws the whole curve;
- near each target: the knob closest to the target on each side, by its
  recall on half B. Fixed ef also runs at every integer ef within 0.3 points
  of a target.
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

import numpy as np

from ..evaluate import BRACKET_MAX, bracket, bracket_ok, in_range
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
    """For each target on half B: the nearest candidate on each side (the
    cheapest among equals), however far; with `every`, also every candidate
    within `window`. Compared in float64, as `bracket` does: in float32 a mean
    recall of float32(0.95) would count as reaching 0.95."""
    recall_b = np.asarray(recall_b, np.float64)
    picks = set()
    for t in targets:
        if every:
            picks.update(int(i) for i in np.flatnonzero(np.abs(recall_b - t) <= window + 1e-12))
        below, above = np.flatnonzero(recall_b < t), np.flatnonzero(recall_b >= t)
        if len(below):
            picks.add(int(below[np.argmax(recall_b[below])]))
        if len(above):
            picks.add(int(above[np.argmin(recall_b[above])]))
    return sorted(picks)


def span(recall: np.ndarray) -> tuple[float, float]:
    """(lowest, highest) mean recall over a set of candidate knobs."""
    return float(np.min(recall)), float(np.max(recall))


def knob_ladder(spec: PolicySpec, traces_a: Traces, traces_b: Traces, targets,
                window: float = BRACKET_MAX) -> tuple[list, np.ndarray, np.ndarray]:
    """A policy's ladder (cheapest first), each ladder knob's offline recall on
    B, and the recall on B of every candidate knob."""
    knobs = spec.ladder_knobs()
    recall_a = np.array([spec.outcome(traces_a, knob).recall.mean() for knob in knobs])
    recall_b = np.array([spec.outcome(traces_b, knob).recall.mean() for knob in knobs])
    picks = sorted(set(coarse_ladder(recall_a)) |
                   set(near_targets(recall_b, targets, spec.name == "fixed", window)))
    return [knobs[i] for i in picks], recall_b[picks], recall_b


def reference_ladder(ref, queries, kth, targets, grid, k: int,
                     window: float = BRACKET_MAX) -> tuple[list, np.ndarray, np.ndarray]:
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
                   set(near_targets(rec, targets, window=window)))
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


def measure_ladders(ws: Workspace, with_references: bool = False,
                    bracket_max: float = BRACKET_MAX):
    """Times every policy (and, if asked, every library reference) at each
    point of its ladder on half B, all in the same passes.

    Returns the picked query indices, {name: ladder}, {name: per-point timed
    results}, {name: live loop stopped where the replay said} (None for
    references) and {name: recall on B of every candidate knob}.
    Shared by the pareto and disk steps, at the targets `cfg.curve_targets`.
    `bracket_max` is the guard; only tests on tiny synthetic graphs loosen it.
    """
    cfg, specs = ws.config, ws.specs()
    targets = cfg.curve_targets
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_a, traces_b = ws.test.subset(ws.half_a), ws.test.subset(picked)

    ladders, planned, candidates, kinds = {}, {}, {}, {}
    for name, spec in specs.items():
        ladders[name], planned[name], candidates[name] = knob_ladder(
            spec, traces_a, traces_b, targets, bracket_max)
        kinds[name] = lambda knob, spec=spec: KernelRun(spec.schedule(knob), spec.build(knob))
    for ref in ws.references() if with_references else []:
        ladders[ref.name], planned[ref.name], candidates[ref.name] = reference_ladder(
            ref, queries, kth, targets, cfg.search.fixed_efs, cfg.k, bracket_max)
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
    return picked, ladders, results, matches, candidates
