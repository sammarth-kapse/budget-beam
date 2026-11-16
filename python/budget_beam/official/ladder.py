"""Where to sample the authors' plain HNSW: integer efSearch values that
bracket every recall level we read it at.

Their search has no order property, so a plain curve cannot be read off one
deep search as ours is (list curves); each efSearch is its own run. For each
level we keep a pair of adjacent integers with recall below and at or above it,
found by bisection from a coarse grid (the invariant holds even if recall is
not monotone in efSearch), plus one more integer on each side (as fixed ef
gets in pareto, DECISIONS 40), and the grid points about 1 recall point
beyond the lowest and highest level (DECISIONS 45). Levels are placed by
recall on half B, which only decides where the curve is sampled (DECISIONS 24).
"""
from __future__ import annotations

from typing import Callable

END_MARGIN = 0.01  # the ladder reaches this far past the end levels where it can


def plan_ladder(recall_at: Callable[[list[int]], dict[int, float]], levels, coarse: list[int],
                ef_min: int, ef_max: int) -> dict:
    """recall_at(efs) -> {ef: mean recall on half B}, called once per round.

    Returns the ladder (sorted efs), every evaluated recall, and per level its
    bracket (lo, hi) of adjacent efs, or the reason it has none.
    """
    coarse = sorted({min(max(ef, ef_min), ef_max) for ef in coarse} | {ef_min, ef_max})
    seen = dict(recall_at(coarse))
    pairs, outside = {}, {}
    for level in sorted(set(levels)):
        above = [ef for ef in coarse if seen[ef] >= level]
        if not above:
            outside[level] = "above the largest efSearch"
            continue
        hi = above[0]
        if hi == coarse[0]:
            outside[level] = "below the smallest efSearch"
            continue
        pairs[level] = [coarse[coarse.index(hi) - 1], hi]
    while True:
        mids = {level: (lo + hi) // 2 for level, (lo, hi) in pairs.items() if hi - lo > 1}
        if not mids:
            break
        need = sorted(set(mids.values()) - set(seen))
        if need:
            seen.update(recall_at(need))
        for level, mid in mids.items():
            pairs[level][seen[mid] >= level] = mid
    ladder = set()
    for lo, hi in pairs.values():
        ladder.update(ef for ef in (lo - 1, lo, hi, hi + 1) if ef_min <= ef <= ef_max)
    if pairs:
        low, high = min(pairs), max(pairs)
        below = [ef for ef in coarse if seen[ef] <= low - END_MARGIN]
        beyond = [ef for ef in coarse if seen[ef] >= high + END_MARGIN]
        ladder.add(below[-1] if below else coarse[0])
        ladder.add(beyond[0] if beyond else coarse[-1])
    extra = sorted(set(ladder) - set(seen))
    if extra:
        seen.update(recall_at(extra))
    return {"ladder": sorted(ladder), "recall": dict(sorted(seen.items())),
            "brackets": {level: tuple(pair) for level, pair in pairs.items()},
            "outside": outside}
