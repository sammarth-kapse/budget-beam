"""Group means at exactly the target mean recall, read from the quiet-run timings.

A pareto record reads each curve at exactly the target mean recall over all test queries
(`evaluate.at_target`): the ladder's frontier (each point priced at the cheapest point
reaching at least its recall), log cost interpolated between the two frontier points
around the target. Here that operating point is kept as the record found it on all
queries (the same two ladder points, the same weight) and a group's mean cost is read
there: exp((1 - w) log g_a + w log g_b), g = the group's mean cost at ladder points a, b
(time: each query's fastest of the record's passes, as the records). Ratios are over the
record's own plain-search denominator, fixed ef in the same timed passes.

Intervals use the record's own bootstrap draws (`Resamples(n, passes, 1000)`, seed 0,
over all test queries, passes drawn too): in each draw the operating point is placed on
all queries as the record places it, and the group's mean is taken over the drawn
copies of its members. For the group of all queries this is the record's procedure, so
its estimates and intervals must equal the committed record's (checked; else no file).
"""
from __future__ import annotations

import numpy as np

from budget_beam.evaluate import Curve, Resamples, interval, verdict

ALL = slice(None)
INTERVAL_MIN_N = 20
TOL = 1e-9


def placement(recall, cost, target: float) -> tuple[int, int, float] | None:
    """(a, b, w): the ladder points whose costs `evaluate.cost_at` interpolates at
    `target`, and the weight of b; None where the curve does not span the target.
    A frontier point's source is the cheapest point at or above its recall (the first
    such point in recall order on a tie)."""
    recall, cost = np.asarray(recall, np.float64), np.asarray(cost, np.float64)
    order = np.argsort(recall, kind="stable")
    r, c = recall[order], cost[order]
    keep = np.flatnonzero(np.r_[True, np.diff(r) > 0])
    rk = r[keep]
    if len(rk) < 2 or not rk[0] <= target <= rk[-1]:
        return None
    i = min(int(np.searchsorted(rk, target, side="right")) - 1, len(rk) - 2)
    w = float((target - rk[i]) / (rk[i + 1] - rk[i]))

    def source(p: int) -> int:
        return int(order[p + int(np.argmin(c[p:]))])
    return source(int(keep[i])), source(int(keep[i + 1])), w


def interpolate(values, a, b, w):
    """exp((1 - w) log v_a + w log v_b): the record's log-linear read at the target."""
    return np.exp((1 - w) * np.log(values[a]) + w * np.log(values[b]))


def point_means(curve: Curve, cost: str, members=ALL) -> np.ndarray:
    """(points,) mean cost of `members` (positions in the curve's query order)."""
    if cost == "recall":
        return np.asarray(curve.recall[:, members], np.float64).mean(1)
    if cost in curve.counts:
        return curve.counts[cost][:, members].mean(1)
    if curve.pass_seconds is None:
        raise ValueError("no per-query timings (timed per whole pass)")
    return curve.pass_seconds[:, :, members].min(1).mean(1)


def group_weights(rs: Resamples, members=ALL) -> np.ndarray:
    """(draws, queries in the group): each draw's weights restricted to the group's
    members and renormalised (NaN rows in a draw that holds none of them)."""
    n = rs.weights.shape[1]
    counts = np.rint(rs.weights * n)[:, members]
    with np.errstate(invalid="ignore", divide="ignore"):
        return counts / counts.sum(1, keepdims=True)


def draw_means(curve: Curve, cost: str, rs: Resamples, members=ALL) -> np.ndarray:
    """(draws, points) group mean cost in every draw, as `Curve.draws` over all queries."""
    w = group_weights(rs, members)
    if cost == "recall":
        return w @ np.asarray(curve.recall, np.float64)[:, members].T
    if cost in curve.counts:
        return w @ np.asarray(curve.counts[cost], np.float64)[:, members].T
    out = np.empty((rs.n_boot, curve.pass_seconds.shape[0]))
    for rows, passes in rs._groups():  # the draws that share a set of drawn passes
        out[rows] = w[rows] @ curve.pass_seconds[:, passes][:, :, members].min(1).T
    return out


def draw_placements(curve: Curve, cost: str, target: float, rs: Resamples):
    """Per draw, the record's operating point on all queries: (a, b, w), -1 / NaN where
    the drawn curve misses the target (an unknown draw, as in the record)."""
    key = ("placements", rs, cost, target)
    if key not in curve._memo:
        r, c = curve.draws(rs, "recall"), curve.draws(rs, cost)
        a = np.full(rs.n_boot, -1)
        b = np.full(rs.n_boot, -1)
        w = np.full(rs.n_boot, np.nan)
        for d in range(rs.n_boot):
            p = placement(r[d], c[d], target)
            if p is not None:
                a[d], b[d], w[d] = p
        curve._memo[key] = (a, b, w)
    return curve._memo[key]


def draw_values(curve: Curve, cost: str, target: float, rs: Resamples, members=ALL):
    """(draws,) the group's mean cost at each draw's operating point (NaN if unknown)."""
    a, b, w = draw_placements(curve, cost, target, rs)
    g = draw_means(curve, cost, rs, members)
    ok = a >= 0
    out = np.full(rs.n_boot, np.nan)
    rows = np.flatnonzero(ok)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[rows] = np.exp((1 - w[rows]) * np.log(g[rows, a[rows]])
                           + w[rows] * np.log(g[rows, b[rows]]))
    return out


def measure(curve: Curve, base: Curve, cost: str, target: float, rs: Resamples | None,
            members=ALL, n: int | None = None) -> dict:
    """One cost of one group at exactly `target` (placed on all queries): the group's
    mean for the method and for the denominator, the ratio (denominator / method, above
    1 = the method costs less) and its interval (groups of >= INTERVAL_MIN_N only)."""
    at = placement(curve.recall.mean(1), curve.point(cost), target)
    if at is None:
        return {"status": "out_of_range",
                "reason": "the curve does not span the target on all test queries"}
    a, b, w = at
    mean = float(interpolate(point_means(curve, cost, members), a, b, w))
    rec = point_means(curve, "recall", members)
    out = {"status": "available", "mean": mean,
           "recall_mean": float((1 - w) * rec[a] + w * rec[b]),
           "points": {"ladder_index": [a, b], "weight": w}}
    den = placement(base.recall.mean(1), base.point(cost), target)
    if den is None:
        return {**out, "denominator_mean": None, "ratio": None, "low": None, "high": None,
                "verdict": None, "ratio_status": "denominator out of range"}
    da, db, dw = den
    den_mean = float(interpolate(point_means(base, cost, members), da, db, dw))
    drec = point_means(base, "recall", members)
    out.update(denominator_mean=den_mean,
               denominator_recall_mean=float((1 - dw) * drec[da] + dw * drec[db]),
               denominator_points={"ladder_index": [da, db], "weight": dw},
               ratio=den_mean / mean, low=None, high=None)
    count = n if n is not None else curve.recall.shape[1]
    if rs is not None and count >= INTERVAL_MIN_N:
        boots = (draw_values(base, cost, target, rs, members)
                 / draw_values(curve, cost, target, rs, members))
        got = interval(out["ratio"], boots)
        if got is not None:
            out["low"], out["high"] = got[1], got[2]
    else:
        out["interval_note"] = f"no interval below {INTERVAL_MIN_N} queries"
    out["verdict"] = verdict((out["ratio"], out["low"], out["high"]))
    return out


def same(a, b) -> bool:
    """Equal to TOL (relative, with a tiny absolute floor); None and NaN are equal."""
    missing = lambda v: v is None or (isinstance(v, float) and not np.isfinite(v))  # noqa
    if missing(a) or missing(b):
        return missing(a) and missing(b)
    return abs(a - b) <= TOL * abs(b) + 1e-15
