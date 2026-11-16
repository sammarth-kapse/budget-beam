"""An official method against its own plain HNSW at exactly equal recall.

The method is one point (its recall, distances and pass times on half B); the
plain HNSW is a curve over efSearch. The plain cost is read at exactly the
method's mean recall by the pareto step's rule (log cost, linear in recall,
on the frontier), and in every bootstrap draw at the method's recall in that
draw, so the interval moves with both. The authors' searches are timed per
whole pass, so time draws resample passes (`Resamples.pass_minima`) and
distance draws resample queries.
"""
from __future__ import annotations

import numpy as np

from ..evaluate import Curve, Resamples, bracket, cost_at, interval, value_at


def one_point(recall: np.ndarray, ndist: np.ndarray, pass_seconds: np.ndarray) -> Curve:
    n = len(recall)
    return Curve(recall=np.asarray(recall, np.float64)[None, :],
                 counts={"ndist": np.asarray(ndist, np.float64)[None, :]},
                 pass_means=(np.asarray(pass_seconds, np.float64) / n)[None, :])


def ladder_curve(recall: np.ndarray, ndist: np.ndarray, pass_seconds: np.ndarray) -> Curve:
    """recall, ndist: (points, queries); pass_seconds: (points, passes) whole-pass times."""
    n = recall.shape[1]
    return Curve(recall=np.asarray(recall, np.float64),
                 counts={"ndist": np.asarray(ndist, np.float64)},
                 pass_means=np.asarray(pass_seconds, np.float64) / n)


def cost_at_level(curve: Curve, level: float, cost: str, rs: Resamples | None = None):
    """Cost of `curve` at exactly `level` mean recall: a float, or (draws,)."""
    if rs is None:
        return cost_at(curve.recall.mean(1), curve.point(cost), level)
    r, c = curve.draws(rs, "recall"), curve.draws(rs, cost)
    return np.array([cost_at(r[b], c[b], level) for b in range(rs.n_boot)])


def matched_cost(plain: Curve, method: Curve, cost: str, rs: Resamples):
    """Plain cost at the method's own mean recall: (estimate, draws)."""
    level = float(method.recall.mean())
    point = cost_at(plain.recall.mean(1), plain.point(cost), level)
    r_m = method.draws(rs, "recall")[:, 0]
    r_p, c_p = plain.draws(rs, "recall"), plain.draws(rs, cost)
    draws = np.array([cost_at(r_p[b], c_p[b], r_m[b]) for b in range(rs.n_boot)])
    return point, draws


def matched_speedup(plain: Curve, method: Curve, cost: str, rs: Resamples):
    """Plain cost / method cost at the method's recall, with its 95% interval;
    None when the plain curve does not span that recall."""
    point, draws = matched_cost(plain, method, cost, rs)
    if not np.isfinite(point):
        return None
    own = method.point(cost)[0]
    return interval(point / own, draws / method.draws(rs, cost)[:, 0])


def per_pass_speedup(plain: Curve, method: Curve) -> list[float]:
    """The time ratio measured from each pass alone (both timed in the same passes)."""
    level = float(method.recall.mean())
    out = []
    for p in range(method.n_passes):
        base = cost_at(plain.recall.mean(1), plain.point("seconds", [p]), level)
        out.append(float(base / method.point("seconds", [p])[0]))
    return out


def plain_shares_at(plain_recall: np.ndarray, level: float, target: float) -> dict:
    """Plain HNSW's shares below 0.8 and below `target`, read linearly between
    the ladder points around `level` (as pareto's distribution view)."""
    means = plain_recall.mean(1)
    below_80 = (plain_recall < 0.8 - 1e-6).mean(1)
    below_t = (plain_recall < target - 1e-6).mean(1)
    return {"below_80": value_at(means, below_80, level),
            "below_target": value_at(means, below_t, level)}


def plain_bracket(plain_recall: np.ndarray, efs: np.ndarray, level: float) -> dict | None:
    """Recall distance to the nearest ladder points on each side of `level`, and
    whether those points are adjacent integers (no efSearch gets closer)."""
    means = plain_recall.mean(1)
    b = bracket(means, level)
    if b is None:
        return None
    lo = efs[np.flatnonzero(np.isclose(means, level - b["below"], rtol=0, atol=1e-15))].max()
    hi = efs[np.flatnonzero(np.isclose(means, level + b["above"], rtol=0, atol=1e-15))].min()
    return {**b, "efs": [int(lo), int(hi)], "adjacent": bool(abs(int(hi) - int(lo)) <= 1)}
