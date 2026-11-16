"""Comparisons read off the equal-recall curves, besides plain speedups.

- Best other rule (docs/EVAL.md rule 3): Budget Beam against the cheapest other
  stopping rule at each target, for each cost, with a paired interval; a ratio
  whose interval holds 1 is a tie.
- Equal tail: rules that aim at per-query recall (DARTH) can lose on the mean
  and win on the tail. Here every curve is read where it has the same share of
  queries below 0.8 recall, or the same 5th-percentile recall, as fixed ef has
  at a target mean recall.
- Oracle share: the part of the oracle's saving over fixed ef a policy
  captures, with the oracle priced in the unit of the cost, since an oracle
  priced in distances is not the cheapest allocation in expansions or reads.
- Tail latency: a curve's p99 (or p99.9) latency over fixed ef's, both read at
  exactly a target mean recall, with an interval over passes and queries.

All intervals reuse the step's bootstrap draws, so they stay paired.
"""
from __future__ import annotations

import numpy as np

from .evaluate import (Curve, Resamples, at_target, bracket, cost_at, interval, speedup_at,
                       value_at, verdict)

BELOW = 0.8 - 1e-6  # the share-below-0.8 threshold used in every table


def best_rule(curves: dict, rules: list[str], target: float, cost: str, rs: Resamples,
              ours: str = "budget_beam") -> dict:
    """`ours` against each other rule, and against the cheapest of them at `target`.

    The rival is the rule with the lowest cost at the target on the full set of
    queries; the interval resamples queries (and passes, for time) with that
    rival fixed. Every rival's ratio is kept.
    """
    each = {name: speedup_at(curves[name], curves[ours], target, cost, rs)
            for name in rules if name != ours and curves[name].has(cost)}
    costs = {name: at_target(curves[name], target, cost) for name in each}
    finite = {name: c for name, c in costs.items() if np.isfinite(c)}
    rival = min(finite, key=finite.get) if finite else None
    ratio = each.get(rival) if rival is not None else None
    return {"cost": cost, "rival": rival, "ratio": ratio, "verdict": verdict(ratio),
            "vs_each_rule": each}


# ---- Equal tail -------------------------------------------------------------

TAIL_METRICS = ("below_80", "recall_p5")
_SIGN = {"below_80": -1.0, "recall_p5": 1.0}  # so that larger is better on the axis


def tail_values(curve: Curve, metric: str) -> np.ndarray:
    """(points,) the tail metric of every curve point."""
    if metric == "below_80":
        return (curve.recall < BELOW).mean(1)
    if metric == "recall_p5":
        return np.percentile(curve.recall, 5, axis=1)
    raise ValueError(f"unknown tail metric {metric!r}")


def percentile_draws(rs: Resamples, values: np.ndarray, q: float) -> np.ndarray:
    """(points, queries) -> (draws, points): NumPy's linear percentile of each
    point's values over the queries of each bootstrap draw.

    Per-query recall takes few values (hits / k), so the order statistics of a
    draw follow from how many drawn queries lie at or below each value.
    """
    values = np.asarray(values, np.float64)
    n = values.shape[1]
    counts = rs.weights * n  # times each query was drawn
    h = (n - 1) * q / 100.0
    i0 = int(np.floor(h))
    i1, frac = min(i0 + 1, n - 1), h - i0
    x0 = np.full((rs.n_boot, values.shape[0]), np.nan)
    x1 = x0.copy()
    for level in np.unique(values):
        at_or_below = counts @ (values <= level).T.astype(np.float64)
        x0 = np.where(np.isnan(x0) & (at_or_below > i0 + 0.5), level, x0)
        x1 = np.where(np.isnan(x1) & (at_or_below > i1 + 0.5), level, x1)
    return x0 + frac * (x1 - x0)


def tail_draws(curve: Curve, metric: str, rs: Resamples) -> np.ndarray:
    key = (rs, "tail", metric)
    if key not in curve._memo:
        if metric == "below_80":
            curve._memo[key] = rs.means((curve.recall < BELOW).astype(np.float64))
        else:
            curve._memo[key] = percentile_draws(rs, curve.recall, 5)
    return curve._memo[key]


def tail_level(base: Curve, metric: str, target: float, rs: Resamples | None = None):
    """The baseline's tail metric at exactly `target` mean recall (a float), or
    in every bootstrap draw ((draws,), NaN where a draw misses the target)."""
    if rs is None:
        return value_at(base.recall.mean(1), tail_values(base, metric), target)
    recall, tail = base.draws(rs, "recall"), tail_draws(base, metric, rs)
    out = [value_at(recall[b], tail[b], target) for b in range(rs.n_boot)]
    return np.array([np.nan if v is None else v for v in out])


def cost_at_tail(curve: Curve, metric: str, level: float, cost: str) -> float:
    """Least cost at which `curve` reaches the tail `level` (log-linear between points)."""
    sign = _SIGN[metric]
    return cost_at(sign * tail_values(curve, metric), curve.point(cost), sign * level)


def tail_speedup(base: Curve, ours: Curve, metric: str, target: float, cost: str,
                 rs: Resamples):
    """Baseline cost / our cost, both read at the baseline's tail level at
    `target`; the level is re-read in every draw. None if a curve misses it."""
    if not (base.has(cost) and ours.has(cost)):
        return None
    level = tail_level(base, metric, target)
    if level is None:
        return None
    point = cost_at_tail(base, metric, level, cost) / cost_at_tail(ours, metric, level, cost)
    levels, sign = tail_level(base, metric, target, rs), _SIGN[metric]
    bt, bc = tail_draws(base, metric, rs), base.draws(rs, cost)
    ot, oc = tail_draws(ours, metric, rs), ours.draws(rs, cost)
    boots = np.array([
        cost_at(sign * bt[b], bc[b], sign * levels[b]) / cost_at(sign * ot[b], oc[b],
                                                                 sign * levels[b])
        if np.isfinite(levels[b]) else np.nan for b in range(rs.n_boot)])
    return interval(point, boots)


def tail_record(curves: dict, name: str, metric: str, target: float, rs: Resamples,
                base: str = "fixed") -> dict:
    """One curve's costs and speedups at fixed ef's tail level for `target`."""
    curve = curves[name]
    level = tail_level(curves[base], metric, target)
    out = {"matched_on": metric, "level": level, "policy": name, "target": target}
    if level is None:
        return out
    sign = _SIGN[metric]
    b = bracket(sign * tail_values(curve, metric), sign * level)
    out["tail_bracket"] = None if b is None else {k: float(v) for k, v in b.items()}
    for cost, key in (("seconds", "time"), ("ndist", "dist"), ("nexp", "exp")):
        if curve.has(cost):
            value = cost_at_tail(curve, metric, level, cost)
            out[f"{key}_at_level"] = value * 1e3 if cost == "seconds" else value
            out[f"{key}_speedup_vs_{base}"] = tail_speedup(curves[base], curve, metric,
                                                          target, cost, rs)
    return out


# ---- Oracle share -----------------------------------------------------------

def oracle_share(fixed: Curve, curve: Curve, oracle: Curve, target: float, cost: str,
                 rs: Resamples):
    """(fixed - policy) / (fixed - oracle), all in `cost` at exactly `target`.

    1 is the oracle's whole saving, 0 none of it, below 0 costlier than fixed
    ef. None if a curve misses the target or the oracle saves nothing.
    """
    if not all(c.has(cost) for c in (fixed, curve, oracle)):
        return None

    def share(f, c, o):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(f - o > 0, (f - c) / (f - o), np.nan)

    point = float(share(*(at_target(c, target, cost) for c in (fixed, curve, oracle))))
    boots = share(*(at_target(c, target, cost, rs) for c in (fixed, curve, oracle)))
    return interval(point, boots)


# ---- Tail latency -------------------------------------------------------------

def _latency(curve: Curve, cost: str, passes=None) -> np.ndarray:
    """(points, queries) seconds: each query's fastest pass (of `passes`), plus
    the per-query term of `cost` ("disk": modelled reads)."""
    seconds = curve.pass_seconds if passes is None else curve.pass_seconds[:, passes]
    fastest = seconds.min(1)
    return fastest if cost == "seconds" else fastest + curve.extra[cost]


def latency_at(curve: Curve, q: float, target: float, cost: str = "seconds",
               rs: Resamples | None = None):
    """The q-th percentile of per-query latency at exactly `target` mean recall,
    linear between the two curve points around it (as the distribution at the
    target): a float (None off the curve), or (draws,) with NaN where a draw's
    curve misses the target. Needs per-query timing."""
    if curve.pass_seconds is None:
        return None
    if rs is None:
        values = np.percentile(_latency(curve, cost), q, axis=1)
        return value_at(curve.recall.mean(1), values, target)
    key = (rs, "latency", q, cost)
    if key not in curve._memo:
        curve._memo[key] = rs.time_percentiles(lambda passes: _latency(curve, cost, passes), q)
    recall, values = curve.draws(rs, "recall"), curve._memo[key]
    out = [value_at(recall[b], values[b], target) for b in range(rs.n_boot)]
    return np.array([np.nan if v is None else v for v in out])


def latency_ratio(base: Curve, ours: Curve, q: float, target: float, rs: Resamples,
                  cost: str = "seconds"):
    """Our q-th latency percentile over the baseline's, both at exactly `target`
    (above 1: a longer tail than the baseline), with an interval over passes
    and queries. None if a curve misses the target or is not timed per query."""
    b, o = latency_at(base, q, target, cost), latency_at(ours, q, target, cost)
    if b is None or o is None:
        return None
    return interval(o / b, latency_at(ours, q, target, cost, rs) /
                    latency_at(base, q, target, cost, rs))
