"""Scoring and the statistics every table uses.

Counted work (distances, expansions, reads) does not change from pass to
pass, so its intervals resample queries. Time does, so time intervals
resample passes and queries together: each draw picks passes with
replacement and queries with replacement, a query's time is its fastest
pass among the drawn ones (the reported statistic), and the same draw is used
for every run, which keeps the comparison paired.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .policies import Outcome

BRACKET_MAX = 0.003  # a curve point within 0.3 recall points on each side of a target
RECALL_PERCENTILES = (1, 5, 10)
LATENCY_PERCENTILES = {"p50": 50, "p95": 95, "p99": 99, "p999": 99.9}


def recall_shares(recall: np.ndarray, target: float | None = None) -> dict:
    """Share of queries left with poor recall.

    Mean recall hides queries that fail badly; methods that promise a recall
    per query (DARTH) are judged on these shares, so we report them too.
    """
    shares = {"below_80": float((recall < 0.8 - 1e-6).mean())}
    if target is not None:
        shares["below_target"] = float((recall < target - 1e-6).mean())
    return shares


def recall_percentiles(recall: np.ndarray) -> dict:
    """Low percentiles of per-query recall (NumPy's linear interpolation)."""
    return {f"recall_p{q}": float(np.percentile(recall, q)) for q in RECALL_PERCENTILES}


def latency_percentiles(seconds: np.ndarray, prefix: str = "svc_ms") -> dict:
    """p50, p95, p99 and p99.9 in milliseconds. With 2,500 queries p99.9 is the
    third-slowest query, so it is a noisy number."""
    ms = np.asarray(seconds, np.float64) * 1e3
    return {f"{prefix}_{name}": float(np.percentile(ms, q))
            for name, q in LATENCY_PERCENTILES.items()}


def verdict(ratio: tuple | None) -> str | None:
    """'win' or 'loss' for a cost ratio (theirs / ours) whose 95% interval
    excludes 1, 'tie' when it includes 1, 'unknown' when it is unbounded."""
    if ratio is None:
        return None
    _, lo, hi = ratio
    if lo is None:
        return "unknown"
    return "tie" if lo <= 1.0 <= hi else ("win" if lo > 1.0 else "loss")


def value_at(recall_means: np.ndarray, values: np.ndarray, target: float) -> float | None:
    """A per-point statistic at exactly `target` mean recall, linear between
    the neighbouring points; None when the curve does not span the target."""
    recall_means, values = np.asarray(recall_means, np.float64), np.asarray(values, np.float64)
    if not len(recall_means) or not recall_means.min() <= target <= recall_means.max():
        return None
    order = np.argsort(recall_means, kind="stable")
    return float(np.interp(target, recall_means[order], values[order]))


def summarize(outcome: Outcome, target: float | None = None) -> dict:
    """Recall and counted work of one policy over a set of queries."""
    return {
        "recall_mean": float(outcome.recall.mean()),
        **recall_percentiles(outcome.recall),
        **recall_shares(outcome.recall, target),
        "dist_mean": float(outcome.ndist.mean()),
        "dist_p99": float(np.percentile(outcome.ndist, 99)),
        "expansions_mean": float(outcome.nexp.mean()),
    }


def paired_ratio_ci(baseline: np.ndarray, ours: np.ndarray, n_boot: int = 2000,
                    seed: int = 0) -> tuple[float, float, float]:
    """mean(baseline) / mean(ours) of counted work, with a 95% bootstrap interval.

    Both arrays hold per-query costs for the same queries, so each resample
    draws whole queries and keeps the pairing.
    """
    rng = np.random.default_rng(seed)
    n = len(baseline)
    idx = rng.integers(0, n, (n_boot, n))
    ratios = baseline[idx].mean(1) / ours[idx].mean(1)
    return interval(float(baseline.mean() / ours.mean()), ratios)


class Resamples:
    """Bootstrap draws over passes and queries, shared by every run of a step."""

    def __init__(self, n_queries: int, n_passes: int, n_boot: int = 1000, seed: int = 0):
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_queries, (n_boot, n_queries))
        # A query's weight in a draw is how often it was drawn, so a mean over
        # the drawn queries is one matrix product for every draw at once.
        flat = (np.arange(n_boot)[:, None] * n_queries + draws).ravel()
        self.weights = np.bincount(flat, minlength=n_boot * n_queries).reshape(
            n_boot, n_queries) / n_queries
        picks = rng.integers(0, n_passes, (n_boot, n_passes))
        self.masks = np.bitwise_or.reduce(1 << picks, axis=1)  # which passes were drawn
        self.n_passes, self.n_boot = n_passes, n_boot

    def means(self, values: np.ndarray) -> np.ndarray:
        """(points, queries) -> (draws, points) means over the drawn queries."""
        return self.weights @ np.asarray(values, np.float64).T

    def _groups(self):
        for mask in np.unique(self.masks):
            yield self.masks == mask, [r for r in range(self.n_passes) if mask >> r & 1]

    def time_means(self, pass_seconds: np.ndarray) -> np.ndarray:
        """(points, passes, queries) -> (draws, points): mean over drawn queries of
        each query's fastest drawn pass."""
        out = np.empty((self.n_boot, pass_seconds.shape[0]))
        for rows, passes in self._groups():
            out[rows] = self.weights[rows] @ pass_seconds[:, passes].min(1).T
        return out

    def time_percentiles(self, per_query, q: float) -> np.ndarray:
        """-> (draws, points): NumPy's linear q-th percentile, over the drawn
        queries, of `per_query(passes)` ((points, queries) values computed from
        the drawn passes, e.g. each query's fastest of them).

        A query drawn c times counts c times. Each draw's order statistics come
        from the cumulative counts of the queries sorted by value."""
        n = self.weights.shape[1]
        counts = np.rint(self.weights * n).astype(np.int64)
        h = (n - 1) * q / 100.0
        i0 = int(np.floor(h))
        i1, frac = min(i0 + 1, n - 1), h - i0
        out = None
        for rows, passes in self._groups():
            values = np.asarray(per_query(passes), np.float64)
            if out is None:
                out = np.empty((self.n_boot, values.shape[0]))
            for p, v in enumerate(values):
                order = np.argsort(v, kind="stable")
                cum = np.cumsum(counts[rows][:, order], axis=1)
                lo, hi = v[order][(cum <= i0).sum(1)], v[order][(cum <= i1).sum(1)]
                out[rows, p] = lo + frac * (hi - lo)
        return out

    def pass_minima(self, pass_means: np.ndarray) -> np.ndarray:
        """(points, passes) -> (draws, points): fastest drawn pass (whole-pass timing)."""
        out = np.empty((self.n_boot, pass_means.shape[0]))
        for rows, passes in self._groups():
            out[rows] = pass_means[:, passes].min(1)[None, :]
        return out


@dataclass
class Curve:
    """Per-query measurements at every point of one ladder, over the same queries.

    Costs are counted (`counts`, e.g. ndist, nexp, reads), "seconds" (timed),
    or a name in `extra`: seconds plus a per-query term (the disk model).
    """
    recall: np.ndarray                         # (points, queries)
    counts: dict = field(default_factory=dict)  # name -> (points, queries)
    pass_seconds: np.ndarray | None = None     # (points, passes, queries)
    pass_means: np.ndarray | None = None       # (points, passes), whole-pass timing
    extra: dict = field(default_factory=dict)  # name -> (points, queries) seconds
    _memo: dict = field(default_factory=dict, repr=False)

    @property
    def timed(self) -> bool:
        return self.pass_seconds is not None or self.pass_means is not None

    @property
    def n_passes(self) -> int:
        source = self.pass_seconds if self.pass_seconds is not None else self.pass_means
        return source.shape[1]

    def has(self, cost: str) -> bool:
        if cost in self.counts:
            return True
        return self.timed and (cost == "seconds" or
                               (cost in self.extra and self.pass_seconds is not None))

    def point(self, cost: str, passes=None) -> np.ndarray:
        """Each point's cost over all queries (all passes, or only `passes`)."""
        if cost in self.counts:
            return self.counts[cost].mean(1)
        if self.pass_seconds is not None:
            seconds = self.pass_seconds if passes is None else self.pass_seconds[:, passes]
            time = seconds.min(1).mean(1)
        else:
            time = (self.pass_means if passes is None else self.pass_means[:, passes]).min(1)
        return time if cost == "seconds" else time + self.extra[cost].mean(1)

    def draws(self, rs: Resamples, cost: str) -> np.ndarray:
        """(draws, points) cost of every point in every bootstrap draw."""
        key = (rs, cost)
        if key not in self._memo:
            if cost == "recall":
                out = rs.means(self.recall)
            elif cost in self.counts:
                out = rs.means(self.counts[cost])
            elif self.pass_seconds is not None:
                out = rs.time_means(self.pass_seconds)
                if cost != "seconds":
                    out = out + rs.means(self.extra[cost])
            else:
                out = rs.pass_minima(self.pass_means)
            self._memo[key] = out
        return self._memo[key]


def frontier(recall: np.ndarray, cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Curve points ordered by recall, each priced at the cheapest point that
    reaches at least its recall (a dominated point never sets the price)."""
    order = np.argsort(recall, kind="stable")
    recall = recall[order]
    cost = np.minimum.accumulate(cost[order][::-1])[::-1]
    keep = np.r_[True, np.diff(recall) > 0]
    return recall[keep], cost[keep]


def cost_at(recall: np.ndarray, cost: np.ndarray, target: float) -> float:
    """Cost of exactly `target` mean recall, read off the curve.

    Interpolates log cost between the two neighbouring points; NaN when the
    curve does not span the target.
    """
    r, c = frontier(np.asarray(recall, np.float64), np.asarray(cost, np.float64))
    if len(r) < 2 or not r[0] <= target <= r[-1]:
        return float("nan")
    return float(np.exp(np.interp(target, r, np.log(c))))


def bracket(recall: np.ndarray, target: float) -> dict | None:
    """Distance in recall from `target` to the nearest curve point on each side."""
    recall = np.asarray(recall, np.float64)
    below, above = recall[recall <= target], recall[recall >= target]
    if not len(below) or not len(above):
        return None
    return {"below": float(target - below.max()), "above": float(above.min() - target)}


def bracket_ok(b: dict | None, limit: float = BRACKET_MAX) -> bool:
    return b is not None and max(b["below"], b["above"]) <= limit + 1e-12


def in_range(span, target: float) -> bool:
    """Whether a policy's knob range reaches `target` at all: `span` is the
    (lowest, highest) mean recall over every candidate knob, on half B."""
    return span is not None and span[0] - 1e-12 <= target <= span[1] + 1e-12


def at_target(curve: Curve, target: float, cost: str, rs: Resamples | None = None):
    """Cost at exactly `target`: a float, or (draws,) over the bootstrap draws."""
    if rs is None:
        return cost_at(curve.recall.mean(1), curve.point(cost), target)
    key = (rs, cost, target)
    if key not in curve._memo:
        r, c = curve.draws(rs, "recall"), curve.draws(rs, cost)
        curve._memo[key] = np.array([cost_at(r[b], c[b], target) for b in range(rs.n_boot)])
    return curve._memo[key]


def interval(point: float, boots: np.ndarray) -> tuple | None:
    """(point, low, high): the 95% percentile interval of the bootstrap draws.

    A draw where the statistic is undefined (a curve misses the target in that
    resample) is kept as an unknown value: below every other draw for the low
    end, above every other for the high end. Dropping such draws kept only the
    resamples in which the target was easy to reach, which put Budget Beam's
    interval at 0.99 on NSG wholly above its estimate (docs/DECISIONS.md row 45).
    When more than about 2.5% of draws are undefined both ends are unbounded,
    given as None. An interval always holds its estimate: when the draws sit
    to one side of it (a step statistic such as a 5th-percentile tail level at
    its lowest value) the near end is moved out to the estimate.
    """
    boots = np.asarray(boots, np.float64)
    if not np.isfinite(point) or not len(boots):
        return None
    missing = ~np.isfinite(boots)
    with np.errstate(invalid="ignore"):
        lo = np.percentile(np.where(missing, -np.inf, boots), 2.5)
        hi = np.percentile(np.where(missing, np.inf, boots), 97.5)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return float(point), None, None
    return float(point), float(min(lo, point)), float(max(hi, point))


def reach_share(curve: Curve, target: float, rs: Resamples) -> float:
    """Share of bootstrap draws in which `curve` spans `target`, so that its
    cost there is defined; below about 0.975 its intervals are unbounded."""
    cost = "ndist" if "ndist" in curve.counts else "seconds"
    return float(np.isfinite(at_target(curve, target, cost, rs)).mean())


def speedup_at(base: Curve, ours: Curve, target: float, cost: str,
               rs: Resamples) -> tuple[float, float, float] | None:
    """Baseline cost / our cost, both read at exactly `target` mean recall.

    The interval re-reads both curves in every draw of `rs`. None if a curve
    misses the target.
    """
    if not (base.has(cost) and ours.has(cost)):
        return None
    point = at_target(base, target, cost) / at_target(ours, target, cost)
    return interval(point, at_target(base, target, cost, rs) / at_target(ours, target, cost, rs))


def speedup_per_pass(base: Curve, ours: Curve, target: float, cost: str = "seconds"):
    """The time speedup measured from each pass alone (the pass-to-pass spread)."""
    if not (base.has(cost) and ours.has(cost)):
        return None
    out = []
    for r in range(base.n_passes):
        b = cost_at(base.recall.mean(1), base.point(cost, [r]), target)
        o = cost_at(ours.recall.mean(1), ours.point(cost, [r]), target)
        out.append(float(b / o))
    return out


def run_curve(result: dict) -> Curve:
    """A timed run as a one-point curve, for the calibrated (fixed-knob) views."""
    pass_seconds = result.get("pass_seconds")
    return Curve(recall=result["recall"][None, :],
                 pass_seconds=None if pass_seconds is None else pass_seconds[None],
                 pass_means=None if pass_seconds is not None else result["pass_means"][None])


def paired_time_ci(base: dict, ours: dict, rs: Resamples) -> tuple[float, float, float]:
    """Time of `base` / time of `ours` (two timed runs over the same queries and
    passes), with a 95% interval over passes and queries."""
    b, o = run_curve(base), run_curve(ours)
    point = float(b.point("seconds")[0] / o.point("seconds")[0])
    return interval(point, b.draws(rs, "seconds")[:, 0] / o.draws(rs, "seconds")[:, 0])


def time_ratio_per_pass(base: dict, ours: dict) -> list[float]:
    return [float(b / o) for b, o in zip(base["pass_means"], ours["pass_means"])]


def pass_spread(pass_means) -> float:
    """Slowest pass over fastest pass, minus one."""
    pass_means = np.asarray(pass_means, np.float64)
    return float(pass_means.max() / pass_means.min() - 1.0)
