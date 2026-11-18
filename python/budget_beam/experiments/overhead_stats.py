"""Paired statistics of the overhead step's arms over one subset of the queries.

Every arm runs in the same rotated passes over the same queries, so one set of
bootstrap draws (`evaluate.Resamples`: passes and queries together, a query's
time its fastest drawn pass) serves every arm, and a difference or ratio of two
arms is paired. A subset's mean is taken over the drawn queries in it.
"""
from __future__ import annotations

import numpy as np

from ..evaluate import Resamples, interval


class Subset:
    """The queries of one subset and their weight in every bootstrap draw."""

    def __init__(self, name: str, mask: np.ndarray, rs: Resamples):
        self.name, self.mask, self.rs = name, np.asarray(mask, bool), rs
        # (draws,): the drawn share of queries that fall in this subset
        self.weight = rs.weights[:, self.mask].sum(1)

    @property
    def n(self) -> int:
        return int(self.mask.sum())

    def time(self, r: dict) -> tuple[float, np.ndarray]:
        """Mean seconds per query: the estimate and (draws,) resampled values."""
        if not self.n:
            return float("nan"), np.full(self.rs.n_boot, np.nan)
        sec = np.where(self.mask[None], r["pass_seconds"], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = self.rs.time_means(sec[None])[:, 0] / self.weight
        return float(r["seconds"][self.mask].mean()), draws

    def count(self, values: np.ndarray) -> tuple[float, np.ndarray]:
        """Mean of a counted per-query value: the estimate and its draws."""
        if not self.n:
            return float("nan"), np.full(self.rs.n_boot, np.nan)
        v = np.where(self.mask, np.asarray(values, np.float64), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws = self.rs.means(v[None])[:, 0] / self.weight
        return float(np.asarray(values, np.float64)[self.mask].mean()), draws

    def pass_means(self, r: dict) -> np.ndarray:
        """(passes,) mean seconds per query of each pass alone."""
        return r["pass_seconds"][:, self.mask].mean(1) if self.n else np.full(
            r["pass_seconds"].shape[0], np.nan)


def us(point: float, draws: np.ndarray) -> tuple | None:
    """Seconds as microseconds, with its 95% interval."""
    return interval(point * 1e6, draws * 1e6)


def arm_stats(sub: Subset, r: dict) -> dict:
    """One arm over one subset: microseconds per query and per distance."""
    t, t_draws = sub.time(r)
    d, d_draws = sub.count(r["ndist"])
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"n_queries": sub.n, "dist_mean": d,
                "us_per_query": us(t, t_draws),
                "us_per_dist": us(t / d, t_draws / d_draws),
                "us_per_query_pass_means": [float(m * 1e6) for m in sub.pass_means(r)]}


def part_stats(sub: Subset, high: dict, low: dict, same_work: bool) -> dict:
    """`high` minus `low` over one subset, paired.

    With the same distances in both arms (`same_work`) the difference per
    distance is the difference per query over the mean distances, and
    `per_dist_ratio` equals `time_ratio`. Otherwise the per-distance numbers
    are each arm's own time over its own distances.
    """
    th, th_d = sub.time(high)
    tl, tl_d = sub.time(low)
    dh, dh_d = sub.count(high["ndist"])
    dl, dl_d = sub.count(low["ndist"])
    with np.errstate(invalid="ignore", divide="ignore"):
        per_dist = (th / dh - tl / dl, th_d / dh_d - tl_d / dl_d)
        ratio = ((th / dh) / (tl / dl), (th_d / dh_d) / (tl_d / dl_d))
        passes = (sub.pass_means(high) - sub.pass_means(low)) * 1e6
    return {"n_queries": sub.n, "same_work": same_work,
            "us_per_query": us(th - tl, th_d - tl_d),
            "us_per_dist": us(*per_dist),
            "per_dist_ratio": interval(*ratio),
            "time_ratio": interval(th / tl, th_d / tl_d),
            "us_per_query_per_pass": [float(p) for p in passes]}
