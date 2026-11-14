"""Offline scoring of a policy's stop decisions against traces."""
from __future__ import annotations

import numpy as np

from .policies import Outcome


def recall_shares(recall: np.ndarray, target: float | None = None) -> dict:
    """Share of queries left with poor recall.

    Mean recall hides queries that fail badly; methods that promise a recall
    per query (DARTH) are judged on these shares, so we report them too.
    """
    shares = {"below_80": float((recall < 0.8 - 1e-6).mean())}
    if target is not None:
        shares["below_target"] = float((recall < target - 1e-6).mean())
    return shares


def summarize(outcome: Outcome, target: float | None = None) -> dict:
    """Recall and counted work of one policy over a set of queries."""
    return {
        "recall_mean": float(outcome.recall.mean()),
        "recall_p5": float(np.percentile(outcome.recall, 5)),
        **recall_shares(outcome.recall, target),
        "dist_mean": float(outcome.ndist.mean()),
        "dist_p99": float(np.percentile(outcome.ndist, 99)),
        "expansions_mean": float(outcome.nexp.mean()),
    }


def paired_ratio_ci(baseline: np.ndarray, ours: np.ndarray, n_boot: int = 2000,
                    seed: int = 0) -> tuple[float, float, float]:
    """mean(baseline) / mean(ours) with a 95% bootstrap interval.

    Both arrays hold per-query costs for the same queries, so each resample
    draws whole queries and keeps the pairing.
    """
    rng = np.random.default_rng(seed)
    n = len(baseline)
    idx = rng.integers(0, n, (n_boot, n))
    ratios = baseline[idx].mean(1) / ours[idx].mean(1)
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return float(baseline.mean() / ours.mean()), float(lo), float(hi)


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


def speedup_at(base: dict, ours: dict, target: float, cost: str, n_boot: int = 1000,
               seed: int = 0) -> tuple[float, float, float] | None:
    """Baseline cost / our cost, both read at exactly `target` mean recall.

    `base` and `ours` are curves: arrays of shape (points, queries) under
    "recall" and under `cost`, over the same queries. The interval resamples
    whole queries and re-reads both curves. None if a curve misses the target.
    """
    def ratio(idx) -> float:
        costs = [cost_at(c["recall"][:, idx].mean(1), c[cost][:, idx].mean(1), target)
                 for c in (base, ours)]
        return costs[0] / costs[1]

    n = base["recall"].shape[1]
    point = ratio(np.arange(n))
    if not np.isfinite(point):
        return None
    rng = np.random.default_rng(seed)
    boots = np.array([ratio(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots[np.isfinite(boots)], [2.5, 97.5])
    return point, float(lo), float(hi)
