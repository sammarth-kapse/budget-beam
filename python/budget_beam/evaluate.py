"""Offline scoring of a policy's stop decisions against traces."""
from __future__ import annotations

import numpy as np

from .policies import Outcome


def summarize(outcome: Outcome) -> dict:
    """Recall and counted work of one policy over a set of queries."""
    return {
        "recall_mean": float(outcome.recall.mean()),
        "recall_p5": float(np.percentile(outcome.recall, 5)),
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
