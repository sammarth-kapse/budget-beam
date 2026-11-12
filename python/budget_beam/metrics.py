"""Recall metrics."""
from __future__ import annotations

import numpy as np


def tie_aware_recall(dists: np.ndarray, kth_true: np.ndarray) -> np.ndarray:
    """Fraction of returned items that are as close as the true k-th neighbour.

    A returned item counts if its distance is within a tiny tolerance of the
    exact k-th nearest distance, so ties are not punished (the ann-benchmarks
    convention).

    dists:    (n, ..., k) distances of the returned items, inf where missing.
    kth_true: (n,) exact distance to each query's k-th nearest neighbour.
    """
    k = dists.shape[-1]
    limit = kth_true * (1 + 1e-5) + 1e-6
    limit = limit.reshape((-1,) + (1,) * (dists.ndim - 1))
    return (dists <= limit).sum(axis=-1) / k
