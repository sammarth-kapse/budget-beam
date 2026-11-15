"""Recall metrics."""
from __future__ import annotations

import numpy as np


def recall_limit(kth_true: np.ndarray) -> np.ndarray:
    """Largest distance a returned item may have and still count, per query.

    A tiny tolerance over the exact k-th nearest distance, so ties are not
    punished (the ann-benchmarks convention). Float32, so the C++ list curves
    compare against exactly the same numbers.
    """
    kth_true = np.asarray(kth_true, np.float32)
    return kth_true * np.float32(1 + 1e-5) + np.float32(1e-6)


def tie_aware_recall(dists: np.ndarray, kth_true: np.ndarray) -> np.ndarray:
    """Fraction of returned items that are as close as the true k-th neighbour.

    dists:    (n, ..., k) distances of the returned items, inf where missing.
    kth_true: (n,) exact distance to each query's k-th nearest neighbour.
    """
    k = dists.shape[-1]
    limit = recall_limit(kth_true).reshape((-1,) + (1,) * (dists.ndim - 1))
    return (dists <= limit).sum(axis=-1) / k
