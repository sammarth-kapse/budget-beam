"""Exact nearest neighbours by brute force (squared L2)."""
from __future__ import annotations

import numpy as np

_BLOCK_BYTES = 256 * 2**20  # memory budget for one block of the distance matrix


def exact_topk(base: np.ndarray, queries: np.ndarray, k: int):
    """Returns (ids (n, k) int32, kth_dist (n,) float32) for each query.

    Uses |q - x|^2 = |q|^2 + |x|^2 - 2 q.x, one block of queries at a time,
    then recomputes the k winning distances directly to avoid cancellation error.
    """
    base = np.ascontiguousarray(base, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    base_sq = np.einsum("ij,ij->i", base, base)
    block = max(1, _BLOCK_BYTES // (4 * len(base)))
    ids = np.empty((len(queries), k), np.int32)
    kth = np.empty(len(queries), np.float32)
    for start in range(0, len(queries), block):
        q = queries[start:start + block]
        approx = base_sq[None, :] - 2.0 * (q @ base.T)  # |q|^2 is constant per row
        top = np.argpartition(approx, k - 1, axis=1)[:, :k]
        exact = ((base[top] - q[:, None, :]) ** 2).sum(-1)
        order = np.argsort(exact, axis=1)
        ids[start:start + block] = np.take_along_axis(top, order, 1)
        kth[start:start + block] = np.take_along_axis(exact, order, 1)[:, k - 1]
    return ids, kth
