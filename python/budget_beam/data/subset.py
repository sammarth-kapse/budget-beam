"""Corpus-size subsets of a bundle (task E3).

The base of a subset is the first N rows of one fixed permutation of the
source's base rows, so with one seed every smaller subset lies inside every
larger one, and the trend over N is not confounded by a different sample at
each size. A prefix of the file is never used: file order can follow the
source's own ordering (crawl, topic), which a size sweep must not inherit.
Train and test queries are the source's, unchanged, so half A and half B are
the same queries at every N; only the exact ground truth is recomputed.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .bundle import Bundle


def subset_rows(n_source: int, n: int, seed: int = 0) -> np.ndarray:
    """Source base rows of the subset, in the order they are stored."""
    if not 0 < n <= n_source:
        raise ValueError(f"a subset needs 0 < N <= {n_source} rows, got {n}")
    return np.random.default_rng(seed).permutation(n_source)[:n]


def rows_digest(rows: np.ndarray) -> str:
    """blake2b of the chosen row ids (int64, in stored order)."""
    return hashlib.blake2b(np.ascontiguousarray(rows, np.int64).tobytes(),
                           digest_size=16).hexdigest()


def subset_bundle(source: Bundle, n: int, name: str, seed: int = 0) -> Bundle:
    """A bundle on N rows of the source's base, with exact ground truth on them."""
    rows = subset_rows(len(source.base), n, seed)
    k = int(source.meta.get("k", source.gt_test.shape[1]))
    meta = {"subset_of": source.name, "subset_seed": seed, "subset_n": int(n),
            "subset_n_source": int(len(source.base)), "subset_rows_digest": rows_digest(rows),
            "subset_rule": "first N of numpy default_rng(seed).permutation(n_source)",
            "source_meta": source.meta}
    return Bundle.from_vectors(name, source.base[rows], source.train, source.test, k, meta)
