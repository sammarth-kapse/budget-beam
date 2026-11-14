"""Vamana graphs (DiskANN's in-memory index), built by our C++ port of the
authors' library builder, because diskannpy ships no macOS wheels.

There is no library search to use as a reference row on this machine.
"""
from __future__ import annotations

import time

import numpy as np

from .. import _core
from .graph import GraphIndex, unreachable_count


def build_vamana(vectors: np.ndarray, r: int = 64, build_l: int = 100, alpha: float = 1.2,
                 build_c: int = 750, seed: int = 100, threads: int = 0,
                 return_reference: bool = False):
    """Builds a Vamana graph and exports it as a single-layer GraphIndex.

    Defaults are the DiskANN library's (apps/build_memory_index.cpp and
    include/defaults.h on cpp_main): R = 64, L = 100, alpha = 1.2 on squared
    L2, at most 750 pruning candidates. With return_reference=True returns
    (graph, None): there is no reference search for this kind.
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    started = time.time()
    g = _core.build_vamana(vectors, r=r, build_l=build_l, build_c=build_c, alpha=alpha,
                           seed=seed, threads=threads)
    adj, entry = g["adj"], int(g["entry"])
    meta = {"r": r, "build_l": build_l, "alpha": alpha, "build_c": build_c, "seed": seed,
            "build_seconds": round(time.time() - started, 1),
            "mean_degree": round(float((adj >= 0).sum(1).mean()), 2),
            "unreachable": unreachable_count(adj, entry)}
    graph = GraphIndex("vamana", vectors, adj, entry, meta=meta)
    return (graph, None) if return_reference else graph
