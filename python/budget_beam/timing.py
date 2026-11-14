"""Wall-clock measurement of calibrated policies on the live search loop."""
from __future__ import annotations

import numpy as np

from . import _core
from .index import GraphIndex
from .metrics import tie_aware_recall


def time_policies(graph: GraphIndex, queries: np.ndarray, kth_true: np.ndarray,
                  runs: dict[str, tuple[list[int], object]], k: int,
                  reps: int = 3, warmup: int = 50) -> dict[str, dict]:
    """Times each (schedule, policy) on every query, single-threaded.

    Each pass runs one policy over all queries (cold cache per query); the
    fastest of `reps` passes is kept per query. Model calls and feature
    extraction happen inside the timed loop.
    """
    queries = np.ascontiguousarray(queries, np.float32)
    specs = list(runs.values())
    _core.time_runs(graph.core, queries[:warmup], specs, k, 1)  # warm caches
    out = _core.time_runs(graph.core, queries, specs, k, reps)
    results = {}
    for i, name in enumerate(runs):
        results[name] = {
            "seconds": out["seconds"][i],
            "recall": tie_aware_recall(out["dists"][i], kth_true),
            "stop_stage": out["stop_stage"][i],
            "ndist": out["work"][i, :, 0],
            "nexp": out["work"][i, :, 1],
            "n_checks": out["n_checks"][i],
        }
    return results
