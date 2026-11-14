"""Per-stage traces: what every query looks like at every checkpoint.

A trace is one long search per query, paused at each list size in the grid.
It is the training data for the models and lets any stopping policy be
evaluated offline without running the search again.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from . import _core
from .config import SearchConfig
from .index import GraphIndex
from .metrics import tie_aware_recall


@dataclass
class Traces:
    feats: np.ndarray    # (n, S, F) float32 checkpoint features
    ids: np.ndarray      # (n, S, k) int32 top-k at each stage
    dists: np.ndarray    # (n, S, k) float32
    work: np.ndarray     # (n, S, 2) uint32: distance computations, expansions
    recall: np.ndarray   # (n, S) float32 tie-aware recall at each stage
    secs: np.ndarray | None = None   # (n, S) float32 seconds since the query started
    # Fresh single-stage searches at each of config.fixed_efs (baseline only).
    fixed_recall: np.ndarray | None = None   # (n, E) float32
    fixed_work: np.ndarray | None = None     # (n, E, 2) uint32

    def __len__(self) -> int:
        return len(self.feats)

    @property
    def ndist(self) -> np.ndarray:
        return self.work[:, :, 0].astype(np.float64)

    @property
    def nexp(self) -> np.ndarray:
        return self.work[:, :, 1].astype(np.float64)

    def _arrays(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)
                if getattr(self, f.name) is not None}

    def subset(self, index: np.ndarray) -> "Traces":
        return Traces(**{name: a[index] for name, a in self._arrays().items()})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self._arrays())

    @classmethod
    def load(cls, path: Path) -> "Traces":
        with np.load(path) as z:
            return cls(**{name: z[name] for name in z.files})


def collect(graph: GraphIndex, queries: np.ndarray, kth_true: np.ndarray,
            config: SearchConfig, threads: int = 0, fixed_curves: bool = False) -> Traces:
    """Runs every query through the whole grid and scores each stage.

    fixed_curves=True also runs a plain search at every size in
    config.fixed_efs, so the fixed-ef baseline can be tuned on a fine grid.
    """
    queries = np.ascontiguousarray(queries, np.float32)
    out = _core.trace(graph.core, queries, list(config.grid), config.k, threads)
    recall = tie_aware_recall(out["dists"], kth_true).astype(np.float32)
    traces = Traces(out["feats"], out["ids"], out["dists"], out["work"], recall,
                    out["secs"])
    if fixed_curves:
        runs = [_core.search(graph.core, queries, [ef], None, config.k, threads)
                for ef in config.fixed_efs]
        traces.fixed_recall = np.stack(
            [tie_aware_recall(r["dists"], kth_true) for r in runs], 1).astype(np.float32)
        traces.fixed_work = np.stack([r["work"] for r in runs], 1)
    return traces
