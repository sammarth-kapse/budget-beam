"""Per-stage traces: what every query looks like at every checkpoint.

A trace is one long search per query, paused at each list size in the grid.
It is the training data for the models and lets any stopping policy be
evaluated offline without running the search again.

Test traces also carry list curves: the outcome of a plain search at every
list size, read off one search per query (`cpp/include/bb/list_curves.h`).
Fixed ef at any integer ef and the one-shot rule at any list size are scored
from them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from . import _core
from .config import SearchConfig
from .index import GraphIndex
from .metrics import recall_limit, tie_aware_recall


@dataclass
class Traces:
    feats: np.ndarray    # (n, S, F) float32 checkpoint features
    ids: np.ndarray      # (n, S, k) int32 top-k at each stage
    dists: np.ndarray    # (n, S, k) float32
    work: np.ndarray     # (n, S, 2) uint32: distance computations, expansions
    recall: np.ndarray   # (n, S) float32 tie-aware recall at each stage
    secs: np.ndarray | None = None   # (n, S) float32 seconds since the query started
    # A plain search at every list size L (column L; NaN recall below k).
    list_recall: np.ndarray | None = None   # (n, max_list + 1) float32
    list_work: np.ndarray | None = None     # (n, max_list + 1, 2) uint32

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

    def at_lists(self, lists: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Recall, distances and expansions of a plain search at each query's list size."""
        if self.list_recall is None:
            raise ValueError("these traces have no list curves (test traces only)")
        rows, lists = np.arange(len(self)), np.asarray(lists, np.int64)
        work = self.list_work[rows, lists].astype(np.float64)
        return self.list_recall[rows, lists], work[:, 0], work[:, 1]

    def save(self, path: Path) -> None:
        """Writes to a temporary file first, so an interrupted save keeps the old cache."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **self._arrays())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "Traces":
        """Fields this version does not know (fixed_* of older caches) are skipped."""
        known = {f.name for f in fields(cls)}
        with np.load(path) as z:
            return cls(**{name: z[name] for name in z.files if name in known})


def list_curves(graph: GraphIndex, queries: np.ndarray, kth_true: np.ndarray, k: int,
                max_list: int, threads: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(recall, work) of a plain search at every list size 0..max_list, per query."""
    queries = np.ascontiguousarray(queries, np.float32)
    out = _core.list_curves(graph.core, queries, recall_limit(kth_true), k, max_list, threads)
    recall = (out["hits"] / k).astype(np.float32)
    recall[:, :k] = np.nan  # a plain search below k is not defined here
    return recall, np.stack([out["ndist"], out["nexp"]], -1)


def collect(graph: GraphIndex, queries: np.ndarray, kth_true: np.ndarray,
            config: SearchConfig, threads: int = 0, with_lists: bool = False) -> Traces:
    """Runs every query through the whole grid and scores each stage.

    with_lists=True also adds list curves (fixed ef at every list size, and
    any list size a one-shot prediction picks).
    """
    queries = np.ascontiguousarray(queries, np.float32)
    out = _core.trace(graph.core, queries, list(config.grid), config.k, threads)
    recall = tie_aware_recall(out["dists"], kth_true).astype(np.float32)
    traces = Traces(out["feats"], out["ids"], out["dists"], out["work"], recall,
                    out["secs"])
    if with_lists:
        traces.list_recall, traces.list_work = list_curves(
            graph, queries, kth_true, config.k, config.grid[-1], threads)
    return traces
