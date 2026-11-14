"""NSG graphs built by Faiss and exported for our kernel, plus Faiss's own NSG
search as the reference fixed-list baseline.

Faiss is imported lazily so HNSW experiments do not need it installed.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .graph import GraphIndex, unreachable_count


def _faiss():
    try:
        import faiss
    except ImportError as err:
        raise ImportError("NSG graphs need Faiss: pip install faiss-cpu") from err
    return faiss


@contextmanager
def _omp_threads(faiss, threads: int):
    """Faiss's OpenMP thread count for one block; 0 keeps Faiss's default."""
    before = faiss.omp_get_max_threads()
    if threads > 0:
        faiss.omp_set_num_threads(threads)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(before)


def compact_rows(adj: np.ndarray) -> np.ndarray:
    """Valid ids first in each row, padding as -1 after them.

    Faiss marks empty slots with negative ids; our kernel stops reading a row at
    the first negative slot, so a hole mid-row would hide real edges.
    """
    adj = np.where(adj < 0, -1, adj).astype(np.int32)
    if not np.any((adj[:, :-1] < 0) & (adj[:, 1:] >= 0)):
        return adj
    order = np.argsort(adj < 0, axis=1, kind="stable")
    return np.take_along_axis(adj, order, axis=1)


class FaissNsgReference:
    """Faiss's NSG search on the graph we export.

    Faiss seeds its list with the entry's neighbours plus random nodes up to
    the list size, while our kernel starts from the entry alone, so recall and
    work at equal list size can differ; the record reports Faiss's recall.
    """
    name = "faiss_nsg_reference"
    file = "faiss_nsg.index"

    def __init__(self, index) -> None:
        self._index = index

    @classmethod
    def load(cls, folder: Path, dim: int) -> "FaissNsgReference":
        return cls(_faiss().read_index(str(folder / cls.file)))

    def save(self, folder: Path) -> None:
        _faiss().write_index(self._index, str(folder / self.file))

    def search(self, queries: np.ndarray, k: int, list_size: int, reps: int,
               warmup: int = 50) -> dict:
        """Single-threaded whole passes; the fastest pass gives the mean.

        Faiss is timed per pass, not per query, because a Python call per
        query would add more overhead than a fast search takes. So there is
        no p99 for this row.
        """
        faiss = _faiss()
        queries = np.ascontiguousarray(queries, np.float32)
        self._index.nsg.search_L = max(list_size, k)
        best = float("inf")
        with _omp_threads(faiss, 1):
            self._index.search(queries[:warmup], k)
            for _ in range(reps):
                started = time.perf_counter()
                dists, ids = self._index.search(queries, k)
                best = min(best, time.perf_counter() - started)
        return {"ids": ids.astype(np.int32), "dists": dists,
                "svc_ms_mean": best / len(queries) * 1e3, "svc_ms_p99": None,
                "timing": "whole pass, fastest of reps passes, divided by queries"}


def build_nsg(vectors: np.ndarray, r: int = 32, gk: int | None = None,
              build_l: int | None = None, build_c: int | None = None,
              threads: int = 0, return_reference: bool = False):
    """Builds an NSG graph with Faiss (squared L2, like our kernel) and exports it.

    r is the out-degree bound. gk (kNN-graph degree, 64), build_l (r + 32)
    and build_c (r + 100) default to Faiss's values; the meta records what
    was used. With return_reference=True also returns Faiss's index.
    """
    faiss = _faiss()
    from faiss.contrib.inspect_tools import get_NSG_neighbors

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    started = time.time()
    index = faiss.IndexNSGFlat(vectors.shape[1], r)
    if gk is not None:
        index.GK = gk
    if build_l is not None:
        index.nsg.L = build_l
    if build_c is not None:
        index.nsg.C = build_c
    with _omp_threads(faiss, threads):
        index.add(vectors)
    adj = compact_rows(get_NSG_neighbors(index.nsg))
    entry = int(index.nsg.enterpoint)
    meta = {"r": r, "gk": int(index.GK), "build_l": int(index.nsg.L),
            "build_c": int(index.nsg.C), "build_seconds": round(time.time() - started, 1),
            "mean_degree": round(float((adj >= 0).sum(1).mean()), 2),
            "unreachable": unreachable_count(adj, entry), "faiss": faiss.__version__}
    graph = GraphIndex("nsg", vectors, adj, entry, meta=meta)
    return (graph, FaissNsgReference(index)) if return_reference else graph
