"""NSG graphs built by Faiss and exported for our kernel, plus Faiss's own NSG
search as the reference fixed-list baseline."""
from __future__ import annotations

import time

import numpy as np

from .faiss_common import FaissReference, faiss_module, omp_threads
from .graph import GraphIndex, unreachable_count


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


class FaissNsgReference(FaissReference):
    """Faiss's NSG search on the graph we export.

    Faiss seeds its list with the entry's neighbours plus random nodes up to
    the list size, while our kernel starts from the entry alone, so recall and
    work at equal list size can differ; the record reports Faiss's recall.
    """
    name = "faiss_nsg_reference"
    file = "faiss_nsg.index"

    def _set_list(self, list_size: int, k: int) -> None:
        self._index.nsg.search_L = max(list_size, k)


def build_nsg(vectors: np.ndarray, r: int = 32, gk: int | None = None,
              build_l: int | None = None, build_c: int | None = None,
              threads: int = 0, return_reference: bool = False):
    """Builds an NSG graph with Faiss (squared L2, like our kernel) and exports it.

    r is the out-degree bound. gk (kNN-graph degree, 64), build_l (r + 32)
    and build_c (r + 100) default to Faiss's values; the meta records what
    was used. With return_reference=True also returns Faiss's index.
    """
    faiss = faiss_module()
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
    with omp_threads(faiss, threads):
        index.add(vectors)
    adj = compact_rows(get_NSG_neighbors(index.nsg))
    entry = int(index.nsg.enterpoint)
    meta = {"r": r, "gk": int(index.GK), "build_l": int(index.nsg.L),
            "build_c": int(index.nsg.C), "build_seconds": round(time.time() - started, 1),
            "mean_degree": round(float((adj >= 0).sum(1).mean()), 2),
            "unreachable": unreachable_count(adj, entry), "faiss": faiss.__version__}
    graph = GraphIndex("nsg", vectors, adj, entry, meta=meta)
    return (graph, FaissNsgReference(index)) if return_reference else graph
