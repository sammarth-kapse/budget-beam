"""What the Faiss references share: lazy import, thread control, and timing.

Faiss is imported lazily so experiments that do not use it need not install it.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def faiss_module():
    try:
        import faiss
    except ImportError as err:
        raise ImportError("this needs Faiss: ./.venv/bin/python -m pip install faiss-cpu") from err
    return faiss


@contextmanager
def omp_threads(faiss, threads: int):
    """Faiss's OpenMP thread count for one block; 0 keeps Faiss's default."""
    before = faiss.omp_get_max_threads()
    if threads > 0:
        faiss.omp_set_num_threads(threads)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(before)


class FaissReference:
    """A Faiss index searched as a reference row.

    Timed per whole pass, not per query: a Python call per query would add
    more overhead than a fast search takes. So these rows have pass means but
    no per-query times (no p99, and intervals resample their passes only).
    """
    name = "faiss_reference"
    file = "faiss.index"

    def __init__(self, index) -> None:
        self._index = index

    @classmethod
    def load(cls, folder: Path, dim: int):
        return cls(faiss_module().read_index(str(folder / cls.file)))

    def save(self, folder: Path) -> None:
        faiss_module().write_index(self._index, str(folder / self.file))

    def _set_list(self, list_size: int, k: int) -> None:
        raise NotImplementedError

    def _work(self):
        """Distance computations of the last search, if Faiss counts them."""
        return None

    def search(self, queries: np.ndarray, k: int, list_size: int,
               threads: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Untimed, on all threads: (ids, dists)."""
        faiss = faiss_module()
        self._set_list(list_size, k)
        with omp_threads(faiss, threads):
            dists, ids = self._index.search(np.ascontiguousarray(queries, np.float32), k)
        return ids.astype(np.int32), dists

    def time_pass(self, queries: np.ndarray, k: int, list_size: int) -> dict:
        """One single-threaded pass over all queries, timed as a whole."""
        faiss = faiss_module()
        queries = np.ascontiguousarray(queries, np.float32)
        self._set_list(list_size, k)
        with omp_threads(faiss, 1):
            started = time.perf_counter()
            dists, ids = self._index.search(queries, k)
            total = time.perf_counter() - started
        out = {"ids": ids.astype(np.int32), "dists": dists, "seconds": None,
               "total_s": total}
        ndist = self._work()
        if ndist is not None:
            out["dist_mean"] = ndist / len(queries)
        return out
