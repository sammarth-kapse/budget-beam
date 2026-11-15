"""Faiss's HNSW as a second reference beside hnswlib on HNSW experiments.

hnswlib has hand-written SIMD distances only for x86, so on Apple Silicon a
fixed ef that beats it says little. Faiss ships NEON distances. It builds its
own graph with the same M and efConstruction, so its recall at a list size
differs from ours; it is compared at equal recall (the pareto step), and the
timed step reports its recall beside its time.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .faiss_common import FaissReference, faiss_module, omp_threads


class FaissHnswReference(FaissReference):
    name = "faiss_hnsw_reference"
    file = "faiss_hnsw.index"

    def _set_list(self, list_size: int, k: int) -> None:
        self._index.hnsw.efSearch = max(list_size, k)

    def _work(self):
        return float(faiss_module().cvar.hnsw_stats.ndis)

    def time_pass(self, queries, k, list_size):
        faiss_module().cvar.hnsw_stats.reset()
        return super().time_pass(queries, k, list_size)

    @property
    def params(self) -> dict:
        return {"m": int(self._index.hnsw.nb_neighbors(1)),
                "ef_construction": int(self._index.hnsw.efConstruction)}

    @classmethod
    def load_or_build(cls, folder: Path, vectors: np.ndarray, m: int,
                      ef_construction: int, threads: int = 0) -> "FaissHnswReference":
        """The cached index, or a new one built and saved; refuses other parameters."""
        if (folder / cls.file).exists():
            ref = cls.load(folder, vectors.shape[1])
            if ref.params != {"m": m, "ef_construction": ef_construction}:
                raise ValueError(f"{folder / cls.file} was built with {ref.params}; "
                                 f"delete it to rebuild with m={m}, "
                                 f"ef_construction={ef_construction}")
            return ref
        ref = build_faiss_hnsw(vectors, m, ef_construction, threads)
        folder.mkdir(parents=True, exist_ok=True)
        ref.save(folder)
        return ref


def build_faiss_hnsw(vectors: np.ndarray, m: int = 16, ef_construction: int = 200,
                     threads: int = 0) -> FaissHnswReference:
    faiss = faiss_module()
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    started = time.time()
    index = faiss.IndexHNSWFlat(vectors.shape[1], m)  # squared L2, like our kernel
    index.hnsw.efConstruction = ef_construction
    with omp_threads(faiss, threads):
        index.add(vectors)
    print(f"built Faiss HNSW reference (m={m}, ef_construction={ef_construction}) "
          f"in {time.time() - started:.0f} s")
    return FaissHnswReference(index)
