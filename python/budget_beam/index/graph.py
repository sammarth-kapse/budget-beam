"""Proximity graphs as flat arrays, plus the HNSW builder and its reference search."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order

from .. import _core


@dataclass
class GraphIndex:
    """A graph over `vectors`. The vectors are not saved with the graph."""
    kind: str
    vectors: np.ndarray   # (N, d) float32
    adj: np.ndarray       # (N, degree) int32, padded with -1
    entry: int
    up_ptr: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int64))
    up_nb: np.ndarray = field(default_factory=lambda: np.zeros(1, np.int32))
    up_m: int = 0
    max_level: int = 0
    meta: dict = field(default_factory=dict)
    _core_graph: object = field(default=None, repr=False, compare=False)

    @property
    def core(self):
        """The C++ view of this graph (created once)."""
        if self._core_graph is None:
            self._core_graph = _core.Graph(self.vectors, self.adj, self.up_ptr,
                                           self.up_nb, self.up_m, self.entry,
                                           self.max_level)
        return self._core_graph

    def save(self, folder: Path, name: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f"{name}.npz", adj=self.adj, up_ptr=self.up_ptr,
                 up_nb=self.up_nb)
        info = {"kind": self.kind, "entry": int(self.entry), "up_m": int(self.up_m),
                "max_level": int(self.max_level), **self.meta}
        (folder / f"{name}.json").write_text(json.dumps(info, indent=2))

    @classmethod
    def load(cls, folder: Path, name: str, vectors: np.ndarray) -> "GraphIndex":
        info = json.loads((folder / f"{name}.json").read_text())
        with np.load(folder / f"{name}.npz") as z:
            arrays = {key: z[key] for key in ("adj", "up_ptr", "up_nb")}
        core_keys = ("kind", "entry", "up_m", "max_level")
        meta = {key: v for key, v in info.items() if key not in core_keys}
        return cls(vectors=np.ascontiguousarray(vectors, np.float32), meta=meta,
                   **{key: info[key] for key in core_keys}, **arrays)


def unreachable_count(adj: np.ndarray, entry: int) -> int:
    """Nodes no search from `entry` can ever reach: a recall ceiling for the graph."""
    valid = adj >= 0  # rows are compacted, so each row's valid ids come first
    indptr = np.concatenate([[0], np.cumsum(valid.sum(1))])
    m = csr_matrix((np.ones(int(indptr[-1]), np.int8), adj[valid], indptr),
                   shape=(len(adj), len(adj)))
    return len(adj) - len(breadth_first_order(m, entry, return_predecessors=False))


class HnswReference:
    """hnswlib's own search over the same graph: the fixed-ef speed reference."""
    name = "hnswlib_reference"
    file = "hnswlib.bin"

    def __init__(self, index) -> None:
        self._index = index

    @classmethod
    def load(cls, folder: Path, dim: int) -> "HnswReference":
        return cls(_core.HnswIndex.load(dim, str(folder / cls.file)))

    def save(self, folder: Path) -> None:
        self._index.save(str(folder / self.file))

    def search(self, queries: np.ndarray, k: int, list_size: int,
               threads: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Untimed, on all threads: (ids, dists)."""
        return self._index.search_untimed(np.ascontiguousarray(queries, np.float32), k,
                                          list_size, threads)

    def time_pass(self, queries: np.ndarray, k: int, list_size: int) -> dict:
        """One single-threaded pass, every query timed on its own."""
        ids, dists, seconds = self._index.search(np.ascontiguousarray(queries, np.float32),
                                                 k, list_size, 1)
        return {"ids": ids, "dists": dists, "seconds": seconds}


def build_hnsw(vectors: np.ndarray, m: int = 16, ef_construction: int = 200,
               threads: int = 0, seed: int = 100, return_reference: bool = False):
    """Builds an HNSW graph with hnswlib and exports it.

    With return_reference=True also returns hnswlib's live index, wrapped as the
    reference fixed-ef baseline.
    """
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    started = time.time()
    index = _core.HnswIndex(vectors.shape[1], len(vectors), m, ef_construction, seed)
    index.add(vectors, threads)
    g = index.export_graph()
    meta = {"m": m, "ef_construction": ef_construction, "seed": seed,
            "build_seconds": round(time.time() - started, 1)}
    graph = GraphIndex("hnsw", vectors, g["adj"], g["entry"], g["up_ptr"], g["up_nb"],
                       g["up_m"], g["max_level"], meta)
    return (graph, HnswReference(index)) if return_reference else graph
