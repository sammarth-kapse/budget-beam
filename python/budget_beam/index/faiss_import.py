"""Reads a Faiss `IndexHNSWFlat` file (task G) into our flat graph arrays.

The authors' code (DARTH's Faiss fork, Faiss 1.8) builds its own HNSW graph; to
run Budget Beam on that very graph, its levels, entry point and neighbour lists
are read from the saved index and searched by our kernel. Nothing is rebuilt:
the file is opened read-only (memory-mapped) and never written.

Faiss's layout is already ours: a node of level L (Faiss stores `levels[i]` =
L + 1) owns a block of `cum[L + 1]` slots at `offsets[i]`; the first 2M are the
base layer, then M per upper level, padded with -1. Both searches stop reading a
list at its first -1, so rows are copied as they are (not compacted), and the
import counts any row with an id after a -1. The file's vectors must be the
bundle's base vectors, byte for byte.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import GraphIndex

METRIC_L2 = 1
_HEADER = "<iqqq?i"  # d, ntotal, two dummies, is_trained, metric_type


@dataclass
class FaissHnswFile:
    """The parts of a saved IndexHNSWFlat our kernel needs, memory-mapped."""
    path: Path
    d: int
    n: int
    cum: np.ndarray        # slots before each level within a node's block
    levels: np.ndarray     # (n,) level + 1 of every node
    offsets: np.ndarray    # (n + 1,) start of each node's block in `neighbors`
    neighbors: np.ndarray  # every node's block, -1 padded
    entry: int
    max_level: int
    ef_construction: int
    ef_search: int
    codes_offset: int      # byte offset of the stored vectors (n x d float32)

    @property
    def m(self) -> int:
        return int(self.cum[2] - self.cum[1])

    def vectors(self) -> np.ndarray:
        """The stored base vectors, memory-mapped read-only."""
        return np.memmap(self.path, np.float32, "r", self.codes_offset, (self.n, self.d))


def _read(f, fmt: str) -> tuple:
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def _vector(f, path: Path, dtype: str) -> np.ndarray:
    (size,) = _read(f, "<Q")
    start = f.tell()
    f.seek(size * np.dtype(dtype).itemsize, 1)
    return np.memmap(path, dtype, "r", start, (size,)) if size else np.zeros(0, dtype)


def read_faiss_hnsw(path: str | Path) -> FaissHnswFile:
    """Parses the file; refuses anything but a flat, squared-L2 HNSW index."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(4) != b"IHNf":
            raise ValueError(f"{path} is not a Faiss IndexHNSWFlat file")
        d, n, _, _, _, metric = _read(f, _HEADER)
        if metric != METRIC_L2:
            raise ValueError(f"{path} uses Faiss metric {metric}, not squared L2")
        _vector(f, path, "<f8")  # assign_probas
        cum = np.array(_vector(f, path, "<i4"))
        levels = _vector(f, path, "<i4")
        offsets = _vector(f, path, "<u8")
        neighbors = _vector(f, path, "<i4")
        entry, max_level, ef_construction, ef_search, _ = _read(f, "<iiiii")
        if f.read(4) != b"IxF2":
            raise ValueError(f"{path}: the storage is not a flat L2 index")
        d2, n2, _, _, _, _ = _read(f, _HEADER)
        (words,) = _read(f, "<Q")
        codes_offset = f.tell()
        if (d2, n2) != (d, n) or words != d * n:
            raise ValueError(f"{path}: the storage holds {n2} x {d2} values, not {n} x {d}")
        if f.seek(0, 2) != codes_offset + 4 * words:
            raise ValueError(f"{path} has bytes after the stored vectors")
    return FaissHnswFile(path, d, n, cum, levels, offsets, neighbors, entry, max_level,
                         ef_construction, ef_search, codes_offset)


def _late_ids(rows: np.ndarray) -> int:
    """Rows with a valid id after a -1 (both searches stop at the first -1)."""
    empty = rows < 0
    return int((empty[:, :-1] & ~empty[:, 1:]).any(1).sum())


def to_graph(index: FaissHnswFile, vectors: np.ndarray) -> GraphIndex:
    """The index's graph over `vectors` (which must be the stored ones), as is."""
    n, cum, m = index.n, index.cum, index.m
    levels = np.asarray(index.levels, np.int64)
    offsets = np.asarray(index.offsets, np.int64)
    base = int(cum[1])
    if len(levels) != n or len(offsets) != n + 1 or levels.min() < 1:
        raise ValueError(f"{index.path}: levels or offsets do not describe {n} nodes")
    if not np.array_equal(cum[1:], base + m * np.arange(len(cum) - 1)) or base != 2 * m:
        raise ValueError(f"{index.path}: neighbour slots per level {cum.tolist()} are not "
                         "2M at the base and M above")
    if levels.max() > len(cum) - 1 or not np.array_equal(np.diff(offsets), cum[levels]):
        raise ValueError(f"{index.path}: node blocks do not match their levels")
    if levels.max() - 1 != index.max_level or levels[index.entry] - 1 != index.max_level:
        raise ValueError(f"{index.path}: the entry point is not on the top level")
    nb = np.asarray(index.neighbors)
    if len(nb) != offsets[-1] or nb.min() < -1 or nb.max() >= n:
        raise ValueError(f"{index.path}: neighbour ids outside -1 to {n - 1}")
    adj = np.ascontiguousarray(nb[offsets[:-1, None] + np.arange(base)], np.int32)
    upper = np.ones(len(nb), bool)
    upper[(offsets[:-1, None] + np.arange(base)).ravel()] = False
    up_nb = np.ascontiguousarray(nb[upper], np.int32)
    up_ptr = np.concatenate([[0], np.cumsum((levels - 1) * m)]).astype(np.int64)
    meta = {"m": m, "ef_construction": int(index.ef_construction),
            "late_ids_base": _late_ids(adj),
            "late_ids_upper": _late_ids(up_nb.reshape(-1, m)) if len(up_nb) else 0,
            "nodes_per_level": np.bincount(levels - 1).tolist()}
    return GraphIndex("faiss_hnsw", np.ascontiguousarray(vectors, np.float32), adj,
                      int(index.entry), up_ptr if len(up_nb) else np.zeros(n + 1, np.int64),
                      up_nb if len(up_nb) else np.zeros(1, np.int32), m,
                      int(index.max_level), meta)


def same_vectors(index: FaissHnswFile, vectors: np.ndarray,
                 rows: np.ndarray | None = None, chunk: int = 65536) -> bool:
    """Whether the stored vectors (or only `rows` of them) equal `vectors` bytewise."""
    if vectors.shape != (index.n, index.d) or vectors.dtype != np.float32:
        return False
    stored = index.vectors()
    if rows is not None:
        return bool(np.array_equal(stored[rows].view(np.uint32), vectors[rows].view(np.uint32)))
    return all(np.array_equal(stored[i:i + chunk].view(np.uint32),
                              vectors[i:i + chunk].view(np.uint32))
               for i in range(0, index.n, chunk))


def file_identity(path: str | Path) -> dict:
    """Size, modification time and a digest of everything before the vectors: a
    changed or rebuilt index file shows up in any of them."""
    path = Path(path)
    index = read_faiss_hnsw(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        left = index.codes_offset
        while left:
            block = f.read(min(left, 1 << 24))
            h.update(block)
            left -= len(block)
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "graph_sha256": h.hexdigest()}
