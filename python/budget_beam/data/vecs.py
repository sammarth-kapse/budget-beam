"""The TEXMEX `.fvecs` / `.ivecs` formats, read by GIST1M and written for other codebases.

Each row is an int32 dimension followed by that many float32 (fvecs) or int32
(ivecs) values, little-endian, with no file header.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_CHUNK_ROWS = 65536  # rows per write, so a 1M x 960 export never doubles in memory
_KINDS = {".fvecs": np.float32, ".ivecs": np.int32}


def _kind(path: Path) -> type:
    if path.suffix not in _KINDS:
        raise ValueError(f"{path}: expected a .fvecs or .ivecs file")
    return _KINDS[path.suffix]


def _rows_view(path: Path) -> np.ndarray:
    """The file as an (n, 1 + d) int32 memory map, after checking its size."""
    raw = np.memmap(path, dtype="<i4", mode="r")
    if raw.size == 0:
        raise ValueError(f"{path} is empty")
    dim = int(raw[0])
    if dim <= 0 or raw.size % (dim + 1):
        raise ValueError(f"{path}: size {4 * raw.size} B is not a whole number of "
                         f"{dim}-d rows")
    return raw.reshape(-1, dim + 1)


def count_vecs(path: str | Path) -> int:
    """Rows in the file, read from its size alone."""
    return len(_rows_view(Path(path)))


def read_vecs(path: str | Path, rows: np.ndarray | None = None) -> np.ndarray:
    """Reads all rows, or only `rows` (in that order), without loading the rest.

    Only the selected rows are copied out of the memory map, so sampling 25K
    queries from GIST's 500K learn set does not read 1.9 GB into memory.
    """
    path = Path(path)
    dtype = _kind(path)
    view = _rows_view(path)
    picked = np.asarray(view if rows is None else view[np.asarray(rows)])
    dim = view.shape[1] - 1
    if not np.all(picked[:, 0] == dim):
        raise ValueError(f"{path}: rows do not all have dimension {dim}")
    values = np.ascontiguousarray(picked[:, 1:])
    return values.view(dtype) if dtype is np.float32 else values


def write_vecs(path: str | Path, array: np.ndarray) -> None:
    """Writes a 2-d array; float32 goes to .fvecs and int32 to .ivecs."""
    path = Path(path)
    dtype = _kind(path)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-d array, got shape {array.shape}")
    n, dim = array.shape
    with path.open("wb") as f:
        for start in range(0, n, _CHUNK_ROWS):
            chunk = np.ascontiguousarray(array[start:start + _CHUNK_ROWS], dtype=dtype)
            out = np.empty((len(chunk), dim + 1), "<i4")
            out[:, 0] = dim
            out[:, 1:] = chunk.view("<i4") if dtype is np.float32 else chunk
            out.tofile(f)
