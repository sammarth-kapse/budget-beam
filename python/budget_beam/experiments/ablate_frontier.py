"""Task IMP-C2: the frontier_plus signal row's values, a wider frontier profile.

Seven values per checkpoint from the searcher's results and pile
(`cpp/include/bb/frontier_ext.h`): log1p of the scored nodes outside the top-k
within 5%, 20% and 50% of dk; log1p of the pile entries within 10% and 50% of
dk; the list's distance at rank min(2k, L) and at rank min(4k, L) over dk.
They come from a separate C++ trace (`_core.trace(..., ext=True)`) of the
training queries and half A, cached under `$BUDGET_BEAM_DATA/<exp>/ablate/`;
half B is never traced. That trace must give the default traces' features,
top-k ids, distances and work bit for bit, every time it is read, or nothing
is used. FeatureExtractor, the search loop and the default caches do not
change.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .. import _core
from ..traces import Traces
from .ablate_grids import grid_folder

FIELDS = ("feats", "ids", "dists", "work")   # must equal the default traces exactly
NAMES = tuple(_core.ext_names())
BANDS = {"nonresult": "5%, 20%, 50% of dk", "pile": "10%, 50% of dk"}  # strings: not intervals
RANKS = ("min(2k, L)", "min(4k, L)")


def ext_path(ws, split: str) -> Path:
    return grid_folder(ws) / f"traces_ext_{split}.npz"


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_equal(ext: dict, default: Traces, where: str) -> None:
    """The ext trace's feats, ids, dists and work are the default trace's, bit for bit."""
    diff = [f for f in FIELDS if not _same_bits(np.asarray(ext[f]), getattr(default, f))]
    if diff:
        raise ValueError(f"{where}: the ext trace differs from the default traces in {diff}")
    if ext["ext"].shape != (*default.feats.shape[:2], len(NAMES)):
        raise ValueError(f"{where}: ext has shape {ext['ext'].shape}")


def traced_ext(ws, split: str, queries: np.ndarray) -> dict:
    """The ext trace of `queries` (training queries or half A), collected once."""
    path = ext_path(ws, split)
    if path.exists():
        with np.load(path) as z:
            out = {name: z[name] for name in z.files}
        if tuple(out.pop("names").tolist()) != NAMES:
            raise ValueError(f"{path} holds other ext values than {NAMES}")
        return out
    queries = np.ascontiguousarray(queries, np.float32)
    out = _core.trace(ws.graph.core, queries, list(ws.config.grid), ws.config.k,
                      ws.config.threads, ext=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, names=np.array(NAMES), **out)
    os.replace(tmp, path)
    return out


def ext_values(ws, train: Traces, half_a: Traces) -> tuple[np.ndarray, np.ndarray, dict]:
    """(train, half A) values (n, S, 7), checked against the default traces given, and
    facts for the records."""
    tr = traced_ext(ws, "train", ws.bundle.queries("train"))
    check_equal(tr, train, str(ext_path(ws, "train")))
    a = traced_ext(ws, "half_a", ws.bundle.test[ws.half_a])
    check_equal(a, half_a, str(ext_path(ws, "half_a")))
    counts = np.expm1(a["ext"][:, :, :5].astype(np.float64)).mean((0, 1))
    facts = {"ext_values": list(NAMES), "ext_bands": BANDS, "ext_ranks": list(RANKS),
             "ext_traces_equal_default": list(FIELDS),
             "ext_traces": [str(ext_path(ws, s).name) for s in ("train", "half_a")],
             "ext_count_means_half_a": dict(zip(NAMES[:5], counts.tolist()))}
    return tr["ext"].astype(np.float64), a["ext"].astype(np.float64), facts
