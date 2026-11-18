"""Compact encoding of one query's path: a plain search at every list size L.

hits:  [[L, hits], ...] at the first list size and wherever the hit count
       changes (recall = hits / k, tie-aware)
ndist, nexp: the value at the first list size, then the increase at each next L
       (a larger list makes the same moves and more, so neither ever decreases)

Imports only NumPy, so the fallback figure can decode without the core.
"""
from __future__ import annotations

import numpy as np

DESCRIPTION = ("path from L = `from` to `to`: hits as [[L, hits]] change points (recall = "
               "hits / k); ndist and nexp as [value at `from`, then the increase at each "
               "next L] (cumulative sum decodes)")


def encode_path(hits: np.ndarray, ndist: np.ndarray, nexp: np.ndarray, first: int) -> dict:
    hits, ndist, nexp = (np.asarray(a, np.int64) for a in (hits, ndist, nexp))
    for name, values in (("ndist", ndist), ("nexp", nexp)):
        if (np.diff(values) < 0).any():
            raise ValueError(f"{name} decreases along the path")
    change = np.flatnonzero(np.r_[True, hits[1:] != hits[:-1]])
    return {"from": int(first), "to": int(first + len(hits) - 1),
            "hits": [[int(first + i), int(hits[i])] for i in change],
            "ndist": np.r_[ndist[:1], np.diff(ndist)].tolist(),
            "nexp": np.r_[nexp[:1], np.diff(nexp)].tolist()}


def decode_path(path: dict) -> dict[str, np.ndarray]:
    lists = np.arange(path["from"], path["to"] + 1)
    hits = np.zeros(len(lists), np.int64)
    for size, value in path["hits"]:
        hits[size - path["from"]:] = value
    return {"list": lists, "hits": hits, "ndist": np.cumsum(path["ndist"]),
            "nexp": np.cumsum(path["nexp"])}


def float32_text(values: np.ndarray) -> list:
    """float32 values as the shortest decimals that read back to the same float32."""
    return [None if not np.isfinite(v) else float(str(v)) for v in
            np.asarray(values, np.float32).ravel()]
