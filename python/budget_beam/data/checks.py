"""Checks on a dataset bundle that the evaluation depends on."""
from __future__ import annotations

import hashlib
from itertools import combinations

import numpy as np


class LeakError(ValueError):
    """The same query vector is in two of the training, calibration and reporting sets."""


def _row_digests(vectors: np.ndarray) -> dict[bytes, list[int]]:
    vectors = np.ascontiguousarray(vectors, np.float32)
    out: dict[bytes, list[int]] = {}
    for i, row in enumerate(vectors):
        out.setdefault(hashlib.blake2b(row.tobytes(), digest_size=16).digest(), []).append(i)
    return out


def query_split_check(sets: dict[str, np.ndarray]) -> dict:
    """Counts query vectors shared, byte for byte, by any two of `sets`.

    Disjoint row indices do not rule out duplicate vectors (the same query
    text embedded twice, or a duplicated row in the source files), so the
    sets are compared by content. Digest matches are confirmed by comparing
    the vectors themselves.
    """
    digests = {name: _row_digests(v) for name, v in sets.items()}
    shared = {}
    for a, b in combinations(sets, 2):
        rows = 0
        for key in digests[a].keys() & digests[b].keys():
            same = [i for i in digests[a][key]
                    if any(np.array_equal(sets[a][i], sets[b][j]) for j in digests[b][key])]
            rows += len(same)
        shared[f"{a}_vs_{b}"] = rows
    return {"disjoint": not any(shared.values()), "shared_rows": shared,
            "rows": {name: int(len(v)) for name, v in sets.items()},
            "method": "byte-for-byte float32 rows (blake2b digests, matches confirmed)"}


def require_disjoint(check: dict, dataset: str) -> None:
    if not check["disjoint"]:
        raise LeakError(f"{dataset}: query sets share vectors {check['shared_rows']}; "
                        "rebuild the bundle so train, half A and half B are disjoint")
