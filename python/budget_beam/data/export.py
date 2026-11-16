"""Exports a bundle for other codebases: base, train, half A and half B (B0, B1, B2).

Half A and half B are written as their own query files, so the authors' code
can tune on A and report on B without ever seeing the other half. The
export folder keeps a digest of every array; a later export of the same
arrays is skipped, a different one is refused (it would silently change the
authors' cached index and models).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .bundle import Bundle
from .vecs import write_vecs

DIGESTS = "export.json"


def _digest(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    h = hashlib.sha256(f"{array.dtype.str}{array.shape}".encode())
    h.update(memoryview(array).cast("B"))
    return h.hexdigest()


def export_bundle(bundle: Bundle, folder: Path, halves: dict[str, np.ndarray]) -> dict:
    """Writes base, train, each named half of the test queries and their exact
    neighbours; returns {file key: path} and the digests.

    halves: {"half_a": test-query indices, "half_b": ...}.
    """
    folder = Path(folder)
    arrays = {"base": bundle.base, "train": bundle.train, "gt_train": bundle.gt_train}
    for half, rows in halves.items():
        arrays[half] = bundle.test[rows]
        arrays[f"gt_{half}"] = bundle.gt_test[rows]
    digests = {key: _digest(value) for key, value in arrays.items()}
    paths = {key: folder / f"{bundle.name}_{key}.{'ivecs' if key.startswith('gt') else 'fvecs'}"
             for key in arrays}
    stamp = folder / DIGESTS
    if stamp.exists():
        saved = json.loads(stamp.read_text())
        if saved.get("digests") == digests and all(p.exists() for p in paths.values()):
            return {"paths": paths, "digests": digests, "reused": True}
        clash = {k for k in digests if k in saved.get("digests", {})
                 and saved["digests"][k] != digests[k]}
        if clash:
            raise ValueError(f"{folder} holds another export of {sorted(clash)}; "
                             "move it away before exporting again")
    folder.mkdir(parents=True, exist_ok=True)
    for key, path in paths.items():
        write_vecs(path, arrays[key])
    stamp.write_text(json.dumps({"bundle": bundle.name, "digests": digests,
                                 "rows": {k: len(v) for k, v in arrays.items()}}, indent=2))
    return {"paths": paths, "digests": digests, "reused": False}
