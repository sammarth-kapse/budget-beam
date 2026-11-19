"""A holdout query file: test queries no step has built, trained or calibrated on.

Half B is read by every step and its near-target ladder points are placed by it
(DECISIONS 24), so a second, untouched query set shows whether the knobs and
models frozen on train and half A carry over. A holdout file belongs to one
bundle: it stores that bundle's digest and exact top-k ids and k-th distances of
its queries against that bundle's base. It is written once; a second write under
the same name is refused (move the files away to rebuild).

    $BUDGET_BEAM_DATA/<name>.npz   queries, gt, kth, nearest_train_cos (+ extra arrays)
    $BUDGET_BEAM_DATA/<name>.json  meta: source, recipe, seeds, bundle, bundle_digest, ...
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..calibrate import split_ab
from .bundle import Bundle
from .export import _digest
from .ground_truth import exact_topk
from .truth import bundle_digest

NEAR_COS = 0.98  # a query this close (cosine) to a training query is "near train"
_BLOCK = 1024


@dataclass
class Holdout:
    name: str
    queries: np.ndarray            # (n, d) float32
    gt: np.ndarray                 # (n, k) int32 exact neighbours in the bundle's base
    kth: np.ndarray                # (n,) float32 exact k-th distance
    nearest_train_cos: np.ndarray  # (n,) float64 cosine to the closest training query
    meta: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)  # other arrays kept in the file (row ids)

    @property
    def k(self) -> int:
        return int(self.gt.shape[1])

    def digest(self) -> str:
        """One digest of the queries and their exact answers."""
        parts = {key: _digest(getattr(self, key)) for key in ("queries", "gt", "kth")}
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        paths = [folder / f"{self.name}.{ext}" for ext in ("npz", "json")]
        if any(p.exists() for p in paths):
            raise FileExistsError(f"{paths[0]} or {paths[1]} exists; a holdout file is "
                                  "written once (move it away to rebuild)")
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(paths[0], queries=self.queries, gt=self.gt, kth=self.kth,
                 nearest_train_cos=self.nearest_train_cos, **self.extra)
        paths[1].write_text(json.dumps({**self.meta, "digest": self.digest()}, indent=2))

    @classmethod
    def load(cls, folder: Path, name: str) -> "Holdout":
        folder = Path(folder)
        with np.load(folder / f"{name}.npz") as z:
            main = {key: z[key] for key in ("queries", "gt", "kth", "nearest_train_cos")}
            extra = {key: z[key] for key in z.files if key not in main}
        meta = json.loads((folder / f"{name}.json").read_text())
        return cls(name=name, meta=meta, extra=extra, **main)


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def nearest_train_cosine(train: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Each query's largest cosine to any training query (vectors normalised here,
    so it also holds for raw GIST descriptors)."""
    t = _unit(train)
    out = np.empty(len(queries), np.float64)
    for start in range(0, len(queries), _BLOCK):
        out[start:start + _BLOCK] = (_unit(queries[start:start + _BLOCK]) @ t.T).max(1)
    return out


def near_share(cosines: np.ndarray, threshold: float = NEAR_COS) -> float:
    return float((np.asarray(cosines) >= threshold).mean()) if len(cosines) else 0.0


def near_train(bundle: Bundle, queries: np.ndarray, cos: np.ndarray | None = None) -> dict:
    """Share of half A, half B and the holdout queries whose nearest training query
    has cosine >= NEAR_COS: a holdout set much nearer train than half B would read
    as easier for a reason that is not the method."""
    half_a, half_b = split_ab(len(bundle.test))
    cos = nearest_train_cosine(bundle.train, queries) if cos is None else cos
    return {"threshold": NEAR_COS, "rule": "cosine >= threshold to the closest training query",
            "share": {"half_a": near_share(nearest_train_cosine(bundle.train,
                                                                bundle.test[half_a])),
                      "half_b": near_share(nearest_train_cosine(bundle.train,
                                                                bundle.test[half_b])),
                      "holdout": near_share(cos)},
            "n": {"half_a": len(half_a), "half_b": len(half_b), "holdout": len(queries)}}


def make_holdout(name: str, bundle: Bundle, queries: np.ndarray, meta: dict,
                 extra: dict | None = None) -> Holdout:
    """Exact top-k (the bundle's k) of `queries` in the bundle's base, the nearest
    training query of each, and the meta that ties the file to the bundle."""
    queries = np.ascontiguousarray(queries, np.float32)
    k = int(bundle.gt_test.shape[1])
    gt, kth = exact_topk(bundle.base, queries, k)
    cos = nearest_train_cosine(bundle.train, queries)
    info = {**meta, "name": name, "bundle": bundle.name, "bundle_digest": bundle_digest(bundle),
            "k": k, "n_queries": int(len(queries)), "dim": int(queries.shape[1]),
            "near_train": near_train(bundle, queries, cos)}
    return Holdout(name, queries, gt, kth, cos, info, dict(extra or {}))
