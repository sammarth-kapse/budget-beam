"""Exact ground truth at the experiment's k (task K, DECISIONS 54).

A bundle holds exact top-k ids and k-th distances at one k (10 on every real
bundle). Recall is scored against the k-th distance, so an experiment at
another k needs its own: it is computed once by brute force for the train and
test queries and cached under $BUDGET_BEAM_DATA beside the bundle, with the
bundle's digest and k in its meta, so a regenerated bundle never meets a stale
cache. At the bundle's own k the bundle is returned untouched.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from ..config import MAX_K, data_dir
from .bundle import Bundle
from .export import _digest
from .ground_truth import exact_topk


def bundle_k(bundle: Bundle) -> int:
    """The k of a bundle's ground truth; refuses one whose arrays and meta disagree."""
    k = int(bundle.gt_test.shape[1])
    shapes = {"gt_train": bundle.gt_train.shape, "gt_test": bundle.gt_test.shape,
              "kth_train": bundle.kth_train.shape, "kth_test": bundle.kth_test.shape}
    if (bundle.gt_train.ndim != 2 or bundle.gt_train.shape[1] != k
            or bundle.gt_train.shape[0] != len(bundle.train)
            or bundle.gt_test.shape[0] != len(bundle.test)
            or bundle.kth_train.shape != (len(bundle.train),)
            or bundle.kth_test.shape != (len(bundle.test),)
            or int(bundle.meta.get("k", k)) != k):
        raise ValueError(f"bundle {bundle.name}: ground truth does not agree with itself "
                         f"(meta k = {bundle.meta.get('k')}, {shapes})")
    return k


def require_k(bundle: Bundle, k: int) -> None:
    """Refuses a bundle whose ground truth is at another k than the experiment's."""
    have = bundle_k(bundle)
    if have != k:
        raise ValueError(f"bundle {bundle.name} holds ground truth at k = {have}, the "
                         f"experiment runs at k = {k}: recall would be scored against the "
                         f"{have}-th distance (open it through at_k)")


def bundle_digest(bundle: Bundle) -> str:
    """One digest of the base vectors and the train and test queries."""
    parts = {key: _digest(getattr(bundle, key)) for key in ("base", "train", "test")}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def cache_path(bundle: Bundle, k: int) -> Path:
    return data_dir() / f"{bundle.name}_gt_k{k}.npz"


def _load(path: Path, bundle: Bundle, k: int, digest: str) -> dict:
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {key: z[key] for key in ("gt_train", "gt_test", "kth_train", "kth_test")}
    want = {"bundle": bundle.name, "bundle_digest": digest, "k": k}
    got = {key: meta.get(key) for key in want}
    if got != want:
        raise ValueError(f"{path} holds ground truth for {got}, not {want}; move it away "
                         "to compute it again")
    return arrays


def _compute(path: Path, bundle: Bundle, k: int, digest: str) -> dict:
    print(f"{bundle.name}: exact top-{k} of {len(bundle.train)} train and "
          f"{len(bundle.test)} test queries (brute force, cached in {path})", flush=True)
    gt_train, kth_train = exact_topk(bundle.base, bundle.train, k)
    gt_test, kth_test = exact_topk(bundle.base, bundle.test, k)
    arrays = {"gt_train": gt_train, "gt_test": gt_test, "kth_train": kth_train,
              "kth_test": kth_test}
    meta = {"bundle": bundle.name, "bundle_digest": digest, "k": k,
            "bundle_k": bundle_k(bundle)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)
    return arrays


def at_k(bundle: Bundle, k: int) -> Bundle:
    """The bundle with exact ground truth at `k`: itself at its own k, otherwise a
    copy whose gt and kth arrays come from the cache (computed on first use)."""
    if not 1 <= k <= MAX_K:
        raise ValueError(f"k = {k} is outside 1 to {MAX_K}")
    own = bundle_k(bundle)
    if k == own:
        return bundle
    digest, path = bundle_digest(bundle), cache_path(bundle, k)
    arrays = _load(path, bundle, k, digest) if path.exists() else _compute(path, bundle, k,
                                                                          digest)
    meta = {**bundle.meta, "k": k,
            "ground_truth": {"k": k, "bundle_k": own, "file": path.name,
                             "bundle_digest": digest}}
    out = dataclasses.replace(bundle, meta=meta, **arrays)
    require_k(out, k)
    return out
