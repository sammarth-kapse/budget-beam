"""A dataset bundle: base vectors, train/test queries and exact answers."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ground_truth import exact_topk
from .vecs import write_vecs


@dataclass
class Bundle:
    name: str
    base: np.ndarray        # (N, d) float32
    train: np.ndarray       # (n_train, d) float32 queries used for learning
    test: np.ndarray        # (n_test, d) float32 queries used for evaluation
    gt_train: np.ndarray    # (n_train, k) int32 exact neighbours
    gt_test: np.ndarray     # (n_test, k) int32
    kth_train: np.ndarray   # (n_train,) float32 exact k-th distance
    kth_test: np.ndarray    # (n_test,) float32
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_vectors(cls, name: str, base, train, test, k: int = 10,
                     meta: dict | None = None) -> "Bundle":
        """Computes exact ground truth and assembles a bundle."""
        base, train, test = (np.ascontiguousarray(a, dtype=np.float32)
                             for a in (base, train, test))
        gt_train, kth_train = exact_topk(base, train, k)
        gt_test, kth_test = exact_topk(base, test, k)
        info = {"n_base": len(base), "dim": base.shape[1], "k": k, **(meta or {})}
        return cls(name, base, train, test, gt_train, gt_test, kth_train, kth_test, info)

    def queries(self, split: str) -> np.ndarray:
        return {"train": self.train, "test": self.test}[split]

    def kth(self, split: str) -> np.ndarray:
        return {"train": self.kth_train, "test": self.kth_test}[split]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {f: getattr(self, f) for f in _ARRAY_FIELDS}
        np.savez(folder / f"{self.name}.npz", **arrays)
        (folder / f"{self.name}.json").write_text(json.dumps(self.meta, indent=2))

    def export_vecs(self, folder: Path) -> list[Path]:
        """Writes base, queries and exact neighbours as .fvecs / .ivecs.

        Other codebases (DARTH, LAET) read these formats, so they can run on
        exactly our vectors, queries and ground truth.
        """
        folder.mkdir(parents=True, exist_ok=True)
        files = {"base.fvecs": self.base, "train.fvecs": self.train,
                 "test.fvecs": self.test, "gt_train.ivecs": self.gt_train,
                 "gt_test.ivecs": self.gt_test}
        paths = []
        for suffix, array in files.items():
            path = folder / f"{self.name}_{suffix}"
            write_vecs(path, array)
            paths.append(path)
        return paths

    @classmethod
    def load(cls, folder: Path, name: str) -> "Bundle":
        with np.load(folder / f"{name}.npz") as z:
            arrays = {f: z[f] for f in _ARRAY_FIELDS}
        meta = json.loads((folder / f"{name}.json").read_text())
        return cls(name=name, meta=meta, **arrays)


_ARRAY_FIELDS = ("base", "train", "test", "gt_train", "gt_test", "kth_train", "kth_test")
