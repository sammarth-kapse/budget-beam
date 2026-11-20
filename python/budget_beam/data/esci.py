"""Imports the pilot's ESCI embeddings (bge-small) as a dataset bundle.

    ./.venv/bin/python -m budget_beam.data.esci /path/to/esci_bge-small.npz --name esci200k
"""
from __future__ import annotations

import argparse

import numpy as np

from ..config import data_dir
from .bundle import Bundle


def _unit(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def import_pilot_embeddings(npz_path: str, name: str, n_base: int | None = None) -> Bundle:
    """Reads base/train/test from the pilot file and computes exact ground truth."""
    with np.load(npz_path, allow_pickle=False) as z:  # skips the pickled id column
        base, train, test = z["base"][:n_base], z["train"], z["test"]
    meta = {"source": "ESCI product titles (US), pilot embedding file",
            "model": "BAAI/bge-small-en-v1.5", "normalized": True}
    return Bundle.from_vectors(name, _unit(base), _unit(train), _unit(test), meta=meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz_path")
    parser.add_argument("--name", default="esci200k")
    parser.add_argument("--n-base", type=int, default=None)
    args = parser.parse_args()
    bundle = import_pilot_embeddings(args.npz_path, args.name, args.n_base)
    bundle.save(data_dir())
    print(f"saved {args.name}: base {bundle.base.shape}, train {bundle.train.shape}, "
          f"test {bundle.test.shape} -> {data_dir()}")
