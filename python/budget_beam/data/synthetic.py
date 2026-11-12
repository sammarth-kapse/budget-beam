"""Synthetic clustered data for tests and smoke runs (no downloads needed)."""
from __future__ import annotations

import numpy as np

from .bundle import Bundle


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_bundle(n_base: int = 20000, n_train: int = 2000, n_test: int = 1000,
                dim: int = 48, n_clusters: int = 64, seed: int = 0,
                name: str = "synth", latent_dim: int | None = None) -> Bundle:
    """Unit vectors drawn around cluster centres of very different tightness.

    Queries mix easy ones (near a base point) with hard ones (between clusters),
    so per-query search effort is skewed the way real workloads are.

    latent_dim: if set, points live in that many dimensions and are linearly
    embedded into `dim`, mimicking text embeddings (many dimensions, far fewer
    degrees of freedom) so that distance cost is realistic.
    """
    rng = np.random.default_rng(seed)
    inner = latent_dim or dim
    centres = rng.standard_normal((n_clusters, inner))
    spread = rng.uniform(0.15, 0.9, n_clusters)
    lift = rng.standard_normal((inner, dim)) / np.sqrt(inner) if latent_dim else None

    def sample(n: int) -> np.ndarray:
        c = rng.integers(0, n_clusters, n)
        x = centres[c] + spread[c, None] * rng.standard_normal((n, inner))
        return x if lift is None else x @ lift + 0.02 * rng.standard_normal((n, dim))

    def make_queries(n: int) -> np.ndarray:
        q = sample(n)
        hard = rng.random(n) < 0.3  # blend two clusters: far from everything
        q[hard] = 0.5 * (q[hard] + sample(int(hard.sum())))
        return _unit(q)

    meta = {"source": "synthetic", "seed": seed, "n_clusters": n_clusters}
    return Bundle.from_vectors(name, _unit(sample(n_base)), make_queries(n_train),
                               make_queries(n_test), meta=meta)
