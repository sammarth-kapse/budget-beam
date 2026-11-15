"""Builds the training tables from traces and fits the three models.

gain model   : Budget Beam. Predicts recall gained by searching h more stages.
recall model : DARTH-style baseline. Predicts current recall.
need model   : LAET-style baseline. Predicts log2 of the list size a query needs.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import SearchConfig
from ..traces import Traces
from .gbdt import FlatForest, fit_forest


@dataclass
class Models:
    gain: FlatForest
    recall: FlatForest
    need: FlatForest
    work_mult: np.ndarray  # (S, H) expected work(s + h) / work(s)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"work_mult": self.work_mult}
        for name in ("gain", "recall", "need"):
            arrays.update(getattr(self, name).to_arrays(f"{name}."))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "Models":
        with np.load(path) as z:
            forests = {n: FlatForest.from_arrays(z, f"{n}.")
                       for n in ("gain", "recall", "need")}
            return cls(work_mult=z["work_mult"], **forests)


def work_multipliers(traces: Traces, horizons, cost: str = "distance") -> np.ndarray:
    """Expected cost of searching from stage s to stage s + h, as a multiple of
    the work done so far: the policy charges ndist * (mult - 1).

    cost="distance" counts distance computations. cost="time" uses measured
    stage times instead, expressed in first-stage distance-equivalents, because
    a distance in a deep search costs more than one in a shallow search.
    """
    ndist, n_stages = traces.ndist, traces.recall.shape[1]
    if cost == "time":
        if traces.secs is None:
            raise ValueError("these traces have no stage times; delete the cached "
                             "traces_train.npz so they are collected again")
        secs = traces.secs.astype(np.float64)
        per_distance = np.mean(secs[:, 0] / ndist[:, 0])
    mult = np.ones((n_stages, len(horizons)), np.float32)
    for s in range(n_stages):
        for j, h in enumerate(horizons):
            later = min(s + h, n_stages - 1)
            if cost == "time":
                extra = (secs[:, later] - secs[:, s]) / per_distance
                mult[s, j] = 1.0 + np.mean(extra / ndist[:, s])
            else:
                mult[s, j] = np.mean(ndist[:, later] / ndist[:, s])
    return mult


def gain_table(traces: Traces, horizons, mult: np.ndarray, subsample: float = 0.5,
               seed: int = 0):
    """One row per (query, stage, horizon): features -> recall gained."""
    rng = np.random.default_rng(seed)
    n, n_stages = traces.recall.shape
    rows, targets = [], []
    for j, h in enumerate(horizons):
        pick = rng.choice(n, max(1, int(n * subsample)), replace=False)
        for s in range(n_stages - 1):
            later = min(s + h, n_stages - 1)
            extra = np.tile([np.log2(h), np.log(mult[s, j])], (len(pick), 1))
            rows.append(np.hstack([traces.feats[pick, s], extra]))
            targets.append(traces.recall[pick, later] - traces.recall[pick, s])
    return np.vstack(rows).astype(np.float32), np.concatenate(targets)


def needed_log2_list(traces: Traces, grid) -> np.ndarray:
    """log2 of the first list size with perfect recall (2x the largest if none)."""
    perfect = traces.recall >= 1.0
    first = np.where(perfect.any(1), np.asarray(grid)[perfect.argmax(1)], 2 * grid[-1])
    return np.log2(first)


def train_models(traces: Traces, config: SearchConfig, backend: str = "auto",
                 cost: str = "distance", timings: dict | None = None,
                 **gbdt_params) -> Models:
    """Fits the three models. If `timings` is given, it receives the seconds
    each model took, table building included (the method-cost record)."""
    timings = {} if timings is None else timings
    n_feats = traces.feats.shape[-1]

    def timed(name, fit):
        start = time.perf_counter()
        out = fit()
        timings[name] = time.perf_counter() - start
        return out

    def fit_gain():
        mult = work_multipliers(traces, config.horizons, cost)
        x_gain, y_gain = gain_table(traces, config.horizons, mult)
        return fit_forest(x_gain, y_gain, backend, **gbdt_params), mult

    gain, mult = timed("gain", fit_gain)
    recall = timed("recall", lambda: fit_forest(
        traces.feats.reshape(-1, n_feats), traces.recall.reshape(-1), backend, **gbdt_params))
    need = timed("need", lambda: fit_forest(
        traces.feats[:, 0], needed_log2_list(traces, config.grid), backend, **gbdt_params))
    return Models(gain=gain, recall=recall, need=need, work_mult=mult)
