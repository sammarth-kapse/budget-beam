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

from .. import _core
from ..config import SearchConfig
from ..traces import Traces
from .gbdt import FlatForest, fit_forest
from .isotonic import fit_stage_maps, holdout_split


@dataclass
class Models:
    gain: FlatForest
    recall: FlatForest
    need: FlatForest
    work_mult: np.ndarray  # (S, H) expected work(s + h) / work(s)
    # The gain model was fitted on bb::scale_free inputs (variant E3); the
    # Budget Beam policy reads this, so model and policy cannot disagree.
    gain_scale_free: bool = False

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"work_mult": self.work_mult,
                  "gain_scale_free": np.asarray(self.gain_scale_free)}
        for name in ("gain", "recall", "need"):
            arrays.update(getattr(self, name).to_arrays(f"{name}."))
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "Models":
        with np.load(path) as z:
            forests = {n: FlatForest.from_arrays(z, f"{n}.")
                       for n in ("gain", "recall", "need")}
            scale_free = bool(z["gain_scale_free"]) if "gain_scale_free" in z else False
            return cls(work_mult=z["work_mult"], gain_scale_free=scale_free, **forests)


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
               seed: int = 0, scale_free: bool = False, with_stage: bool = False):
    """One row per (query, stage, horizon): features -> recall gained.

    scale_free: the features as the C++ `bb::scale_free` gives them (E3).
    with_stage: also return each row's checkpoint. subsample=1 keeps every query.
    """
    rng = np.random.default_rng(seed)
    n, n_stages = traces.recall.shape
    feats = _core.scale_free_features(traces.feats) if scale_free else traces.feats
    rows, targets, stages = [], [], []
    for j, h in enumerate(horizons):
        pick = (np.arange(n) if subsample >= 1 else
                rng.choice(n, max(1, int(n * subsample)), replace=False))
        for s in range(n_stages - 1):
            later = min(s + h, n_stages - 1)
            extra = np.tile([np.log2(h), np.log(mult[s, j])], (len(pick), 1))
            rows.append(np.hstack([feats[pick, s], extra]))
            targets.append(traces.recall[pick, later] - traces.recall[pick, s])
            stages.append(np.full(len(pick), s, np.int32))
    x, y = np.vstack(rows).astype(np.float32), np.concatenate(targets)
    return (x, y, np.concatenate(stages)) if with_stage else (x, y)


def train_gain(traces: Traces, config: SearchConfig, backend: str = "auto",
               cost: str = "distance", scale_free: bool = False, holdout: float = 0.0,
               calibrate: bool = False, table_seed: int = 0,
               **gbdt_params) -> tuple[FlatForest, np.ndarray, dict]:
    """The gain model and its work multipliers, from training traces only.

    The defaults are the v1 model. Variants (docs/V2.md): `scale_free` (E3)
    fits on scale-free features; `holdout` keeps that share of the training
    queries out of the forest and its multipliers; `calibrate` (E2, needs a
    holdout) fits a monotone map per checkpoint on the held-out queries.
    `table_seed` draws the table's query subsample (E8's seed rows; the
    forest's own seed is the gbdt parameter `seed`).
    Returns (forest, work_mult, facts about the fit).
    """
    if calibrate and not holdout > 0:
        raise ValueError("a calibrated gain model needs held-out training queries")
    fit, held = (holdout_split(len(traces), holdout) if holdout > 0
                 else (np.arange(len(traces)), np.zeros(0, np.int64)))
    part = traces if holdout <= 0 else traces.subset(fit)
    mult = work_multipliers(part, config.horizons, cost)
    x, y = gain_table(part, config.horizons, mult, seed=table_seed, scale_free=scale_free)
    forest = fit_forest(x, y, backend, **gbdt_params)
    facts = {"fit_queries": int(len(fit)), "held_out_queries": int(len(held)),
             "gain_rows": int(len(y))}
    if calibrate:
        hx, hy, stage = gain_table(traces.subset(held), config.horizons, mult, subsample=1.0,
                                   scale_free=scale_free, with_stage=True)
        forest = fit_stage_maps(forest, hx, hy, stage, traces.recall.shape[1] - 1)
        facts.update(map_rows=int(len(hy)), map_knots=int(len(forest.map_x)))
    return forest, mult, facts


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
        forest, mult, _ = train_gain(traces, config, backend, cost, **gbdt_params)
        return forest, mult

    gain, mult = timed("gain", fit_gain)
    recall = timed("recall", lambda: fit_forest(
        traces.feats.reshape(-1, n_feats), traces.recall.reshape(-1), backend, **gbdt_params))
    need = timed("need", lambda: fit_forest(
        traces.feats[:, 0], needed_log2_list(traces, config.grid), backend, **gbdt_params))
    return Models(gain=gain, recall=recall, need=need, work_mult=mult)
