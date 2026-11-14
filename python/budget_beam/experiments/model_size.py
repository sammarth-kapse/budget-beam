"""Ablation: how big does the gain model need to be?

A larger forest predicts a little better but every call costs more, and the
call sits inside a query that takes only tens of microseconds. This step
retrains at several sizes and reports counted and timed speedups side by side.
"""
from __future__ import annotations

import time

import numpy as np

from ..model import train_models
from ..records import write_record
from .offline import run_offline
from .setup import Workspace
from .timed import run_timed

SIZES = ((200, 63), (60, 15), (30, 15), (30, 7), (12, 7))  # (trees, leaves)


def _call_cost_us(forest, n_features: int) -> float:
    x = np.random.default_rng(0).standard_normal((20000, n_features)).astype(np.float32)
    start = time.perf_counter()
    forest.predict(x)
    return (time.perf_counter() - start) / len(x) * 1e6


def run_model_size(ws: Workspace) -> list[dict]:
    cfg, original = ws.config, ws.models
    n_features = ws.train.feats.shape[-1] + 2
    records = []
    for trees, leaves in SIZES:
        ws.models = train_models(ws.train, cfg.search, cfg.backend, cfg.cost,
                                 n_estimators=trees, num_leaves=leaves)
        cost = _call_cost_us(ws.models.gain, n_features)
        counted = {(r["target"], r["policy"]): r for r in run_offline(ws)}
        timed = {(r["target"], r["policy"]): r for r in run_timed(ws)}
        for target in cfg.targets:
            c, t = counted[(target, "budget_beam")], timed[(target, "budget_beam")]
            record = dict(experiment=cfg.name, kind="model_size", target=target,
                          trees=trees, leaves=leaves, call_us=cost,
                          recall_mean=t["recall_mean"], checks_mean=t["checks_mean"],
                          dist_speedup_vs_fixed=c["dist_speedup_vs_fixed"],
                          time_speedup_vs_fixed=t["time_speedup_vs_fixed"])
            write_record(cfg.results_dir / "model_size", f"{target}_{trees}x{leaves}", **record)
            records.append(record)
    ws.models = original
    return records
