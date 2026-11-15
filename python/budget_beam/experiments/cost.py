"""Cost of the method: what the learned rules need before they serve a query
(docs/EVAL.md, "Cost of the method").

The cached ground truth, traces and models may have been built on another
commit or machine, so this step measures each piece again, on this machine,
and checks that it reproduces the cache (nothing is written to the caches):
- exact ground truth for the training queries and the calibration queries
  (half A), checked against the bundle's k-th distances;
- traces of the training queries and of half A (every checkpoint), checked
  against the cached work counts;
- fixed ef's own calibration: one plain search per half-A query, read off at
  every list size (list curves);
- training each model: gain (Budget Beam), recall (recall_target) and need
  (the one-shot rules), each with its training table.
It also records the training and calibration query counts and each model's
size. Times are wall clock on all threads (`threads` in the config), so they
need a quiet machine, like any timing.
"""
from __future__ import annotations

import time

import numpy as np

from ..data.ground_truth import exact_topk
from ..model import train_models
from ..model.gbdt import FlatForest
from ..traces import collect, list_curves
from .setup import Workspace

NEEDED_BY = {
    "ground_truth_train": "budget_beam, recall_target, one_shot, one_shot_staged",
    "ground_truth_calibration": "every policy, fixed ef included",
    "trace_train": "budget_beam, recall_target, one_shot, one_shot_staged",
    "trace_calibration": "every staged rule and one_shot",
    "fixed_calibration": "fixed",
    "train_gain": "budget_beam",
    "train_recall": "recall_target",
    "train_need": "one_shot, one_shot_staged",
}
MODEL_USERS = {"gain": "budget_beam", "recall": "recall_target",
               "need": "one_shot, one_shot_staged"}


def forest_size(forest: FlatForest) -> dict:
    """Trees, nodes, leaves and bytes of a flattened forest (the C++ arrays)."""
    arrays = [forest.feature, forest.threshold, forest.left, forest.right, forest.value,
              forest.nan_left, forest.roots]
    return {"trees": int(len(forest.roots)), "nodes": int(len(forest.feature)),
            "leaves": int((forest.feature < 0).sum()),
            "bytes": int(sum(np.asarray(a).nbytes for a in arrays))}


def _clock(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def run_cost(ws: Workspace) -> list[dict]:
    cfg, bundle = ws.config, ws.bundle
    calib_q, calib_kth = bundle.test[ws.half_a], bundle.kth_test[ws.half_a]
    seconds, checks = {}, {}

    (_, kth), seconds["ground_truth_train"] = _clock(
        lambda: exact_topk(bundle.base, bundle.train, cfg.k))
    checks["ground_truth_train"] = bool(np.allclose(kth, bundle.kth_train, rtol=1e-4))
    (_, kth), seconds["ground_truth_calibration"] = _clock(
        lambda: exact_topk(bundle.base, calib_q, cfg.k))
    checks["ground_truth_calibration"] = bool(np.allclose(kth, calib_kth, rtol=1e-4))

    train, seconds["trace_train"] = _clock(lambda: collect(
        ws.graph, bundle.train, bundle.kth_train, cfg.search, cfg.threads))
    checks["trace_train"] = bool(np.array_equal(train.work, ws.train.work))
    calib, seconds["trace_calibration"] = _clock(lambda: collect(
        ws.graph, calib_q, calib_kth, cfg.search, cfg.threads))
    checks["trace_calibration"] = bool(np.array_equal(calib.work,
                                                      ws.test.subset(ws.half_a).work))
    (_, work), seconds["fixed_calibration"] = _clock(lambda: list_curves(
        ws.graph, calib_q, calib_kth, cfg.k, cfg.grid[-1], cfg.threads))
    checks["fixed_calibration"] = bool(np.array_equal(work, ws.test.list_work[ws.half_a]))

    fits: dict = {}
    train_models(train, cfg.search, cfg.backend, cfg.cost, timings=fits, **cfg.model)
    seconds.update({f"train_{name}": value for name, value in fits.items()})

    models = {name: {**forest_size(getattr(ws.models, name)), "used_by": MODEL_USERS[name]}
              for name in MODEL_USERS}
    record = dict(experiment=cfg.name, kind="cost", n_train_queries=len(bundle.train),
                  n_calibration_queries=len(ws.half_a), n_reporting_queries=len(ws.half_b),
                  n_base=len(bundle.base), dim=int(bundle.base.shape[1]),
                  threads=cfg.threads, seconds=seconds, reproduces_cache=checks,
                  needed_by=NEEDED_BY, models=models)
    ws.record(cfg.results_dir / "cost", "method", **record)

    rows = [dict(kind="cost", item=item, seconds=value, needed_by=NEEDED_BY[item],
                 reproduces_cache=checks.get(item)) for item, value in seconds.items()]
    rows += [dict(kind="cost_model", model=name, **size) for name, size in models.items()]
    rows.append(dict(kind="cost_queries", n_train_queries=record["n_train_queries"],
                     n_calibration_queries=record["n_calibration_queries"],
                     n_reporting_queries=record["n_reporting_queries"]))
    return rows
