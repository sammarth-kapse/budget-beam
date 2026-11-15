"""Two checks behind the V2a variants (docs/V2.md), each written as a record.

scale_spread   (training queries only) whether E3's scale, first_mean, puts
               the distances of different queries on one scale: the spread
               of the final k-th distance across queries, raw, over
               first_mean, and over the squared query norm (the other scale
               considered).
e2_calibration (half A) whether E2's map removes the bias the diagnosis
               found among low predictions, on queries it was not fitted on.
"""
from __future__ import annotations

import numpy as np

from .. import _core
from .. import diagnosis as dg
from .setup import Workspace

BINS = 10


def _spread(a: np.ndarray) -> float:
    p10, p90 = np.percentile(np.asarray(a, np.float64), [10, 90])
    return float(p90 / p10)


def scale_spread(ws: Workspace) -> dict:
    names = list(_core.feature_names())
    feats = ws.train.feats
    dk = feats[:, -1, names.index("dk")].astype(np.float64)
    first_mean = feats[:, -1, names.index("first_mean")].astype(np.float64)
    queries = ws.bundle.queries("train").astype(np.float64)
    norm2 = np.einsum("ij,ij->i", queries, queries)
    settled = feats[:, 0, names.index("first_mean")] == feats[:, -1, names.index("first_mean")]
    return {"query_set": "train", "n_queries": len(ws.train),
            "kth_p90_over_p10_raw": _spread(dk),
            "kth_p90_over_p10_over_first_mean": _spread(dk / first_mean),
            "kth_p90_over_p10_over_query_norm2": _spread(dk / norm2),
            "first_mean_p90_over_p10": _spread(first_mean),
            "first_mean_settled_at_first_checkpoint": float(settled.mean())}


def e2_calibration(ws: Workspace, spec) -> dict:
    """True gain against E2's raw and mapped prediction, by tenths of the raw one."""
    traces = ws.test.subset(ws.half_a)
    models, horizons = spec.models, spec.config.horizons
    x = dg.gain_inputs(traces, horizons, models.work_mult)
    last = traces.recall.shape[1] - 1
    flat = x[:, :last].reshape(-1, x.shape[-1])
    raw = np.maximum(models.gain.predict_raw(flat), 0)
    mapped = np.maximum(models.gain.predict(flat), 0)
    true = dg.true_gain(traces, horizons)[:, :last].ravel()
    order = np.argsort(raw, kind="stable")
    bins = [{"raw_mean": float(raw[c].mean()), "mapped_mean": float(mapped[c].mean()),
             "true_mean": float(true[c].mean()), "true_zero_share": float((true[c] <= 0).mean())}
            for c in np.array_split(order, BINS)]
    return {"query_set": "half_a", "n_queries": len(traces), "bins": bins,
            "raw": dg.calibration(raw, true), "mapped": dg.calibration(mapped, true)}
