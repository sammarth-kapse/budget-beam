"""Task K-cens: how many of one_shot's training labels are censored.

one_shot's need model is trained on the first checkpoint with perfect recall@k;
a training query that never reaches it within the last list size is labelled
twice that size (`model.train.needed_log2_list`), a censored label. At k = 100
that is a large share of the training queries, which may weaken one_shot there
and so flatter Budget Beam's margin over it. This step counts them from the
cached training traces with the training code's own label function.

It reads only the bundle and `traces_train.npz`: no graph, search, model or
other record is built, loaded or changed, and it refuses when the traces are
not cached. Counted, nothing timed. Record: results/<exp>/censored/one_shot_label.json.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..config import data_dir
from ..model.train import needed_log2_list
from ..traces import Traces
from .graph_source import check_cached_traces

STEP = "censored"
RECORD = "one_shot_label"


class CensoredRefused(RuntimeError):
    """The cached training traces are missing; nothing was written."""

    def __init__(self, detail: str):
        super().__init__(f"{STEP} refused: {detail}. Nothing written")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def censored_labels(traces: Traces, grid) -> dict:
    """Counts of censored need labels, read off the label the training code fits."""
    grid = np.asarray(grid)
    labels = needed_log2_list(traces, list(grid))
    censored = labels == np.log2(2 * grid[-1])
    perfect = (traces.recall >= 1.0).any(1)
    if not np.array_equal(censored, ~perfect):  # a label at 2 L_last is never a grid size
        raise AssertionError("censored labels disagree with the queries never at recall 1")
    n = int(len(labels))
    return {"n_train": n, "n_censored": int(censored.sum()),
            "share_censored": float(censored.mean()) if n else 0.0,
            "last_list_size": int(grid[-1]), "censored_label": int(2 * grid[-1]),
            "train_recall_at_last_mean": float(traces.recall[:, -1].astype(np.float64).mean())
            if n else None}


def run_censored(ws) -> list[dict]:
    cfg = ws.config
    path = data_dir() / cfg.name / "traces_train.npz"
    if not path.exists():
        raise CensoredRefused(f"no cached training traces {path} (run the offline step "
                              "first; this step builds nothing)")
    traces = Traces.load(path)
    check_cached_traces(traces, cfg.search, path)
    record = dict(kind=STEP, experiment=cfg.name, k=cfg.k, grid=list(cfg.grid),
                  **censored_labels(traces, cfg.grid), traces=str(path),
                  traces_sha256=_sha256(path), reading="counted, training traces only",
                  timed=False,
                  rule="the need label is the first checkpoint with perfect tie-aware "
                       "recall@k; a query with none is labelled twice the last list size "
                       "(censored; model/train.py needed_log2_list)")
    ws.record(cfg.results_dir / STEP, RECORD, **record)
    return [record]
