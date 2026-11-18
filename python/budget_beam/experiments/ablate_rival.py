"""Task R1: stronger one-shot rivals, rows of the `ablate` step (family "rival").

one_shot's need model has only ever been tuned by a cap. Its label is the first
checkpoint with perfect recall, twice the last list size when there is none
(`model/train.py: needed_log2_list`), fitted with squared error on the first
checkpoint's features with 30 trees x 15 leaves. Each row here is one_shot with
one thing changed: the label, the loss, the model size, the checkpoint it
predicts at, or the training queries (a bootstrap resample, on which v1's gain
model is refitted too, rows boot<i>). Every model is fitted inside the step on
training queries; the cached default models and model/train.py's defaults are
unchanged. The records built from these rows are in `ablate_choice.py`.
"""
from __future__ import annotations

import numpy as np

from .. import diagnosis as dg
from ..model.gbdt import fit_forest
from ..model.train import needed_log2_list
from ..policies import oracle_stops
from ..traces import Traces

FAMILY = "rival"
R90 = 0.9
LABELS = {
    "label_final": "first checkpoint whose recall equals the query's recall at the last "
                   "checkpoint (nothing censored)",
    "label_r90": f"first checkpoint with recall >= {R90}; label_final's value where none",
    "label_cens1024": "the default label, censored at the last list size instead of twice it",
    "label_oracle95": "the checkpoint where the distance-priced oracle stops, at the highest "
                      "price whose mean recall over the training queries is at least 0.95",
    "label_oracle97": "the checkpoint where the distance-priced oracle stops, at the highest "
                      "price whose mean recall over the training queries is at least 0.97",
}
ORACLE_LEVEL = {"label_oracle95": 0.95, "label_oracle97": 0.97}
QUANTILES = {"q50": 0.5, "q70": 0.7}
SIZES = {"m200x31": (200, 31)}
AT = {"at32": 32, "at48": 48}       # grid rows: the default grid from that size on
BOOTS = (1, 2, 3, 4, 5)
BOOT_DRAWS = 20_000                 # training queries drawn with replacement, seed = i


def boot_name(i: int) -> str:
    return f"boot{i}"


def one_shot_boot_name(i: int) -> str:
    return f"one_shot_boot{i}"


def one_shot_rows() -> list[str]:
    """The family's one-shot rows, in step order (boot<i> are Budget Beam rows)."""
    return [*LABELS, *QUANTILES, *SIZES, *AT, *(one_shot_boot_name(i) for i in BOOTS)]


def at_grid(default, start: int) -> tuple:
    """The default grid from `start` on (`start` must be one of its sizes)."""
    if start not in default:
        raise ValueError(f"{start} is not a checkpoint of the grid {default}")
    return tuple(g for g in default if g >= start)


def _first(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First True per row (0 where none) and whether there is one."""
    return mask.argmax(1), mask.any(1)


def final_stage(traces: Traces) -> np.ndarray:
    """First checkpoint whose recall equals the recall at the last checkpoint.

    Recall never falls as the list grows (a closer node that enters the top k
    is itself a true neighbour), so this is the first checkpoint at or above it;
    `>=` makes that hold for float ties too."""
    return _first(traces.recall >= traces.recall[:, -1:])[0]


def oracle_price(traces: Traces, level: float) -> tuple[float, float, bool]:
    """The highest price of diagnose's oracle grid whose mean recall over `traces`
    reaches `level` (as `Sweep.first_reaching`), its mean recall, and whether one
    reaches it (else price 0, the most thorough)."""
    ndist, rows, mean = traces.ndist, np.arange(len(traces)), float("nan")
    for price in dg.ORACLE_PRICES:
        stop = (traces.recall - price * ndist).argmax(1)  # the rule of oracle_stops
        mean = float(traces.recall[rows, stop].astype(np.float64).mean())
        if mean >= level - 1e-12:
            return float(price), mean, True
    return float(dg.ORACLE_PRICES[-1]), mean, False


def label_values(traces: Traces, grid, label: str | None) -> tuple[np.ndarray, dict]:
    """log2 of the list size each training query is labelled with, and facts."""
    grid = np.asarray(grid)
    recall = traces.recall
    perfect_at, perfect = _first(recall >= np.float32(1.0))
    facts: dict = {"label": label or "default"}
    if label is None:
        y = needed_log2_list(traces, list(grid))
        facts["label_censored_share"] = float(1 - perfect.mean())
    elif label == "label_cens1024":
        y = np.log2(np.where(perfect, grid[perfect_at], grid[-1]))
        facts["label_censored_share"] = float(1 - perfect.mean())
    elif label == "label_final":
        y = np.log2(grid[final_stage(traces)])
        facts["label_censored_share"] = 0.0
    elif label == "label_r90":
        at, hit = _first(recall >= np.float32(R90))
        y = np.log2(grid[np.where(hit, at, final_stage(traces))])
        facts["label_fallback_share"] = float(1 - hit.mean())
        facts["label_censored_share"] = 0.0
    elif label in ORACLE_LEVEL:
        price, mean, reached = oracle_price(traces, ORACLE_LEVEL[label])
        y = np.log2(grid[oracle_stops(traces, price, "ndist")])
        facts.update(label_oracle_level=ORACLE_LEVEL[label], label_oracle_price=price,
                     label_oracle_train_recall=mean, label_oracle_reached=reached,
                     label_censored_share=0.0)
    else:
        raise ValueError(f"unknown label {label!r}")
    y = np.asarray(y, np.float64)
    facts.update(label_rule=LABELS.get(label, "first checkpoint with perfect recall, twice "
                                       "the last list size where none (model/train.py)"),
                 label_mean_log2=float(y.mean()), label_median_log2=float(np.median(y)))
    return y, facts


def fit_need(backend: str, train: Traces, grid, label: str | None, params: dict):
    """The need model on the first checkpoint's features of `train` (that grid's)."""
    y, facts = label_values(train, grid, label)
    forest = fit_forest(train.feats[:, 0], y, backend, **params)
    facts.update(need_loss=params.get("loss", "squared_error"),
                 need_quantile=params.get("quantile"), predicts_at_list=int(grid[0]))
    return forest, facts


def boot_part(train: Traces, seed: int) -> tuple[Traces, dict]:
    """A bootstrap resample of the training queries: BOOT_DRAWS draws with
    replacement from NumPy's default generator seeded with `seed`."""
    pick = np.random.default_rng(seed).integers(0, len(train), BOOT_DRAWS)
    return train.subset(pick), {"boot_seed": seed, "boot_draws": BOOT_DRAWS,
                                "boot_distinct_queries": int(len(np.unique(pick))),
                                "train_queries": int(len(train))}
