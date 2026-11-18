"""Task IMP-B: new inputs for the gain model, rows of the `ablate` step (family "signal").

The forest's input layout and the C++ policy stay as they are. A signal row
writes its new values into the seven columns of the `change` feature group
(in the group's order; the columns it does not use are 0), refits the gain
model with v1's settings and scores through the C++ policy, as the feature
rows do. With no values (all seven columns 0) the row is the committed
no_change row, which the step checks. Values come from the traces already
cached (features, top-k ids and distances), the cached or out-of-fold need
model, the graph's bottom-layer out-rows (`ablate_cohesion.py`) and, for task
IMP-C2's frontier_plus, a separate C++ trace of the results and pile
(`ablate_frontier.py`). Training queries and half A only.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import _core
from ..model.gbdt import fit_forest
from ..model.train import needed_log2_list
from ..traces import Traces
from . import ablate_cohesion as CO
from . import ablate_frontier as FX

FAMILY = "signal"
ZERO = "signal_zero"   # all seven columns 0: must be the committed no_change row
CHANGE = ("dk_drop", "d1_drop", "overlap_prev", "stable", "overlap_first", "since_change",
          "stage_inserts")
MEMORY = ("worst_over_dk", "frontier_close", "d1", "dk", "d_mid", "dk_over_d1")
NEED_FOLDS, NEED_FOLD_SEED = 5, 0
SIGNALS = {
    "mem_first": [f"{f}@checkpoint0" for f in MEMORY],
    "need_feat": ["need_log2@checkpoint0"],
    "mem_need": [*(f"{f}@checkpoint0" for f in MEMORY), "need_log2@checkpoint0"],
    "profile": ["d(k-1)/dk", "d(k-2)/dk", "d3/dk", "best_new_rank", "new_in_ranks_1_5",
                "new_in_ranks_6_10", "checkpoints_since_rank1_changed"],
    "cohesion": list(CO.VALUES),
    "frontier_plus": list(FX.NAMES),
}
TEXT = {
    "mem_first": "the first checkpoint's worst_over_dk, frontier_close, d1, dk, d_mid and "
                 "dk_over_d1, held at every checkpoint",
    "need_feat": "the one-shot need model's predicted log2 need (out of fold on training "
                 "queries, the cached model on half A)",
    "mem_need": "mem_first's six values and need_feat's",
    "profile": "the top-k's distance profile and its turnover since the previous checkpoint",
    "cohesion": "graph edges among the top-k members (bottom-layer out-rows) and their "
                "in-degrees",
    "frontier_plus": "a wider frontier profile from the results and pile: scored nodes "
                     "outside the top-k within 5%, 20% and 50% of dk, pile entries within "
                     "10% and 50%, the list's distances at ranks min(2k, L) and min(4k, L) "
                     "over dk",
}
TWINS = ("profile", "cohesion", "frontier_plus")   # rows with one-shot twins


def column_map(signal: str) -> dict:
    """Which change column holds which new value ("0": unused)."""
    names = [] if signal == ZERO else SIGNALS[signal]
    if len(names) > len(CHANGE):
        raise ValueError(f"{signal} has {len(names)} values for {len(CHANGE)} columns")
    return {col: (names[i] if i < len(names) else "0") for i, col in enumerate(CHANGE)}


def change_columns() -> list[int]:
    names = list(_core.feature_names())
    return [names.index(c) for c in CHANGE]


def with_values(traces: Traces, values: np.ndarray) -> Traces:
    """`traces` with the change columns holding `values` (n, S, v), the rest 0."""
    feats = np.array(traces.feats, np.float32, copy=True)
    cols = change_columns()
    n, S = feats.shape[:2]
    if values.shape[:2] != (n, S) or values.shape[2] > len(cols):
        raise ValueError(f"values of shape {values.shape} do not fit {(n, S, len(cols))}")
    feats[:, :, cols] = 0
    feats[:, :, cols[:values.shape[2]]] = values.astype(np.float32)
    return dataclasses.replace(traces, feats=feats)


def held(per_query: np.ndarray, n_stages: int) -> np.ndarray:
    """(n, v) values held at every checkpoint: (n, S, v)."""
    return np.repeat(per_query[:, None, :], n_stages, axis=1)


def memory_values(traces: Traces) -> np.ndarray:
    names = list(_core.feature_names())
    first = traces.feats[:, 0, [names.index(f) for f in MEMORY]]
    return held(first, traces.feats.shape[1])


def oof_need(train: Traces, grid, backend: str, params: dict, fit=fit_forest):
    """Out-of-fold need predictions on the training queries: 5 folds of one permutation
    (seed 0); each fold is predicted by the need model (default label, the cached
    model's settings) fitted on the other four. Returns (predictions, fold of each)."""
    n = len(train)
    fold = np.empty(n, np.int64)
    fold[np.random.default_rng(NEED_FOLD_SEED).permutation(n)] = np.arange(n) % NEED_FOLDS
    x, y = train.feats[:, 0], needed_log2_list(train, grid)
    out = np.empty(n, np.float64)
    for f in range(NEED_FOLDS):
        held_out = fold == f
        forest = fit(x[~held_out], y[~held_out], backend, **params)
        out[held_out] = forest.predict(x[held_out])
    return out, fold


def profile_values(traces: Traces) -> np.ndarray:
    """(n, S, 7) from the top-k ids and distances at each checkpoint. A member is new at
    a checkpoint if it was not in the top-k at the previous one; at the first
    checkpoint every member is new (nothing came before) and the rank-1 count is 0."""
    ids, d = traces.ids, traces.dists.astype(np.float64)
    n, S, k = ids.shape
    if k < 3:
        raise ValueError(f"the profile row needs k >= 3 (d3/dk), not {k}")
    dk = np.maximum(d[:, :, k - 1], 1e-6)
    out = np.zeros((n, S, 7), np.float64)
    for j, col in enumerate((k - 2, k - 3, 2)):
        out[:, :, j] = d[:, :, col] / dk
    new = new_members(ids)
    has = new.any(2)
    out[:, :, 3] = np.where(has, new.argmax(2) + 1, 0)
    out[:, :, 4] = new[:, :, :5].sum(2)
    out[:, :, 5] = new[:, :, 5:10].sum(2)
    since = np.zeros((n, S), np.float64)
    for s in range(1, S):
        same = ids[:, s, 0] == ids[:, s - 1, 0]
        since[:, s] = np.where(same, since[:, s - 1] + 1, 0)
    out[:, :, 6] = since
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def new_members(ids: np.ndarray) -> np.ndarray:
    """(n, S, k): the member at that rank was not in the previous checkpoint's top-k
    (every valid member at the first checkpoint)."""
    new = ids >= 0
    before = (ids[:, 1:, :, None] == ids[:, :-1, None, :]).any(-1)
    new[:, 1:] &= ~before
    return new


@dataclasses.dataclass
class SignalSet:
    """One signal's (train, half A) traces with the values written, and facts."""
    train: Traces
    half_a: Traces
    facts: dict


def signal_set(ws, train: Traces, half_a: Traces, signal: str, grid) -> SignalSet:
    """Both query sets with `signal`'s values in the change columns."""
    facts = {"signal": signal, "signal_columns": column_map(signal)}
    if signal == ZERO:
        empty = lambda t: np.zeros((*t.feats.shape[:2], 0))  # noqa: E731
        vals = {"train": empty(train), "half_a": empty(half_a)}
    elif signal in ("mem_first", "need_feat", "mem_need"):
        vals = {"train": [], "half_a": []}
        if signal != "need_feat":
            vals = {"train": [memory_values(train)], "half_a": [memory_values(half_a)]}
        if signal != "mem_first":
            pred, fold = oof_need(train, grid, ws.config.backend, dict(ws.config.model))
            on_a = ws.models.need.predict(half_a.feats[:, 0]).astype(np.float64)
            vals["train"].append(held(pred[:, None], train.feats.shape[1]))
            vals["half_a"].append(held(on_a[:, None], half_a.feats.shape[1]))
            facts.update(need_feat_folds=NEED_FOLDS, need_feat_fold_seed=NEED_FOLD_SEED,
                         need_feat_train="out of fold", need_feat_half_a="cached need model",
                         need_feat_fold_sizes=np.bincount(fold).tolist())
        vals = {key: np.concatenate(v, axis=2) for key, v in vals.items()}
    elif signal == "profile":
        vals = {"train": profile_values(train), "half_a": profile_values(half_a)}
    elif signal == "cohesion":
        rows = CO.OutRows.of(ws.graph)
        (v_train, c_train), (v_a, c_a) = rows.values(train.ids), rows.values(half_a.ids)
        vals = {"train": v_train, "half_a": v_a}
        facts.update(id_comparisons_per_checkpoint_train=c_train,
                     id_comparisons_per_checkpoint_half_a=c_a, **rows.facts())
    elif signal == "frontier_plus":
        v_train, v_a, ext_facts = FX.ext_values(ws, train, half_a)
        vals = {"train": v_train, "half_a": v_a}
        facts.update(ext_facts)
    else:
        raise ValueError(f"unknown signal {signal!r}")
    return SignalSet(with_values(train, vals["train"]), with_values(half_a, vals["half_a"]),
                     facts)
