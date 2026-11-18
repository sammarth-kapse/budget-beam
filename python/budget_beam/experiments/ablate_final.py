"""Task IMP-B: the `final` rows of the `ablate` step, p_final_w1 and p_final_w8.

A 30 x 15 forest on the 21 features, one row per (training query, checkpoint),
label 1 if the query's recall never rises after that checkpoint (bb_done's
rule), squared loss with weight 1 or 8 on the label-0 rows. It decides through
the recall-target policy path (`RecallTargetPolicy`: stop once the score
reaches the knob); the knob is swept over 1,201 quantiles of its scores on
half A at the checkpoints where a decision is made (all but the last).
"""
from __future__ import annotations

import numpy as np

from ..model import Models
from ..model.gbdt import FlatForest, fit_forest
from ..policies import RecallTarget
from ..traces import Traces
from .ablate_bounds import done_stop
from .variants import Row, _policy_row

FAMILY = "final"
WEIGHTS = {"p_final_w1": 1.0, "p_final_w8": 8.0}
SIZE = {"n_estimators": 30, "num_leaves": 15}
N_KNOBS = 1201


class FinalTarget(RecallTarget):
    """The recall-target rule on another forest, with knobs from its own scores."""
    name = "p_final"

    def __init__(self, config, models: Models, knobs: np.ndarray):
        super().__init__(config, models)
        self._knobs = np.asarray(knobs, np.float64)

    def knobs(self):
        return self._knobs

    def ladder_knobs(self):
        return self._knobs


def final_labels(traces: Traces) -> np.ndarray:
    """(n, S) 1 where recall never rises after the checkpoint, else 0."""
    stages = np.arange(traces.recall.shape[1])[None, :]
    return (stages >= done_stop(traces)[:, None]).astype(np.float64)


def fit_final(train: Traces, backend: str, params: dict, weight: float):
    y = final_labels(train).reshape(-1)
    w = np.where(y == 0, weight, 1.0)
    x = train.feats.reshape(-1, train.feats.shape[-1])
    forest = fit_forest(x, y, backend, sample_weight=w, **{**params, **SIZE})
    facts = {"final_rows": int(len(y)), "final_label_one_share": float(y.mean()),
             "final_weight_label0": float(weight), "final_label": "recall never rises after "
             "the checkpoint (bb_done's rule)", "final_loss": "squared_error"}
    return forest, facts


def score_knobs(spec: RecallTarget, traces: Traces) -> np.ndarray:
    """1,201 quantiles (0 to 1) of the C++ scores at every checkpoint but the last."""
    scores = spec._scores(traces, lambda: spec.build(1.0))[:, :-1].astype(np.float64)
    return np.quantile(scores, np.linspace(0, 1, N_KNOBS))


def final_row(name: str, search, models: Models, forest: FlatForest, traces: Traces,
              grid: str, facts: dict) -> Row:
    probe = RecallTarget(search, Models(models.gain, forest, models.need, models.work_mult))
    knobs = score_knobs(probe, traces)
    spec = FinalTarget(search, probe.models, knobs)
    facts.update(final_nodes=forest.n_nodes, knob_rule=f"{N_KNOBS} quantiles of the half-A "
                 "scores at every checkpoint but the last", knob_min=float(knobs[0]),
                 knob_max=float(knobs[-1]), policy_path="RecallTargetPolicy",
                 cached_model=False)
    return _policy_row(name, spec, spec.ladder_knobs(), traces, grid, facts)
