"""Task E8: the recall-floor rows, from two score arrays the C++ policies return.

A query may stop only at a checkpoint where v1's rule stops and the cached
recall model (the one recall_target uses) predicts at least the floor. Python
thresholds v1's scores and the recall model's and combines the two masks.
"""
from __future__ import annotations

import numpy as np

from .. import _core
from ..config import SearchConfig
from ..evaluate import Curve
from ..model import Models
from ..policies import BudgetBeam, RecallTarget, _first_true
from ..traces import Traces
from .variants import Row


def horizon_ratios(spec: BudgetBeam, traces: Traces) -> np.ndarray:
    """(H, n, S) v1's gain per unit of work at each horizon, each from a C++ policy
    asked about that horizon alone (the model calls count, not the decision)."""
    m = spec.models
    out = []
    for j, h in enumerate(spec.config.horizons):
        policy = _core.BudgetBeamPolicy(m.gain.core, [h],
                                        np.ascontiguousarray(m.work_mult[:, j:j + 1]), 1.0,
                                        False, 1.0, -1, m.gain_scale_free)
        out.append(_core.scores(policy, traces.feats, traces.work))
    return np.stack(out)


def floor_calls(ratios: np.ndarray, gain: np.ndarray, stop: np.ndarray, knob) -> np.ndarray:
    """Model calls per query of a floor row: at every checkpoint before the last up to
    its stop, v1's horizons until one is worth the price (all of them when none is),
    and one recall-model call wherever v1's rule says stop."""
    price = np.float32(knob)
    passing = ratios >= price                           # (H, n, S)
    first = np.where(passing.any(0), passing.argmax(0) + 1, ratios.shape[0])
    asked = (gain < price).astype(np.int64)             # the recall model is asked
    n_stages = gain.shape[1]
    upto = np.arange(n_stages)[None, :] <= np.minimum(stop, n_stages - 2)[:, None]
    return ((first + asked) * upto).sum(1)


def floor_row(a: Ablation, search: SearchConfig, models: Models, traces: Traces,
              facts: dict) -> Row:
    v1 = BudgetBeam(search, models)
    gain = _core.scores(v1.build(1.0), traces.feats, traces.work)
    recall = _core.scores(RecallTarget(search, models).build(1.0), traces.feats, traces.work)
    floor_ok = recall >= np.float32(a.floor)
    knobs = v1.ladder_knobs()
    stops = np.stack([_first_true((gain < np.float32(k)) & floor_ok) for k in knobs])
    rows = np.arange(len(traces))
    curve = Curve(traces.recall[rows, stops], {"ndist": traces.ndist[rows, stops]})
    ratios = horizon_ratios(v1, traces)
    calls = lambda i: float(floor_calls(ratios, gain, stops[i], knobs[i]).mean())  # noqa: E731
    facts.update(floor=a.floor, recall_model_nodes=models.recall.n_nodes,
                 gain_nodes=models.gain.n_nodes, cached_model=True)
    return Row(a.name, curve, calls, a.grid, facts, v1)
