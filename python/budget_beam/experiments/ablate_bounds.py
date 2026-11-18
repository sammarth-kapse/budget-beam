"""Task IMP-A: the `bound` and `price` rows of the `ablate` step, from v1's cached models.

bound (rules that see the future, labelled "bound" in every record): v1's scores
and price ladder, but a query also stops at the first checkpoint whose true
recall is 1 (bb_exact) or after which its recall never rises again (bb_done);
the stop is the earlier of the two. They are not policies: they say how much of
the gap is knowing that a query is finished.

price (no refit): a query's price is v1's times exp(a * (n - m)), n the cached
one-shot need model's prediction at the first checkpoint and m its median over
the training queries. The multiplier is the C++ policy's per-query price_scale.
Python thresholds v1's C++ scores against the scaled price, and the C++ replay
with that price_scale must stop at the same checkpoints.
"""
from __future__ import annotations

import numpy as np

from .. import _core
from ..config import SearchConfig
from ..evaluate import Curve
from ..model import Models
from ..policies import BudgetBeam, OneShot, _first_true
from ..traces import Traces
from .ablate_floor import horizon_ratios
from .variants import Row

BOUNDS = {"bb_exact": "exact", "bb_done": "done"}
BOUND_TEXT = {"exact": "its recall is 1",
              "done": "its recall never rises again up to the last checkpoint"}
PRICE_A = {"price_need_m50": -0.5, "price_need_p50": 0.5}
REPLAY_EVERY = 40  # ladder knobs between C++ replay checks of a price row (and the last)


def exact_stop(traces: Traces) -> np.ndarray:
    """First checkpoint whose tie-aware recall is 1 (the last when there is none)."""
    return _first_true(traces.recall >= np.float32(1.0))


def done_stop(traces: Traces) -> np.ndarray:
    """First checkpoint after which recall never rises up to the last checkpoint."""
    best_after = np.maximum.accumulate(traces.recall[:, ::-1], axis=1)[:, ::-1]
    return _first_true(traces.recall >= best_after)


def checkpoint_calls(ratios: np.ndarray, knob) -> np.ndarray:
    """(n, S) v1's model calls at each checkpoint: its horizons until one is worth
    the price, all of them where none is."""
    passing = ratios >= np.float32(knob)
    return np.where(passing.any(0), passing.argmax(0) + 1, ratios.shape[0])


def bound_calls(ratios: np.ndarray, stop: np.ndarray, bound: np.ndarray, knob) -> np.ndarray:
    """Model calls per query of a bound row: v1's at every checkpoint before the
    stop, and v1's at the stop only where v1's rule made it (the bound is checked
    first and needs no model). No call at the last checkpoint."""
    at = checkpoint_calls(ratios, knob)
    n_stages = at.shape[1]
    before = (np.arange(n_stages)[None, :] < stop[:, None]) * at
    rows = np.arange(len(stop))
    own = (stop < bound) & (stop < n_stages - 1)
    return before.sum(1) + np.where(own, at[rows, stop], 0)


def bound_row(a, search: SearchConfig, models: Models, traces: Traces, facts: dict) -> Row:
    v1 = BudgetBeam(search, models)
    knobs = v1.ladder_knobs()
    bound = exact_stop(traces) if a.bound == "exact" else done_stop(traces)
    v1_stops = np.stack([v1.stops(traces, k) for k in knobs])
    stops = np.minimum(v1_stops, bound[None, :])
    rows = np.arange(len(traces))
    curve = Curve(traces.recall[rows, stops], {"ndist": traces.ndist[rows, stops]})
    ratios = horizon_ratios(v1, traces)
    calls = lambda i: float(bound_calls(ratios, stops[i], bound, knobs[i]).mean())  # noqa: E731
    facts.update(bound=True, sees_future=True, bound_rule=a.bound,
                 gain_nodes=models.gain.n_nodes, cached_model=True)
    return Row(a.name, curve, calls, a.grid, facts, v1)


def need_at_first(models: Models, search: SearchConfig, traces: Traces) -> np.ndarray:
    """The cached need model's prediction at the first checkpoint, from the C++
    one-shot policy's score (log2 of the list size it predicts a query needs)."""
    policy = OneShot(search, models).build(0.0)
    return _core.scores(policy, traces.feats, traces.work)[:, 0]


def price_scale(models: Models, search: SearchConfig, train: Traces, traces: Traces,
                a: float) -> tuple[np.ndarray, float]:
    """Per-query multipliers exp(a * (n - m)) as float32, and m (training median)."""
    m = float(np.median(need_at_first(models, search, train).astype(np.float64)))
    n = need_at_first(models, search, traces).astype(np.float64)
    return np.exp(a * (n - m)).astype(np.float32), m


def priced_stops(v1: BudgetBeam, traces: Traces, knob, scale: np.ndarray) -> np.ndarray:
    """Stops of v1 with per-query price scales: its C++ scores below the price that
    the C++ policy uses (stage price times price_scale, in float32)."""
    price = (np.float32(knob) * v1._scale)[None, :] * scale[:, None]
    return _first_true(v1._scores(traces, lambda: v1.build(1.0)) < price)


def price_row(a, search: SearchConfig, models: Models, train: Traces, traces: Traces,
              facts: dict) -> Row:
    v1 = BudgetBeam(search, models)
    knobs = v1.ladder_knobs()
    scale, median = price_scale(models, search, train, traces, a.price_a)
    stops = np.stack([priced_stops(v1, traces, k, scale) for k in knobs])
    checked = sorted({*range(0, len(knobs), REPLAY_EVERY), len(knobs) - 1})
    for i in checked:
        live = _core.replay(v1.build(knobs[i]), traces.feats, traces.work, price_scale=scale)
        if not np.array_equal(live, stops[i]):
            raise ValueError(f"{a.name}: the C++ replay with price_scale stops elsewhere "
                             f"at price {knobs[i]}")
    rows = np.arange(len(traces))
    curve = Curve(traces.recall[rows, stops], {"ndist": traces.ndist[rows, stops]})
    calls = lambda i: float(_core.model_calls(  # noqa: E731
        v1.build(knobs[i]), traces.feats, traces.work, price_scale=scale).mean())
    p10, p50, p90 = np.percentile(scale.astype(np.float64), [10, 50, 90])
    facts.update(price_a=a.price_a, need_median_train=median,
                 need_model_nodes=models.need.n_nodes, price_scale_p10=float(p10),
                 price_scale_p50=float(p50), price_scale_p90=float(p90),
                 replay_checked_knobs=len(checked), gain_nodes=models.gain.n_nodes,
                 cached_model=True)
    return Row(a.name, curve, calls, a.grid, facts, v1)
