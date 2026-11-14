"""Stopping policies, each with one knob.

Every policy offers two views that must agree:
  stops(traces, knob) - offline: where each traced query would stop
  build(knob)         - online: the C++ policy the live search loop calls
Knob candidates are ordered from cheapest to most thorough, so calibration is
"take the first candidate that reaches the recall target".
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from . import _core
from .config import SearchConfig
from .model import Models
from .traces import Traces


def _first_true(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row; the last column if there is none."""
    mask = mask.copy()
    mask[:, -1] = True
    return mask.argmax(1)


@dataclass
class Outcome:
    """Per-query result of running a policy with one knob value."""
    recall: np.ndarray
    ndist: np.ndarray
    nexp: np.ndarray


class PolicySpec(ABC):
    name: str

    def __init__(self, config: SearchConfig):
        self.config = config

    @abstractmethod
    def knobs(self) -> np.ndarray:
        """Candidate knob values, cheapest first."""

    @abstractmethod
    def stops(self, traces: Traces, knob) -> np.ndarray:
        """Stop stage of every traced query under this knob."""

    @abstractmethod
    def build(self, knob):
        """The C++ policy (None for policies without checkpoints)."""

    def schedule(self, knob) -> list[int]:
        """List sizes the live search steps through."""
        return list(self.config.grid)

    def outcome(self, traces: Traces, knob) -> Outcome:
        """Recall and work of every traced query at its stop stage."""
        rows, stops = np.arange(len(traces)), self.stops(traces, knob)
        return Outcome(traces.recall[rows, stops], traces.ndist[rows, stops],
                       traces.nexp[rows, stops])

    def describe(self, knob) -> float:
        """The knob as it should appear in result records."""
        return float(knob)

    def _scores(self, traces: Traces, policy) -> np.ndarray:
        """Per-(query, stage) policy scores, computed once per trace set."""
        cache = traces.__dict__.setdefault("_score_cache", {})
        if self not in cache:  # keyed by the spec object, stored on the traces
            cache[self] = _core.scores(policy, traces.feats, traces.work)
        return cache[self]


class FixedEf(PolicySpec):
    """Baseline: one list size for every query, tuned on a fine grid.

    Knob = index into config.fixed_efs. It has no checkpoints, so its results
    come from plain single-stage searches stored with the traces.
    """
    name = "fixed"

    def knobs(self):
        return np.arange(len(self.config.fixed_efs))

    def stops(self, traces, knob):
        return np.zeros(len(traces), np.int64)  # a single stage

    def build(self, knob):
        return None

    def schedule(self, knob):
        return [self.config.fixed_efs[int(knob)]]

    def outcome(self, traces, knob):
        work = traces.fixed_work[:, int(knob)].astype(np.float64)
        return Outcome(traces.fixed_recall[:, int(knob)], work[:, 0], work[:, 1])

    def describe(self, knob):
        return float(self.config.fixed_efs[int(knob)])


class BudgetBeam(PolicySpec):
    """Continue while predicted gain per unit of work is at least lambda.

    Tail controls (both off by default):
      price_growth - the price is multiplied by this at every checkpoint, so
                     long searches must keep earning more to continue
      max_list     - no query searches past this list size
    """
    name = "budget_beam"

    def __init__(self, config, models: Models, jump: bool = False,
                 price_growth: float = 1.0, max_list: int | None = None):
        super().__init__(config)
        self.models, self.jump, self.price_growth = models, jump, price_growth
        self.max_stage = -1 if max_list is None else config.grid.index(max_list)
        # float32 running product, exactly as the C++ policy computes it
        self._scale = np.cumprod(np.r_[1.0, np.full(config.n_stages - 1, price_growth)]
                                 .astype(np.float32), dtype=np.float32)

    def knobs(self):
        return np.logspace(-2, -7, 300)  # high price (cheap) to low price

    def build(self, knob):
        return _core.BudgetBeamPolicy(self.models.gain.core, list(self.config.horizons),
                                      self.models.work_mult, float(knob), self.jump,
                                      self.price_growth, self.max_stage)

    def stops(self, traces, knob):
        if self.jump:  # path-dependent: must be replayed step by step
            return _core.replay(self.build(knob), traces.feats, traces.work)
        price = np.float32(knob) * self._scale
        stop = self._scores(traces, self.build(1.0)) < price[None, :]
        if self.max_stage >= 0:
            stop[:, self.max_stage:] = True
        return _first_true(stop)


class RecallTarget(PolicySpec):
    """DARTH-style: stop when predicted recall reaches a per-query target."""
    name = "recall_target"

    def __init__(self, config, models: Models):
        super().__init__(config)
        self.models = models

    def knobs(self):
        return np.linspace(0.5, 1.05, 221)

    def build(self, knob):
        return _core.RecallTargetPolicy(self.models.recall.core, float(knob))

    def stops(self, traces, knob):
        return _first_true(self._scores(traces, self.build(1.0)) >= np.float32(knob))


class OneShot(PolicySpec):
    """LAET-style: predict the needed list size once, after the first stage."""
    name = "one_shot"

    def __init__(self, config, models: Models):
        super().__init__(config)
        self.models = models
        self._log2_grid = np.log2(np.asarray(config.grid, np.float32))

    def knobs(self):
        return np.arange(-3.0, 5.0, 0.02)

    def build(self, knob):
        return _core.OneShotPolicy(self.models.need.core, list(self._log2_grid),
                                   float(knob))

    def stops(self, traces, knob):
        want = self._scores(traces, self.build(0.0))[:, 0] + np.float32(knob)
        target = np.searchsorted(self._log2_grid, want, side="left")
        return np.minimum(target, self.config.n_stages - 1)


class Patience(PolicySpec):
    """Stop after the top-k has been unchanged for `knob` checkpoints."""
    name = "patience"

    def knobs(self):
        return np.arange(1, self.config.n_stages)

    def build(self, knob):
        return _core.PatiencePolicy(int(knob))

    def stops(self, traces, knob):
        return _first_true(self._scores(traces, self.build(1)) >= knob)


def oracle_outcome(traces: Traces, price: float) -> Outcome:
    """Best possible stop per query for a given price: max recall - price * work.

    Not a real policy (it sees the true recall); it bounds what any stopping
    rule on this schedule could achieve.
    """
    rows, stops = np.arange(len(traces)), (traces.recall - price * traces.ndist).argmax(1)
    return Outcome(traces.recall[rows, stops], traces.ndist[rows, stops],
                   traces.nexp[rows, stops])
