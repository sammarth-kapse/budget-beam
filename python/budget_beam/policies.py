"""Stopping policies, each with one knob.

Every policy offers two views that must agree:
  outcome(traces, knob) - offline: recall and work of every traced query
  build(knob)           - online: the C++ policy the live search loop calls
and `stop_lists(traces, knob)`, the list size each query must end at, which
is what the live loop is checked against. Knob candidates are ordered from
cheapest to most thorough, so calibration is "take the first candidate that
reaches the recall target". `ladder_knobs` is a denser candidate set the
pareto step samples curves from.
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
    # Ladder points per side of each target in pareto and disk: the nearest
    # distinct recall levels on half B (`experiments/ladders.py`).
    side_points: int = 1

    def __init__(self, config: SearchConfig):
        self.config = config

    @abstractmethod
    def knobs(self) -> np.ndarray:
        """Candidate knob values, cheapest first."""

    def ladder_knobs(self) -> np.ndarray:
        """Candidates for the pareto ladder, cheapest first (denser where it helps)."""
        return self.knobs()

    @abstractmethod
    def build(self, knob):
        """The C++ policy (None for policies without checkpoints)."""

    @abstractmethod
    def outcome(self, traces: Traces, knob) -> Outcome:
        """Recall and work of every traced query under this knob."""

    @abstractmethod
    def stop_lists(self, traces: Traces, knob) -> np.ndarray:
        """List size each traced query ends at (the live loop must match it)."""

    def schedule(self, knob) -> list[int]:
        """List sizes the live search steps through."""
        return list(self.config.grid)

    def describe(self, knob) -> float:
        """The knob as it should appear in result records."""
        return float(knob)

    def model_calls(self, traces: Traces, knob) -> np.ndarray:
        """Forest evaluations per traced query under this knob, counted by the
        C++ policy along the path the live loop takes (`Policy::model_calls`)."""
        policy = self.build(knob)
        if policy is None:
            return np.zeros(len(traces), np.int32)
        return _core.model_calls(policy, traces.feats, traces.work)

    def _scores(self, traces: Traces, make_policy) -> np.ndarray:
        """Per-(query, stage) scores of the C++ policy `make_policy()` builds,
        computed once per trace set."""
        cache = traces.__dict__.setdefault("_score_cache", {})
        if self not in cache:  # keyed by the spec object, stored on the traces
            cache[self] = _core.scores(make_policy(), traces.feats, traces.work)
        return cache[self]


class StagedPolicy(PolicySpec):
    """A rule that stops at one of the grid's checkpoints."""

    @abstractmethod
    def stops(self, traces: Traces, knob) -> np.ndarray:
        """Stop stage of every traced query under this knob."""

    def outcome(self, traces, knob):
        rows, stops = np.arange(len(traces)), self.stops(traces, knob)
        return Outcome(traces.recall[rows, stops], traces.ndist[rows, stops],
                       traces.nexp[rows, stops])

    def stop_lists(self, traces, knob):
        return np.asarray(self.config.grid)[self.stops(traces, knob)]


class FixedEf(PolicySpec):
    """Baseline: one list size (ef) for every query.

    Knob = the list size. Calibration picks from a fine grid (`fixed_efs`,
    about 6% apart); the pareto ladder may use any integer ef, and holds two
    on each side of a target. Results come from the list curves of the test
    traces.
    """
    name = "fixed"
    side_points = 2

    def knobs(self):
        return np.asarray(self.config.fixed_efs)

    def ladder_knobs(self):
        return np.arange(self.config.k, self.config.grid[-1] + 1)

    def build(self, knob):
        return None

    def schedule(self, knob):
        return [int(knob)]

    def outcome(self, traces, knob):
        return Outcome(*traces.at_lists(np.full(len(traces), int(knob))))

    def stop_lists(self, traces, knob):
        return np.full(len(traces), int(knob))


class BudgetBeam(StagedPolicy):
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

    def ladder_knobs(self):
        # Price 0 never stops early (the predicted gain is clipped at 0), so
        # the curve reaches as far as the grid: every query ends at its end.
        return np.r_[np.logspace(-2, -7, 1200), 0.0]

    def build(self, knob):
        return _core.BudgetBeamPolicy(self.models.gain.core, list(self.config.horizons),
                                      self.models.work_mult, float(knob), self.jump,
                                      self.price_growth, self.max_stage,
                                      self.models.gain_scale_free)

    def stops(self, traces, knob):
        if self.jump:  # path-dependent: must be replayed step by step
            return _core.replay(self.build(knob), traces.feats, traces.work)
        price = np.float32(knob) * self._scale
        stop = self._scores(traces, lambda: self.build(1.0)) < price[None, :]
        if self.max_stage >= 0:
            stop[:, self.max_stage:] = True
        return _first_true(stop)


class RecallTarget(StagedPolicy):
    """DARTH-style: stop when predicted recall reaches a per-query target."""
    name = "recall_target"

    def __init__(self, config, models: Models):
        super().__init__(config)
        self.models = models

    def knobs(self):
        return np.linspace(0.5, 1.05, 221)

    def ladder_knobs(self):
        return np.linspace(0.5, 1.05, 881)

    def build(self, knob):
        return _core.RecallTargetPolicy(self.models.recall.core, float(knob))

    def stops(self, traces, knob):
        return _first_true(self._scores(traces, lambda: self.build(1.0)) >= np.float32(knob))


class _OneShotBase(PolicySpec):
    """Shared by both one-shot rules: one prediction of log2(needed list size)
    after the first stage; the knob is an offset added to it."""

    def __init__(self, config, models: Models, lists):
        super().__init__(config)
        self.models = models
        self._lists = np.asarray(lists, np.int64)
        self._log2_lists = np.log2(self._lists.astype(np.float32))

    def knobs(self):
        return np.arange(-3.0, 5.0, 0.02)

    def ladder_knobs(self):
        return np.arange(-3.0, 5.0, 0.005)

    def _policy(self, offset, plain: bool):
        return _core.OneShotPolicy(self.models.need.core, list(self._log2_lists),
                                   [int(x) for x in self._lists], float(offset), plain)

    def _choice(self, traces, knob) -> np.ndarray:
        """Index into the candidate lists, as the C++ policy picks it."""
        want = self._scores(traces, lambda: self.build(0.0))[:, 0] + np.float32(knob)
        return np.minimum(np.searchsorted(self._log2_lists, want, side="left"),
                          len(self._lists) - 1)


class OneShot(_OneShotBase):
    """LAET-style: one prediction after the first stage, then a plain search.

    The prediction picks any list size from the first grid size to the last;
    the search then finishes in one plain stage to that size, with no features,
    checkpoints or pile after the prediction. Its ladder, like fixed ef's,
    holds two knobs on each side of a target. `max_list` (tuned row
    one_shot_cap256) ends the candidate list sizes there instead of at the
    grid's last size.
    """
    name = "one_shot"
    side_points = 2

    def __init__(self, config, models: Models, max_list: int | None = None):
        self.max_list = config.grid[-1] if max_list is None else int(max_list)
        if not config.grid[0] <= self.max_list <= config.grid[-1]:
            raise ValueError(f"max_list {max_list} is outside the grid {config.grid}")
        super().__init__(config, models, np.arange(config.grid[0], self.max_list + 1))

    def build(self, knob):
        return self._policy(knob, plain=True)

    def schedule(self, knob):
        return [self.config.grid[0], self.max_list]

    def stop_lists(self, traces, knob):
        return self._lists[self._choice(traces, knob)]

    def outcome(self, traces, knob):
        return Outcome(*traces.at_lists(self.stop_lists(traces, knob)))


class OneShotStaged(_OneShotBase, StagedPolicy):
    """The first one-shot rule, kept for comparison: the prediction is rounded
    up to a checkpoint of the grid, and the search steps through every stage
    up to it, paying the staged search and features on the way."""
    name = "one_shot_staged"

    def __init__(self, config, models: Models):
        super().__init__(config, models, config.grid)

    def build(self, knob):
        return self._policy(knob, plain=False)

    def stops(self, traces, knob):
        return self._choice(traces, knob)


class Patience(StagedPolicy):
    """Stop after the top-k has been unchanged for `knob` checkpoints.

    A whole-number knob is the classic rule. The C++ score adds the share of
    the work done since the top-k last changed (below 1), so a fractional knob
    stops, among queries stable for the same number of checkpoints, those
    stable for the larger share of their work: the knob is as dense as the
    other rules' knobs.
    """
    name = "patience"

    def knobs(self):
        return np.arange(100, 100 * (self.config.n_stages - 1) + 1) / 100.0

    def build(self, knob):
        return _core.PatiencePolicy(float(knob))

    def stops(self, traces, knob):
        return _first_true(self._scores(traces, lambda: self.build(1.0)) >= np.float32(knob))


ORACLE_UNITS = ("ndist", "nexp")  # what an oracle's price charges
# The oracle rows of every step: priced in distances, and in expansions (on a
# disk index the latter is also the cheapest allocation in reads).
ORACLES = {"oracle": "ndist", "oracle_expansions": "nexp"}


def oracle_outcome(traces: Traces, price: float, unit: str = "ndist") -> Outcome:
    """Best possible stop per query for a given price: max recall - price * work.

    Not a real policy (it sees the true recall); it bounds what any stopping
    rule on this schedule could achieve. `unit` is the work it is priced in:
    an oracle priced in distances is not the cheapest allocation in
    expansions (or SSD reads, which are expansions times a constant).
    """
    rows, stops = np.arange(len(traces)), oracle_stops(traces, price, unit)
    return Outcome(traces.recall[rows, stops], traces.ndist[rows, stops],
                   traces.nexp[rows, stops])


def oracle_stops(traces: Traces, price: float, unit: str = "ndist") -> np.ndarray:
    """The checkpoint `oracle_outcome` stops each query at."""
    if unit not in ORACLE_UNITS:
        raise ValueError(f"unit must be one of {ORACLE_UNITS}")
    work = traces.ndist if unit == "ndist" else traces.nexp
    return (traces.recall - price * work).argmax(1)
