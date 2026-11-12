"""Choosing each policy's knob without peeking at the reporting queries.

Queries are split into half A (calibration) and half B (reporting). Inside A:
  1. find the cheapest knob that hits the target on A1,
  2. measure how far it falls short on A2 (the margin),
  3. re-fit on all of A at target + margin.
The knob is then frozen and B is reported as it comes out.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .policies import PolicySpec
from .traces import Traces

AB_SEED = 7     # splits test queries into halves A and B
INNER_SEED = 11  # splits half A into A1 and A2


@dataclass
class Calibration:
    knob: float
    margin: float
    reachable: bool  # False if no knob reached the target on half A


def split_ab(n: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(AB_SEED).permutation(n)
    return perm[: n // 2], perm[n // 2:]


def cheapest_knob(spec: PolicySpec, traces: Traces, target: float):
    """First knob (cheapest first) whose mean recall reaches the target."""
    knobs = spec.knobs()
    for knob in knobs:
        if spec.outcome(traces, knob).recall.mean() >= target:
            return knob, True
    return knobs[-1], False


def calibrate(spec: PolicySpec, traces_a: Traces, target: float) -> Calibration:
    perm = np.random.default_rng(INNER_SEED).permutation(len(traces_a))
    a1 = traces_a.subset(perm[: len(perm) // 2])
    a2 = traces_a.subset(perm[len(perm) // 2:])
    knob1, _ = cheapest_knob(spec, a1, target)
    shortfall = target - float(spec.outcome(a2, knob1).recall.mean())
    margin = max(0.0, math.ceil(shortfall * 1000 - 1e-9) / 1000)
    knob, ok = cheapest_knob(spec, traces_a, target + margin)
    return Calibration(float(knob), margin, ok)
