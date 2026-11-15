"""Offline comparison: calibrate every policy on half A, score it on half B.

Work is counted (distance computations, expansions and model calls), not
timed. This is the fast experiment for comparing stopping rules and running
ablations. Two oracle rows bound the work: one priced in distances
(`oracle`), one in expansions (`oracle_expansions`), each the cheapest
allocation on B that reaches the target in its own unit.
"""
from __future__ import annotations

import numpy as np

from ..calibrate import Calibration, calibrate
from ..evaluate import paired_ratio_ci, summarize
from ..policies import ORACLES, oracle_outcome
from .setup import Workspace

MATCH_TOLERANCE = 0.005  # recall must be this close to fixed ef to call it matched


def calibrate_all(ws: Workspace, target: float) -> dict[str, Calibration]:
    traces_a = ws.test.subset(ws.half_a)
    return {name: calibrate(spec, traces_a, target) for name, spec in ws.specs().items()}


ORACLE_PRICES = {"ndist": np.logspace(-2, -8, 240), "nexp": np.logspace(0, -7, 280)}


def _oracle_summary(traces_b, target: float, unit: str = "ndist") -> dict:
    """Cheapest oracle allocation on B, priced in `unit`, that reaches the target
    (a lower bound)."""
    for price in ORACLE_PRICES[unit]:
        outcome = oracle_outcome(traces_b, price, unit)
        if outcome.recall.mean() >= target:
            break
    return summarize(outcome, target)


def run_offline(ws: Workspace) -> list[dict]:
    cfg, traces_b = ws.config, ws.test.subset(ws.half_b)
    records = []
    for target in cfg.targets:
        knobs = calibrate_all(ws, target)
        outcomes = {name: spec.outcome(traces_b, knobs[name].knob)
                    for name, spec in ws.specs().items()}
        fixed = outcomes["fixed"]
        for name, spec in ws.specs().items():
            cal, out = knobs[name], outcomes[name]
            gap = float(out.recall.mean() - fixed.recall.mean())
            record = dict(experiment=cfg.name, kind="offline", target=target, policy=name,
                          knob=spec.describe(cal.knob), margin=cal.margin,
                          target_reachable=cal.reachable, n_queries=len(traces_b),
                          recall_gap_vs_fixed=gap, matched=abs(gap) <= MATCH_TOLERANCE,
                          dist_speedup_vs_fixed=paired_ratio_ci(fixed.ndist, out.ndist),
                          exp_speedup_vs_fixed=paired_ratio_ci(fixed.nexp, out.nexp),
                          model_calls_mean=float(spec.model_calls(traces_b, cal.knob).mean()),
                          **summarize(out, target))
            ws.record(cfg.results_dir / "offline", f"{target}_{name}", **record)
            records.append(record)
        for name, unit in ORACLES.items():
            oracle = dict(experiment=cfg.name, kind="offline", target=target, policy=name,
                          priced_in=unit, **_oracle_summary(traces_b, target, unit))
            ws.record(cfg.results_dir / "offline", f"{target}_{name}", **oracle)
            records.append(oracle)
    return records
