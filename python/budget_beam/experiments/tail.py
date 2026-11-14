"""Budget Beam variants compared on the live loop, each calibrated to the
same recall target, so any variant that saves in one place must pay elsewhere.

tail: tail controls (list-size cap, rising price).
jump: one checkpoint at a time vs jumping straight to the best look-ahead.
"""
from __future__ import annotations

import numpy as np

from ..calibrate import calibrate
from ..evaluate import paired_ratio_ci, recall_shares
from ..policies import BudgetBeam, FixedEf
from ..records import write_record
from ..timing import time_policies
from .setup import Workspace

TAIL_VARIANTS = {
    "budget_beam": {},
    "cap512": {"max_list": 512},
    "cap256": {"max_list": 256},
    "grow1.15": {"price_growth": 1.15},
    "grow1.3": {"price_growth": 1.3},
    "grow1.5": {"price_growth": 1.5},
    "grow1.3+cap512": {"price_growth": 1.3, "max_list": 512},
}

JUMP_VARIANTS = {
    "step": {},
    "jump": {"jump": True},
    "step+cap256": {"max_list": 256},
    "jump+cap256": {"jump": True, "max_list": 256},
}


def _compare(ws: Workspace, variants: dict, kind: str) -> list[dict]:
    cfg = ws.config
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_a, traces_b = ws.test.subset(ws.half_a), ws.test.subset(picked)
    specs = {"fixed": FixedEf(cfg.search)}
    specs.update({name: BudgetBeam(cfg.search, ws.models, **kw)
                  for name, kw in variants.items()})
    records = []
    for target in cfg.targets:
        knobs = {name: calibrate(spec, traces_a, target) for name, spec in specs.items()}
        runs = {name: (spec.schedule(knobs[name].knob), spec.build(knobs[name].knob))
                for name, spec in specs.items()}
        timed = time_policies(ws.graph, queries, kth, runs, cfg.k, cfg.timing["reps"])
        fixed_ms = timed["fixed"]["seconds"] * 1e3
        for name, r in timed.items():
            ms = r["seconds"] * 1e3
            expected = specs[name].stops(traces_b, knobs[name].knob)
            record = dict(
                experiment=cfg.name, kind=kind, target=target, variant=name,
                knob=specs[name].describe(knobs[name].knob), reachable=knobs[name].reachable,
                recall_mean=float(r["recall"].mean()),
                recall_p5=float(np.percentile(r["recall"], 5)),
                **recall_shares(r["recall"], target),
                svc_ms_mean=float(ms.mean()), svc_ms_p99=float(np.percentile(ms, 99)),
                svc_ms_p999=float(np.percentile(ms, 99.9)),
                checks_mean=float(r["n_checks"].mean()),
                time_speedup_vs_fixed=paired_ratio_ci(fixed_ms, ms),
                p99_vs_fixed=float(np.percentile(ms, 99) / np.percentile(fixed_ms, 99)),
                live_matches_replay=name == "fixed" or bool((r["stop_stage"] == expected).all()))
            write_record(cfg.results_dir / kind, f"{target}_{name}", **record)
            records.append(record)
    return records


def run_tail(ws: Workspace) -> list[dict]:
    return _compare(ws, TAIL_VARIANTS, "tail")


def run_jump(ws: Workspace) -> list[dict]:
    return _compare(ws, JUMP_VARIANTS, "jump")
