"""Timed comparison on the live loop: the search really pauses, builds
features, calls the model and decides, all inside the stopwatch.

Every policy runs at its knob calibrated on half A; the graph libraries' own
searches run at fixed ef's list size, in the same passes. A reference on its
own graph (Faiss HNSW) reaches another recall at that list size; its record
shows the gap, and the pareto step compares it at equal recall.
"""
from __future__ import annotations

import numpy as np

from ..evaluate import (Resamples, paired_time_ci, pass_spread, recall_shares,
                        time_ratio_per_pass)
from ..timing import KernelRun, ReferenceRun, time_runs
from .offline import calibrate_all
from .setup import Workspace

TIMING_NOTE = {True: "per query, fastest of the passes",
               False: "whole pass, fastest of the passes, divided by queries"}


def time_summary(r: dict) -> dict:
    """Time columns of one timed run (per-query statistics only if timed per query)."""
    out = {"svc_ms_mean": r["svc_s"] * 1e3,
           "svc_ms_pass_means": [float(m * 1e3) for m in r["pass_means"]],
           "svc_ms_pass_spread": pass_spread(r["pass_means"]),
           "timing": TIMING_NOTE[r["seconds"] is not None]}
    if r["seconds"] is not None:
        ms = r["seconds"] * 1e3
        out.update(svc_ms_p50=float(np.percentile(ms, 50)),
                   svc_ms_p99=float(np.percentile(ms, 99)))
    return out


def _summary(r: dict, target: float) -> dict:
    return {"recall_mean": float(r["recall"].mean()),
            "recall_p5": float(np.percentile(r["recall"], 5)),
            **recall_shares(r["recall"], target), **time_summary(r),
            "dist_mean": float(r["ndist"].mean()), "expansions_mean": float(r["nexp"].mean()),
            "checks_mean": float(r["n_checks"].mean())}


def run_timed(ws: Workspace) -> list[dict]:
    cfg = ws.config
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_b = ws.test.subset(picked)
    references = ws.references()
    rs = Resamples(len(picked), cfg.timing["reps"], n_boot=2000)
    folder = cfg.results_dir / "timed"
    records = []
    for target in cfg.targets:
        knobs = calibrate_all(ws, target)
        specs = ws.specs()
        runs = {name: KernelRun(spec.schedule(knobs[name].knob), spec.build(knobs[name].knob))
                for name, spec in specs.items()}
        ef = int(knobs["fixed"].knob)
        runs.update({ref.name: ReferenceRun(ref, ef) for ref in references})
        timed = time_runs(ws.graph, queries, kth, runs, cfg.k, cfg.timing["reps"])
        fixed = timed["fixed"]

        for name, spec in specs.items():
            r = timed[name]
            # The live loop must stop exactly where the offline replay said.
            matches = bool(np.array_equal(r["final_list"],
                                          spec.stop_lists(traces_b, knobs[name].knob)))
            record = dict(experiment=cfg.name, kind="timed", target=target, policy=name,
                          knob=spec.describe(knobs[name].knob),
                          margin=knobs[name].margin, n_queries=len(picked),
                          n_passes=cfg.timing["reps"], live_matches_replay=matches,
                          recall_gap_vs_fixed=float(r["recall"].mean() - fixed["recall"].mean()),
                          time_speedup_vs_fixed=paired_time_ci(fixed, r, rs),
                          time_speedup_vs_fixed_per_pass=time_ratio_per_pass(fixed, r),
                          **_summary(r, target))
            ws.record(folder, f"{target}_{name}", **record)
            records.append(record)

        for ref in references:
            r = timed[ref.name]
            record = dict(experiment=cfg.name, kind="timed", target=target, policy=ref.name,
                          knob=ef, n_queries=len(picked), n_passes=cfg.timing["reps"],
                          recall_mean=float(r["recall"].mean()),
                          recall_gap_vs_fixed=float(r["recall"].mean() - fixed["recall"].mean()),
                          **recall_shares(r["recall"], target), **time_summary(r),
                          time_speedup_vs_fixed=paired_time_ci(fixed, r, rs),
                          time_speedup_vs_fixed_per_pass=time_ratio_per_pass(fixed, r),
                          dist_mean=r.get("dist_mean"))
            ws.record(folder, f"{target}_{ref.name}", **record)
            records.append(record)
    return records
