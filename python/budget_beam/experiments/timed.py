"""Timed comparison on the live loop: the search really pauses, builds
features, calls the model and decides, all inside the stopwatch.

Every policy runs at its knob calibrated on half A; the graph libraries' own
searches run at fixed ef's list size, in the same passes. A reference on its
own graph (Faiss HNSW) reaches another recall at that list size; its record
shows the gap, and the pareto step compares it at equal recall.

Overhead: after the timed passes, every kernel run gets one instrumented pass
(`timing.instrumented_pass`) that splits each query's time into features,
policy decisions (model calls included) and the rest, and counts model calls.
The timed passes do not run that code, so their times are unchanged; the
instrumented pass is slower by its own clocks, so the split is reported as
shares of its own total and its total is reported beside the timed mean.
"""
from __future__ import annotations

import numpy as np

from ..evaluate import (Resamples, latency_percentiles, paired_time_ci, pass_spread,
                        recall_percentiles, recall_shares, time_ratio_per_pass)
from ..timing import KernelRun, ReferenceRun, instrumented_pass, time_runs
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
        out.update(latency_percentiles(r["seconds"]))
    return out


def _summary(r: dict, target: float) -> dict:
    return {"recall_mean": float(r["recall"].mean()), **recall_percentiles(r["recall"]),
            **recall_shares(r["recall"], target), **time_summary(r),
            "dist_mean": float(r["ndist"].mean()), "expansions_mean": float(r["nexp"].mean()),
            "checks_mean": float(r["n_checks"].mean())}


def overhead(probe: dict, timed: dict, replay_calls: np.ndarray) -> dict:
    """Where an instrumented pass spent its time, and its model calls.

    `instrumented_matches_timed`: the instrumented pass stopped every query at
    the same list size, with the same work and policy calls, as the timed pass.
    `model_calls_match_replay`: its live count equals the offline count.
    """
    total = probe["seconds"].sum()
    feature, policy = probe["feature_s"].sum(), probe["policy_s"].sum()
    n = len(probe["seconds"])
    return {"model_calls_mean": float(probe["model_calls"].mean()),
            "model_calls_max": int(probe["model_calls"].max()),
            "instrumented_us_mean": float(total / n * 1e6),
            "features_us_mean": float(feature / n * 1e6),
            "policy_us_mean": float(policy / n * 1e6),
            "features_share": float(feature / total),
            "policy_share": float(policy / total),
            "instrumented_matches_timed": bool(
                np.array_equal(probe["final_list"], timed["final_list"])
                and np.array_equal(probe["ndist"], timed["ndist"])
                and np.array_equal(probe["n_checks"], timed["n_checks"])),
            "model_calls_match_replay": bool(np.array_equal(probe["model_calls"],
                                                            replay_calls))}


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
        probes = {name: instrumented_pass(ws.graph, queries, runs[name], cfg.k)
                  for name in specs}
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
                          **_summary(r, target),
                          **overhead(probes[name], r,
                                     spec.model_calls(traces_b, knobs[name].knob)))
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
