"""Timed comparison on the live loop: the search really pauses, builds
features, calls the model and decides, all inside the stopwatch."""
from __future__ import annotations

import numpy as np

from ..evaluate import paired_ratio_ci, recall_shares
from ..metrics import tie_aware_recall
from ..records import write_record
from ..timing import time_policies
from .offline import calibrate_all
from .setup import Workspace


def _summary(r: dict, target: float) -> dict:
    ms = r["seconds"] * 1e3
    return {"recall_mean": float(r["recall"].mean()),
            "recall_p5": float(np.percentile(r["recall"], 5)),
            **recall_shares(r["recall"], target),
            "svc_ms_mean": float(ms.mean()), "svc_ms_p50": float(np.percentile(ms, 50)),
            "svc_ms_p99": float(np.percentile(ms, 99)),
            "dist_mean": float(r["ndist"].mean()), "expansions_mean": float(r["nexp"].mean()),
            "checks_mean": float(r["n_checks"].mean())}


def _reference_record(ws: Workspace, reference, queries, kth, ef: int, target: float) -> dict:
    """The graph library's own search at the fixed baseline's list size."""
    cfg = ws.config
    out = reference.search(queries, cfg.k, ef, cfg.timing["reps"])
    recall = tie_aware_recall(out["dists"], kth)
    record = dict(experiment=cfg.name, kind="timed", target=target, policy=reference.name,
                  knob=ef, n_queries=len(queries), recall_mean=float(recall.mean()),
                  **recall_shares(recall, target), svc_ms_mean=out["svc_ms_mean"],
                  svc_ms_p99=out["svc_ms_p99"], timing=out["timing"])
    write_record(cfg.results_dir / "timed", f"{target}_{reference.name}", **record)
    return record


def run_timed(ws: Workspace) -> list[dict]:
    cfg = ws.config
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_b = ws.test.subset(picked)
    reference = ws.reference()  # None only for a graph kind without a library search
    records = []
    for target in cfg.targets:
        knobs = calibrate_all(ws, target)
        specs = ws.specs()
        runs = {name: (spec.schedule(knobs[name].knob), spec.build(knobs[name].knob))
                for name, spec in specs.items()}
        timed = time_policies(ws.graph, queries, kth, runs, cfg.k, cfg.timing["reps"])

        for name, r in timed.items():
            # The live loop must stop exactly where the offline replay said.
            expected = specs[name].stops(traces_b, knobs[name].knob)
            matches = name == "fixed" or bool((r["stop_stage"] == expected).all())
            speedup = paired_ratio_ci(timed["fixed"]["seconds"], r["seconds"])
            gap = float(r["recall"].mean() - timed["fixed"]["recall"].mean())
            record = dict(experiment=cfg.name, kind="timed", target=target, policy=name,
                          knob=specs[name].describe(knobs[name].knob),
                          margin=knobs[name].margin, n_queries=len(picked),
                          live_matches_replay=matches, recall_gap_vs_fixed=gap,
                          time_speedup_vs_fixed=speedup, **_summary(r, target))
            write_record(cfg.results_dir / "timed", f"{target}_{name}", **record)
            records.append(record)

        if reference is not None:
            ef = runs["fixed"][0][0]
            records.append(_reference_record(ws, reference, queries, kth, ef, target))
    return records
