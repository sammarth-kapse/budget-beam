"""Serving under load: a real multi-threaded server fed by an open-loop
arrival process, at several fractions of the fixed-ef server's capacity."""
from __future__ import annotations

import numpy as np

from ..records import write_record
from ..server import run_load
from .offline import calibrate_all
from .setup import Workspace


def run_loaded(ws: Workspace) -> list[dict]:
    cfg, load = ws.config, ws.config.load
    target, workers = load["target"], load["workers"]
    queries = ws.bundle.test[ws.half_b]
    traces_b = ws.test.subset(ws.half_b)
    knobs = calibrate_all(ws, target)
    specs = {n: s for n, s in ws.specs().items() if n in ("fixed", "budget_beam")}
    runs = {n: (s.schedule(knobs[n].knob), s.build(knobs[n].knob)) for n, s in specs.items()}

    # Capacity of the fixed-ef server: workers / mean service time at light load.
    probe = run_load(ws.graph, queries, *runs["fixed"], cfg.k, rate_per_s=200.0,
                     n_requests=2000, workers=1)
    capacity = workers / float(probe["service"].mean())

    variants = [(name, 0.0) for name in runs]
    if load.get("load_gain", 0.0) > 0:
        variants.append(("budget_beam", load["load_gain"]))  # with load control
    records = []
    for level in load["levels"]:
        for name, gain in variants:
            out = run_load(ws.graph, queries, *runs[name], cfg.k,
                           rate_per_s=level * capacity, n_requests=load["requests"],
                           workers=workers, load_gain=gain)
            warm = load["requests"] // 10  # drop the start-up transient
            lat = out["latency"][warm:] * 1e3
            served = out["query_index"][warm:]
            if name == "fixed":
                recall = specs[name].outcome(traces_b, knobs[name].knob).recall[served]
            else:
                recall = traces_b.recall[served, out["stop_stage"][warm:]]
            label = name + ("+load_control" if gain > 0 else "")
            record = dict(experiment=cfg.name, kind="loaded", target=target, policy=label,
                          load=level, workers=workers, requests=load["requests"],
                          rate_per_s=level * capacity, recall_mean=float(recall.mean()),
                          latency_ms_mean=float(lat.mean()),
                          latency_ms_p50=float(np.percentile(lat, 50)),
                          latency_ms_p99=float(np.percentile(lat, 99)))
            write_record(cfg.results_dir / "loaded", f"{level}_{label}", **record)
            records.append(record)
    return records
