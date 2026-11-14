"""Serving under load: a real multi-threaded server fed by an open-loop
arrival process, at several fractions of the fixed-ef server's capacity.

Each (load level, policy) runs for a fixed duration and is repeated over
several seeds; the table reports the median across seeds and the spread of
p99, so a noisy machine shows up as a wide spread instead of a wrong number.
"""
from __future__ import annotations

import numpy as np

from .. import _core
from ..calibrate import calibrate
from ..policies import BudgetBeam, FixedEf
from ..records import write_record
from ..server import run_load
from .setup import Workspace


def _one_run(ws, run, rate, seconds, workers, seed, gain) -> dict:
    n = int(rate * seconds)
    out = run_load(ws.graph, ws.bundle.test[ws.half_b], *run, ws.config.k,
                   rate_per_s=rate, n_requests=n, workers=workers, seed=seed,
                   load_gain=gain)
    warm = n // 10  # drop the start-up transient
    return {key: out[key][warm:] for key in ("latency", "service", "stop_stage", "query_index")}


def _saturated_throughput(ws, run, workers: int, n: int = 30000) -> float:
    """Requests per second the server completes when all workers are always busy.

    Measured with every request released at once, so it includes the slowdown
    from workers competing for memory, which a one-worker estimate misses.
    """
    queries = np.ascontiguousarray(ws.bundle.test[ws.half_b], np.float32)
    which = np.random.default_rng(99).integers(0, len(queries), n).astype(np.int32)
    out = _core.serve(ws.graph.core, queries, which, np.zeros(n), run[0], run[1],
                      ws.config.k, workers, 0.0)
    return n / float(out["latency"].max())


def run_loaded(ws: Workspace) -> list[dict]:
    cfg, load = ws.config, ws.config.load
    target, workers = load["target"], load["workers"]
    traces_a, traces_b = ws.test.subset(ws.half_a), ws.test.subset(ws.half_b)
    specs = {"fixed": FixedEf(cfg.search),
             "budget_beam": BudgetBeam(cfg.search, ws.models, **cfg.budget_beam)}
    knobs = {n: calibrate(s, traces_a, target).knob for n, s in specs.items()}
    runs = {n: (s.schedule(knobs[n]), s.build(knobs[n])) for n, s in specs.items()}
    fixed_recall = specs["fixed"].outcome(traces_b, knobs["fixed"]).recall

    capacity = _saturated_throughput(ws, runs["fixed"], workers)

    variants = [("fixed", "fixed", 0.0), ("budget_beam", "budget_beam", 0.0)]
    if load.get("load_gain", 0.0) > 0:
        variants.append(("budget_beam+load_control", "budget_beam", load["load_gain"]))
    records = []
    for level in load["levels"]:
        for label, name, gain in variants:
            seeds = [_one_run(ws, runs[name], level * capacity, load["seconds"], workers,
                              seed, gain) for seed in range(load["seeds"])]
            recall = np.concatenate([
                fixed_recall[r["query_index"]] if name == "fixed"
                else traces_b.recall[r["query_index"], r["stop_stage"]] for r in seeds])
            p99 = [float(np.percentile(r["latency"], 99) * 1e3) for r in seeds]
            record = dict(
                experiment=cfg.name, kind="loaded", target=target, policy=label, load=level,
                workers=workers, seconds=load["seconds"], seeds=load["seeds"],
                rate_per_s=level * capacity, fixed_capacity_per_s=capacity, recall_mean=float(recall.mean()),
                service_ms_mean=float(np.median([r["service"].mean() * 1e3 for r in seeds])),
                latency_ms_mean=float(np.median([r["latency"].mean() * 1e3 for r in seeds])),
                latency_ms_p50=float(np.median([np.percentile(r["latency"], 50) * 1e3
                                                for r in seeds])),
                latency_ms_p99=float(np.median(p99)), p99_spread=f"{min(p99):.3g}-{max(p99):.3g}")
            write_record(cfg.results_dir / "loaded", f"{level}_{label}", **record)
            records.append(record)
    return records
