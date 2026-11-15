"""Serving under load: a real multi-threaded server fed by an open-loop
arrival process, at several fractions of the fixed-ef server's capacity.

Each (load level, policy) runs for a fixed duration and is repeated over
several seeds; the table reports the median across seeds and the spread of
p99, so a noisy machine shows up as a wide spread instead of a wrong number.

Equal recall. Fixed ef is calibrated on half A. Budget Beam starts from its
own knob calibrated on half A, and its price is then lowered (never raised)
until its recall on the very requests served at every load level and seed is
at least fixed ef's on the same requests. The seed fixes which queries a run
serves, and without load control a query's stop does not depend on load, so
this is known before the runs. The load-control row starts from the same
knob and gives up recall under load by design; its gap is reported.
"""
from __future__ import annotations

import numpy as np

from .. import _core
from ..calibrate import calibrate
from ..policies import BudgetBeam, FixedEf
from ..server import request_plan, run_load
from .setup import Workspace


class RecallMismatch(RuntimeError):
    """Budget Beam served at lower recall than fixed ef at some load level."""


def _requests(rate: float, seconds: float) -> int:
    return int(rate * seconds)


def _one_run(ws, run, rate, seconds, workers, seed, gain) -> dict:
    n = _requests(rate, seconds)
    out = run_load(ws.graph, ws.bundle.test[ws.half_b], *run, ws.config.k,
                   rate_per_s=rate, n_requests=n, workers=workers, seed=seed,
                   load_gain=gain)
    warm = n // 10  # drop the start-up transient
    return {key: out[key][warm:] for key in ("latency", "service", "stop_stage", "query_index")}


def _served(n_queries: int, rate: float, seconds: float, seed: int) -> np.ndarray:
    """The queries a run will serve and report (after the start-up transient)."""
    n = _requests(rate, seconds)
    return request_plan(n_queries, n, seed)[n // 10:]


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


def matched_knob(spec: BudgetBeam, traces_b, start, fixed_hits: np.ndarray,
                 plans: list[np.ndarray]):
    """The cheapest knob, from `start` towards more thorough ones, whose hits
    (recall x k, so the comparison is exact) are at least fixed ef's on every plan."""
    knobs, k = spec.knobs(), traces_b.ids.shape[-1]
    rows = np.arange(len(traces_b))
    for knob in knobs[int(np.flatnonzero(knobs == start)[0]):]:
        hits = np.rint(traces_b.recall[rows, spec.stops(traces_b, knob)] * k)
        if all(hits[p].sum() >= fixed_hits[p].sum() for p in plans):
            return knob
    raise RecallMismatch("no Budget Beam knob reaches fixed ef's recall on the served requests")


def run_loaded(ws: Workspace) -> list[dict]:
    cfg, load = ws.config, ws.config.load
    target, workers = load["target"], load["workers"]
    traces_a, traces_b = ws.test.subset(ws.half_a), ws.test.subset(ws.half_b)
    specs = {"fixed": FixedEf(cfg.search),
             "budget_beam": BudgetBeam(cfg.search, ws.models, **cfg.budget_beam)}
    calibrated = {n: calibrate(s, traces_a, target).knob for n, s in specs.items()}
    fixed_knob = calibrated["fixed"]
    fixed_run = (specs["fixed"].schedule(fixed_knob), specs["fixed"].build(fixed_knob))
    fixed_recall = specs["fixed"].outcome(traces_b, fixed_knob).recall
    capacity = _saturated_throughput(ws, fixed_run, workers)

    plans = [_served(len(ws.half_b), level * capacity, load["seconds"], seed)
             for level in load["levels"] for seed in range(load["seeds"])]
    k = traces_b.ids.shape[-1]
    bb_spec = specs["budget_beam"]
    start = bb_spec.knobs()[np.argmin(np.abs(bb_spec.knobs() - calibrated["budget_beam"]))]
    bb_knob = matched_knob(bb_spec, traces_b, start, np.rint(fixed_recall * k), plans)
    knobs = {"fixed": fixed_knob, "budget_beam": bb_knob}
    runs = {"fixed": fixed_run, "budget_beam": (bb_spec.schedule(bb_knob), bb_spec.build(bb_knob))}
    knob_info = {"fixed": {"knob": float(fixed_knob), "knob_source": "half A"},
                 "budget_beam": {"knob": float(bb_knob),
                                 "knob_calibrated_on_a": float(calibrated["budget_beam"]),
                                 "knob_source": "half A" if bb_knob == start else
                                 "half A, price lowered to match fixed ef's recall on the "
                                 "served requests"}}

    variants = [("fixed", "fixed", 0.0), ("budget_beam", "budget_beam", 0.0)]
    if load.get("load_gain", 0.0) > 0:
        variants.append(("budget_beam+load_control", "budget_beam", load["load_gain"]))
    records = []
    for level in load["levels"]:
        level_records = {}
        for label, name, gain in variants:
            seeds = [_one_run(ws, runs[name], level * capacity, load["seconds"], workers,
                              seed, gain) for seed in range(load["seeds"])]
            recall = np.concatenate([
                fixed_recall[r["query_index"]] if name == "fixed"
                else traces_b.recall[r["query_index"], r["stop_stage"]] for r in seeds])
            fixed_served = np.concatenate([fixed_recall[r["query_index"]] for r in seeds])
            p99 = [float(np.percentile(r["latency"], 99) * 1e3) for r in seeds]
            record = dict(
                experiment=cfg.name, kind="loaded", target=target, policy=label, load=level,
                workers=workers, seconds=load["seconds"], seeds=load["seeds"],
                rate_per_s=level * capacity, fixed_capacity_per_s=capacity,
                load_gain=gain, **knob_info[name], recall_mean=float(recall.mean()),
                recall_gap_vs_fixed=float(recall.mean() - fixed_served.mean()),
                service_ms_mean=float(np.median([r["service"].mean() * 1e3 for r in seeds])),
                latency_ms_mean=float(np.median([r["latency"].mean() * 1e3 for r in seeds])),
                latency_ms_p50=float(np.median([np.percentile(r["latency"], 50) * 1e3
                                                for r in seeds])),
                latency_ms_p99=float(np.median(p99)), p99_spread=f"{min(p99):.3g}-{max(p99):.3g}")
            ws.record(cfg.results_dir / "loaded", f"{level}_{label}", **record)
            records.append(record)
            level_records[label] = record
        if level_records["budget_beam"]["recall_gap_vs_fixed"] < -1e-9:
            raise RecallMismatch(f"at load {level} Budget Beam served recall "
                                 f"{level_records['budget_beam']['recall_mean']:.5f} below "
                                 f"fixed ef's {level_records['fixed']['recall_mean']:.5f}")
    return records
