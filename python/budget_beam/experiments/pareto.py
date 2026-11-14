"""Recall-versus-cost curves, and speedups at exactly equal recall.

The calibrated tables (`offline`, `timed`) answer "what does a frozen knob
deliver", and their recalls only match within a tolerance. Here every policy
runs at a ladder of knobs on the live loop and its cost is read off the curve
at exactly the target recall. Knobs are picked on half A; the curves are
measured on half B.
"""
from __future__ import annotations

import csv

import numpy as np

from ..evaluate import cost_at, speedup_at
from ..policies import PolicySpec, oracle_outcome
from ..records import write_record
from ..timing import time_policies
from ..traces import Traces
from .setup import Workspace

LADDER = np.linspace(0.90, 0.99, 13)  # recall levels on half A that pick the knobs
CSV_COLUMNS = ("policy", "knob", "recall_mean", "below_80", "svc_ms_mean", "svc_ms_p99",
               "dist_mean", "expansions_mean")


def knob_ladder(spec: PolicySpec, traces_a: Traces) -> list:
    """The cheapest knob reaching each ladder level on half A, without repeats."""
    knobs = spec.knobs()
    recall = np.array([spec.outcome(traces_a, knob).recall.mean() for knob in knobs])
    hits = [np.flatnonzero(recall >= level) for level in LADDER]
    return [knobs[i] for i in sorted({int(hit[0]) for hit in hits if len(hit)})]


def _stack(per_point) -> np.ndarray:
    """Per-query arrays of every curve point as one (points x queries) array."""
    return np.stack([np.asarray(values, np.float64) for values in per_point])


def _curve(results: list[dict]) -> dict:
    return {key: _stack(r[key] for r in results)
            for key in ("recall", "seconds", "ndist", "nexp")}


def _oracle_curve(traces_b: Traces) -> dict | None:
    """The oracle's curve in counted work (it cannot be timed)."""
    outcomes = [oracle_outcome(traces_b, price) for price in np.logspace(-2, -8, 120)]
    outcomes = [o for o in outcomes if 0.88 <= o.recall.mean() <= 0.995]
    if not outcomes:
        return None
    return {key: _stack(getattr(o, key) for o in outcomes)
            for key in ("recall", "ndist", "nexp")}


def _at_target(curve: dict, fixed: dict, target: float) -> dict:
    """Costs and speedups of one curve at exactly `target` mean recall."""
    recall = curve["recall"].mean(1)
    order = np.argsort(recall)
    below = (curve["recall"] < 0.8 - 1e-6).mean(1)
    spans = recall.min() <= target <= recall.max()
    out = {"dist_at_target": cost_at(recall, curve["ndist"].mean(1), target),
           "dist_speedup_vs_fixed": speedup_at(fixed, curve, target, "ndist"),
           "exp_speedup_vs_fixed": speedup_at(fixed, curve, target, "nexp"),
           "below_80_at_target": float(np.interp(target, recall[order], below[order]))
           if spans else None}
    if "seconds" in curve:
        out["ms_at_target"] = cost_at(recall, curve["seconds"].mean(1), target) * 1e3
        out["time_speedup_vs_fixed"] = speedup_at(fixed, curve, target, "seconds")
    return out


def measure_ladders(ws: Workspace):
    """Times every policy at each knob of its ladder on half B (live loop).

    Returns the picked query indices, {policy: ladder}, {policy: per-knob timed
    results} and {policy: live loop stopped where the replay said}. Shared by
    the pareto and disk steps.
    """
    cfg, specs = ws.config, ws.specs()
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_a, traces_b = ws.test.subset(ws.half_a), ws.test.subset(picked)

    ladders = {name: knob_ladder(spec, traces_a) for name, spec in specs.items()}
    runs = {(name, i): (specs[name].schedule(knob), specs[name].build(knob))
            for name, ladder in ladders.items() for i, knob in enumerate(ladder)}
    timed = time_policies(ws.graph, queries, kth, runs, cfg.k, cfg.timing["reps"])

    results, matches = {}, {}
    for name, ladder in ladders.items():
        results[name] = [timed[(name, i)] for i in range(len(ladder))]
        # The live loop must stop exactly where the offline replay said.
        matches[name] = name == "fixed" or all(
            bool((r["stop_stage"] == specs[name].stops(traces_b, knob)).all())
            for r, knob in zip(results[name], ladder))
    return picked, ladders, results, matches


def run_pareto(ws: Workspace) -> list[dict]:
    cfg, specs = ws.config, ws.specs()
    folder = cfg.results_dir / "pareto"
    picked, ladders, timed, matches = measure_ladders(ws)
    traces_b = ws.test.subset(picked)

    curves, rows = {}, []
    for name, ladder in ladders.items():
        results = timed[name]
        curves[name] = _curve(results)
        points = [dict(policy=name, knob=specs[name].describe(knob),
                       recall_mean=float(r["recall"].mean()),
                       below_80=float((r["recall"] < 0.8 - 1e-6).mean()),
                       svc_ms_mean=float(r["seconds"].mean() * 1e3),
                       svc_ms_p99=float(np.percentile(r["seconds"], 99) * 1e3),
                       dist_mean=float(r["ndist"].mean()),
                       expansions_mean=float(r["nexp"].mean()))
                  for r, knob in zip(results, ladder)]
        write_record(folder, f"curve_{name}", experiment=cfg.name, kind="pareto_curve",
                     policy=name, n_queries=len(picked), live_matches_replay=matches[name],
                     points=points)
        rows += points
    oracle = _oracle_curve(traces_b)
    if oracle is not None:
        curves["oracle"] = oracle

    with open(folder / "curves.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, CSV_COLUMNS)
        writer.writeheader()
        writer.writerows({key: f"{value:.6g}" if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)

    records = []
    for target in cfg.targets:
        for name, curve in curves.items():
            record = dict(experiment=cfg.name, kind="pareto", target=target, policy=name,
                          n_queries=len(picked), live_matches_replay=matches.get(name),
                          **_at_target(curve, curves["fixed"], target))
            write_record(folder, f"{target}_{name}", **record)
            records.append(record)
    return records
