"""Recall-versus-cost curves, and speedups at exactly equal recall.

The calibrated tables (`offline`, `timed`) answer "what does a frozen knob
deliver", and their recalls only match within a tolerance. Here every policy
and library reference runs at a ladder of knobs on the live loop over half B
(`ladders.py`: how the ladders are placed, and the 0.3-point bracket check),
and its cost is read off the curve at exactly the target recall.

Speedups in time are against the fastest plain search at the target: fixed
ef or a library's own search, whichever costs least there. Counted work is
against fixed ef on the same graph. Intervals resample passes and queries.
Before timing, the step prints its number of ladder points and an estimate
of the time its passes take (`estimate.py`); after timing, it saves the
policies' per-query timings for the disk step (`saved_timings.py`).

Beside each at-target record the step writes (`views.py`):
- `vs_rule_<target>_<cost>`: Budget Beam against the cheapest other stopping
  rule there, paired, with "tie" when the interval holds 1;
- `tail_<target>_<metric>_<policy>`: costs at fixed ef's share of queries
  below 0.8 recall, or its 5th-percentile recall, at that target;
- the share of the oracle's saving each policy captures, against an oracle
  priced in distances (`oracle`) and one priced in expansions
  (`oracle_expansions`).
Distribution statistics at the target (recall percentiles, shares below 0.8
and below the target, latency percentiles, model calls) are read linearly
between the two curve points around it (at most 0.3 points away unless the
record says the knob cannot get closer).
"""
from __future__ import annotations

import csv

import numpy as np

from ..evaluate import (BRACKET_MAX, LATENCY_PERCENTILES, RECALL_PERCENTILES, Curve,
                        Resamples, at_target, bracket, bracket_ok, pass_spread, reach_share,
                        speedup_at, speedup_per_pass, value_at)
from ..policies import ORACLES, oracle_outcome
from ..traces import Traces
from ..views import TAIL_METRICS, best_rule, oracle_share, tail_record
from .estimate import print_plan
from .ladders import (bracket_fields, check_brackets, coarse_ladder, near_targets, outer_points,
                      plan_ladders, replay_matches, span, time_ladders)
from .saved_timings import save_timings
from .setup import Workspace

CSV_COLUMNS = ("policy", "knob", "recall_mean", "recall_p1", "recall_p5", "recall_p10",
               "below_80", "svc_ms_mean", "svc_ms_p50", "svc_ms_p95", "svc_ms_p99",
               "svc_ms_p999", "svc_ms_pass_spread", "dist_mean", "expansions_mean",
               "model_calls_mean")
# Oracle prices per unit of work: wide enough that the most expensive stops
# every query at the first checkpoint and the cheapest lets every query run on.
ORACLE_PRICES = {"ndist": np.logspace(-2, -8, 1200), "nexp": np.logspace(0, -7, 1400)}
VS_RULE_COSTS = ("seconds", "ndist", "nexp")
BELOW = 0.8 - 1e-6


def timed_curve(results: list[dict]) -> Curve:
    """Per-query measurements of one timed ladder."""
    stack = lambda key: np.stack([np.asarray(r[key], np.float64) for r in results])
    counts = {key: stack(key) for key in ("ndist", "nexp") if key in results[0]}
    if results[0]["pass_seconds"] is not None:
        return Curve(stack("recall"), counts, pass_seconds=stack("pass_seconds"))
    return Curve(stack("recall"), counts, pass_means=stack("pass_means"))


def oracle_curve(traces_b: Traces, targets, unit: str = "ndist", name: str = "oracle"):
    """The oracle's curve in counted work (it cannot be timed), its points, and
    the recall of every price (its candidates).

    It sees B's true recall, so its points are placed on B (coarse, near the
    targets and beyond the end targets) from a dense set of prices in `unit`.
    """
    prices = ORACLE_PRICES[unit]
    outcomes = [oracle_outcome(traces_b, price, unit) for price in prices]
    recall = np.array([o.recall.mean() for o in outcomes])
    picks = sorted(set(coarse_ladder(recall)) | set(near_targets(recall, targets)) |
                   set(outer_points(recall, targets)))
    if not picks:
        return None, [], None
    chosen = [outcomes[i] for i in picks]
    curve = Curve(np.stack([o.recall for o in chosen]),
                  {"ndist": np.stack([o.ndist for o in chosen]),
                   "nexp": np.stack([o.nexp for o in chosen])})
    points = [dict(policy=name, priced_in=unit, knob=float(prices[i]),
                   recall_mean=float(recall[i]), **_recall_stats(o.recall),
                   dist_mean=float(o.ndist.mean()), expansions_mean=float(o.nexp.mean()))
              for i, o in zip(picks, chosen)]
    return curve, points, recall


def _recall_stats(recall: np.ndarray) -> dict:
    out = {f"recall_p{q}": float(np.percentile(recall, q)) for q in RECALL_PERCENTILES}
    out["below_80"] = float((recall < BELOW).mean())
    return out


def point_rows(name: str, describe, ladder: list, results: list[dict],
               calls: list | None = None) -> list[dict]:
    """One row per ladder point. `calls` holds each point's per-query model calls."""
    rows = []
    for i, (knob, r) in enumerate(zip(ladder, results)):
        row = dict(policy=name, knob=describe(knob), recall_mean=float(r["recall"].mean()),
                   **_recall_stats(r["recall"]), svc_ms_mean=r["svc_s"] * 1e3,
                   svc_ms_pass_means=[float(m * 1e3) for m in r["pass_means"]],
                   svc_ms_pass_spread=pass_spread(r["pass_means"]))
        if r["seconds"] is not None:
            ms = r["seconds"] * 1e3
            row.update({f"svc_ms_{p}": float(np.percentile(ms, q))
                        for p, q in LATENCY_PERCENTILES.items()})
        if "ndist" in r:
            row.update(dist_mean=float(r["ndist"].mean()), expansions_mean=float(r["nexp"].mean()))
        elif r.get("dist_mean") is not None:
            row["dist_mean"] = float(r["dist_mean"])
        if calls is not None:
            row["model_calls_mean"] = float(np.mean(calls[i]))
        rows.append(row)
    return rows


DISTRIBUTION = tuple(f"recall_p{q}" for q in RECALL_PERCENTILES) + tuple(
    f"svc_ms_{p}" for p in LATENCY_PERCENTILES) + ("model_calls_mean",)


def distribution_at(curve: Curve, points: list[dict], target: float) -> dict:
    """Recall and latency distribution, and model calls, at exactly `target`."""
    means = curve.recall.mean(1)
    out = {"below_80_at_target": value_at(means, (curve.recall < BELOW).mean(1), target),
           "below_target_at_target": value_at(
               means, (curve.recall < target - 1e-6).mean(1), target)}
    for key in DISTRIBUTION:
        if points and all(key in p for p in points):
            out[f"{key}_at_target"] = value_at(means, [p[key] for p in points], target)
    return out


def fastest_plain(curves: dict, plain: list[str], target: float) -> str:
    """The plain search (fixed ef or a library's own) with the least time at `target`."""
    costs = {name: at_target(curves[name], target, "seconds") for name in plain}
    finite = {name: c for name, c in costs.items() if np.isfinite(c)}
    return min(finite, key=finite.get) if finite else "fixed"


def write_csv(path, rows: list[dict], columns) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: f"{value:.6g}" if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)


def oracle_shares(curves: dict, curve: Curve, target: float, rs: Resamples,
                  suffix: str = "", key_suffix: str = "") -> dict:
    """Share of each oracle's saving over fixed ef, in the oracle's own unit
    (`suffix`: the oracles of another checkpoint grid, e.g. "_grid10")."""
    out = {}
    for oracle, unit in ORACLES.items():
        if oracle + suffix in curves and "ndist" in curve.counts:
            key = ("oracle_share_dist" if unit == "ndist" else "oracle_share_exp") + key_suffix
            out[key] = oracle_share(curves["fixed"], curve, curves[oracle + suffix], target,
                                    unit, rs)
    return out


def run_pareto(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg = ws.config
    folder = cfg.results_dir / "pareto"
    plan = plan_ladders(ws, True, bracket_max)
    print_plan(ws, "pareto", plan)
    timed = time_ladders(ws, plan)
    # The disk step reuses these timings when it runs on the same code and config.
    timings_id = save_timings(cfg, plan.picked, plan.ladders, timed, list(plan.specs))
    curves, points, matches, rs = pareto_curves(ws, plan, timed, folder, timings_id)
    records = [target_record(ws, plan, curves, points, matches, name, target, rs, bracket_max)
               for target in cfg.curve_targets for name in curves]
    for record in records:
        ws.record(folder, f"{record['target']}_{record['policy']}", **record)
    check_brackets(records, bracket_max)
    return records + vs_rule_records(ws, folder, curves, cfg.curve_targets, rs,
                                     len(plan.picked)) + \
        tail_records(ws, folder, curves, cfg.curve_targets, rs, len(plan.picked))


def pareto_curves(ws: Workspace, plan, timed: dict, folder, timings_id: str,
                  kind: str = "pareto_curve", oracle_sets: dict | None = None,
                  extra=lambda name: {}):
    """Every timed run's curve and the oracles' (oracle_sets: {suffix: traces of
    the picked queries}, by default the default grid's with no suffix; {}: no
    oracle); writes
    one curve record per curve and curves.csv. Returns (curves, points,
    matches, resamples). `extra(name)` adds fields to a curve record."""
    cfg, targets = ws.config, ws.config.curve_targets
    matches = replay_matches(ws, plan, timed)
    rs = Resamples(len(plan.picked), cfg.timing["reps"], n_boot=1000)
    curves, points, rows = {}, {}, []
    for name, ladder in plan.ladders.items():
        curves[name] = timed_curve(timed[name])
        spec = plan.specs.get(name)
        describe = spec.describe if spec is not None else float
        calls = None if spec is None else [spec.model_calls(plan.traces[name], knob)
                                           for knob in ladder]
        points[name] = point_rows(name, describe, ladder, timed[name], calls)
        ws.record(folder, f"curve_{name}", experiment=cfg.name, kind=kind,
                  policy=name, n_queries=len(plan.picked), n_passes=cfg.timing["reps"],
                  live_matches_replay=matches[name], timings_id=timings_id,
                  recall_range=list(span(plan.candidates[name])), points=points[name],
                  **extra(name))
        rows += points[name]
    for suffix, traces in ({"": plan.traces_b} if oracle_sets is None else
                           oracle_sets).items():
        for oracle, unit in ORACLES.items():
            name = oracle + suffix
            curve, oracle_points, plan.candidates[name] = oracle_curve(traces, targets, unit,
                                                                       name)
            if curve is not None:
                curves[name], points[name] = curve, oracle_points
                ws.record(folder, f"curve_{name}", experiment=cfg.name, kind=kind,
                          policy=name, priced_in=unit, n_queries=len(plan.picked),
                          recall_range=list(span(plan.candidates[name])),
                          points=oracle_points, **extra(name))
                rows += oracle_points
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "curves.csv", rows, CSV_COLUMNS)
    return curves, points, matches, rs


def target_record(ws: Workspace, plan, curves: dict, points: dict, matches: dict, name: str,
                  target: float, rs: Resamples, bracket_max: float,
                  kind: str = "pareto") -> dict:
    """One curve at exactly `target`: costs, speedups, bracket and distribution."""
    cfg, curve = ws.config, curves[name]
    plain = ["fixed"] + [n for n in plan.ladders if n not in plan.specs]  # and the references
    b = bracket(curve.recall.mean(1), target)
    record = dict(experiment=cfg.name, kind=kind, target=target, policy=name,
                  n_queries=len(plan.picked), n_passes=cfg.timing["reps"],
                  live_matches_replay=matches.get(name), bracket=b,
                  bracket_ok=bracket_ok(b, bracket_max),
                  draws_reaching_target=reach_share(curve, target, rs),
                  **bracket_fields(plan.candidates.get(name), target, bracket_max),
                  **distribution_at(curve, points[name], target))
    if "ndist" in curve.counts:
        record.update(
            dist_at_target=at_target(curve, target, "ndist"),
            exp_at_target=at_target(curve, target, "nexp"),
            dist_speedup_vs_fixed=speedup_at(curves["fixed"], curve, target, "ndist", rs),
            exp_speedup_vs_fixed=speedup_at(curves["fixed"], curve, target, "nexp", rs),
            **oracle_shares(curves, curve, target, rs))
    if curve.timed:
        base = fastest_plain(curves, plain, target)
        record.update(
            ms_at_target=at_target(curve, target, "seconds") * 1e3, baseline=base,
            time_speedup=speedup_at(curves[base], curve, target, "seconds", rs),
            time_speedup_per_pass=speedup_per_pass(curves[base], curve, target),
            time_speedup_vs_fixed=speedup_at(curves["fixed"], curve, target, "seconds", rs),
            time_speedup_vs_plain={p: speedup_at(curves[p], curve, target, "seconds", rs)
                                   for p in plain})
    return record


def vs_rule_records(ws: Workspace, folder, curves: dict, targets, rs: Resamples,
                    n_queries: int, costs=VS_RULE_COSTS, kind: str = "pareto_vs_rule") -> list:
    """Budget Beam against the best other stopping rule, per target and cost
    (written to `folder`; with folder None only computed, as tuned_pairs checks
    committed records)."""
    rules = [name for name in ws.config.policies if name not in ("fixed", "budget_beam")]
    if "budget_beam" not in curves or not rules:
        return []
    records = []
    for target in targets:
        for cost in costs:
            record = dict(experiment=ws.config.name, kind=kind, target=target,
                          policy="budget_beam", n_queries=n_queries,
                          **best_rule(curves, rules, target, cost, rs))
            if folder is not None:
                ws.record(folder, f"vs_rule_{target}_{cost}", **record)
            records.append(record)
    return records


def tail_records(ws: Workspace, folder, curves: dict, targets, rs: Resamples,
                 n_queries: int, kind: str = "pareto_tail", oracles=ORACLES) -> list:
    """Every policy and reference at fixed ef's tail level for each target."""
    names = [name for name in curves if name not in oracles]
    records = []
    for target in targets:
        for metric in TAIL_METRICS:
            for name in names:
                record = dict(experiment=ws.config.name, kind=kind,
                              n_queries=n_queries,
                              **tail_record(curves, name, metric, target, rs))
                ws.record(folder, f"tail_{target}_{metric}_{name}", **record)
                records.append(record)
    return records
