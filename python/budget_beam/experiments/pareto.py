"""Recall-versus-cost curves, and speedups at exactly equal recall.

The calibrated tables (`offline`, `timed`) answer "what does a frozen knob
deliver", and their recalls only match within a tolerance. Here every policy
and library reference runs at a ladder of knobs on the live loop over half B
(`ladders.py`: how the ladders are placed, and the 0.3-point bracket check),
and its cost is read off the curve at exactly the target recall.

Speedups in time are against the fastest plain search at the target: fixed
ef or a library's own search, whichever costs least there. Counted work is
against fixed ef on the same graph. Intervals resample passes and queries.
"""
from __future__ import annotations

import csv

import numpy as np

from ..evaluate import (BRACKET_MAX, Curve, Resamples, at_target, bracket, bracket_ok,
                        pass_spread, speedup_at, speedup_per_pass)
from ..policies import oracle_outcome
from ..traces import Traces
from .ladders import check_brackets, coarse_ladder, measure_ladders, near_targets
from .setup import Workspace

CSV_COLUMNS = ("policy", "knob", "recall_mean", "below_80", "svc_ms_mean", "svc_ms_p99",
               "svc_ms_pass_spread", "dist_mean", "expansions_mean")


def timed_curve(results: list[dict]) -> Curve:
    """Per-query measurements of one timed ladder."""
    stack = lambda key: np.stack([np.asarray(r[key], np.float64) for r in results])
    counts = {key: stack(key) for key in ("ndist", "nexp") if key in results[0]}
    if results[0]["pass_seconds"] is not None:
        return Curve(stack("recall"), counts, pass_seconds=stack("pass_seconds"))
    return Curve(stack("recall"), counts, pass_means=stack("pass_means"))


def oracle_curve(traces_b: Traces, targets, prices=np.logspace(-2, -8, 1200),
                 window: float = BRACKET_MAX):
    """The oracle's curve in counted work (it cannot be timed), and its points.

    It sees B's true recall, so its points are placed on B (coarse and near
    the targets) from a dense set of prices.
    """
    outcomes = [oracle_outcome(traces_b, price) for price in prices]
    recall = np.array([o.recall.mean() for o in outcomes])
    picks = sorted(set(coarse_ladder(recall)) | set(near_targets(recall, targets,
                                                                 window=window)))
    if not picks:
        return None, []
    chosen = [outcomes[i] for i in picks]
    curve = Curve(np.stack([o.recall for o in chosen]),
                  {"ndist": np.stack([o.ndist for o in chosen]),
                   "nexp": np.stack([o.nexp for o in chosen])})
    points = [dict(policy="oracle", knob=float(prices[i]), recall_mean=float(recall[i]),
                   below_80=float((o.recall < 0.8 - 1e-6).mean()),
                   dist_mean=float(o.ndist.mean()), expansions_mean=float(o.nexp.mean()))
              for i, o in zip(picks, chosen)]
    return curve, points


def point_rows(name: str, describe, ladder: list, results: list[dict]) -> list[dict]:
    rows = []
    for knob, r in zip(ladder, results):
        row = dict(policy=name, knob=describe(knob), recall_mean=float(r["recall"].mean()),
                   below_80=float((r["recall"] < 0.8 - 1e-6).mean()),
                   svc_ms_mean=r["svc_s"] * 1e3,
                   svc_ms_pass_means=[float(m * 1e3) for m in r["pass_means"]],
                   svc_ms_pass_spread=pass_spread(r["pass_means"]))
        if r["seconds"] is not None:
            row["svc_ms_p99"] = float(np.percentile(r["seconds"], 99) * 1e3)
        if "ndist" in r:
            row.update(dist_mean=float(r["ndist"].mean()), expansions_mean=float(r["nexp"].mean()))
        elif r.get("dist_mean") is not None:
            row["dist_mean"] = float(r["dist_mean"])
        rows.append(row)
    return rows


def below_80_at(curve: Curve, target: float):
    recall = curve.recall.mean(1)
    order = np.argsort(recall)
    below = (curve.recall < 0.8 - 1e-6).mean(1)
    if not recall.min() <= target <= recall.max():
        return None
    return float(np.interp(target, recall[order], below[order]))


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


def run_pareto(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg, specs = ws.config, ws.specs()
    folder = cfg.results_dir / "pareto"
    picked, ladders, timed, matches = measure_ladders(ws, True, bracket_max)
    traces_b = ws.test.subset(picked)
    rs = Resamples(len(picked), cfg.timing["reps"], n_boot=1000)
    plain = ["fixed"] + [ref.name for ref in ws.references()]

    curves, rows = {}, []
    for name, ladder in ladders.items():
        curves[name] = timed_curve(timed[name])
        describe = specs[name].describe if name in specs else float
        points = point_rows(name, describe, ladder, timed[name])
        ws.record(folder, f"curve_{name}", experiment=cfg.name, kind="pareto_curve",
                  policy=name, n_queries=len(picked), n_passes=cfg.timing["reps"],
                  live_matches_replay=matches[name], points=points)
        rows += points
    oracle, oracle_points = oracle_curve(traces_b, cfg.targets, window=bracket_max)
    if oracle is not None:
        curves["oracle"] = oracle
        ws.record(folder, "curve_oracle", experiment=cfg.name, kind="pareto_curve",
                  policy="oracle", n_queries=len(picked), points=oracle_points)
        rows += oracle_points
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "curves.csv", rows, CSV_COLUMNS)

    records = []
    for target in cfg.targets:
        base = fastest_plain(curves, plain, target)
        for name, curve in curves.items():
            b = bracket(curve.recall.mean(1), target)
            record = dict(experiment=cfg.name, kind="pareto", target=target, policy=name,
                          n_queries=len(picked), n_passes=cfg.timing["reps"],
                          live_matches_replay=matches.get(name), bracket=b,
                          bracket_ok=bracket_ok(b, bracket_max),
                          below_80_at_target=below_80_at(curve, target))
            if "ndist" in curve.counts:
                record.update(
                    dist_at_target=at_target(curve, target, "ndist"),
                    dist_speedup_vs_fixed=speedup_at(curves["fixed"], curve, target, "ndist", rs),
                    exp_speedup_vs_fixed=speedup_at(curves["fixed"], curve, target, "nexp", rs))
            if curve.timed:
                record.update(
                    ms_at_target=at_target(curve, target, "seconds") * 1e3, baseline=base,
                    time_speedup=speedup_at(curves[base], curve, target, "seconds", rs),
                    time_speedup_per_pass=speedup_per_pass(curves[base], curve, target),
                    time_speedup_vs_fixed=speedup_at(curves["fixed"], curve, target, "seconds", rs),
                    time_speedup_vs_plain={p: speedup_at(curves[p], curve, target, "seconds", rs)
                                           for p in plain})
            ws.record(folder, f"{target}_{name}", **record)
            records.append(record)
    check_brackets(records, bracket_max)
    return records
