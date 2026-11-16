"""G3 tier 1: what each stopping rule would cost on a disk-resident graph.

Per query, latency = cpu + reads * t_read:
- cpu is the measured in-memory service time on the live loop;
- reads = expansions * sectors per node: a disk index in DiskANN's layout
  stores each node's vector and neighbour list together, and expanding a node
  reads that record;
- t_read is a measured uncached 4 KB read at queue depth 1 (`python -m
  budget_beam.ssd`).
The model assumes the distances that steer the search are computed in RAM (as
from PQ codes in DiskANN), no node is cached, and reads are not overlapped;
tier 2 would replace it with a real file-backed search. Costs are read off
each policy's curve at exactly the target recall, on the same ladders and
with the same bracket check as the pareto step, at the same six targets.
Speedups are against fixed ef, the only plain search with counted reads.
The step reuses pareto's timings of the same ladders when they come from the
same commit (clean tree), resolved config and chip (`saved_timings.py`);
otherwise it prints its plan and estimate and times its own.

Each record also gives the share of the oracle's read saving captured, against
an oracle priced in expansions (`oracle_expansions`: reads are expansions
times a constant, so it is the cheapest allocation in reads); and the step
compares Budget Beam with the best other rule in modelled disk time, CPU time
and reads (`vs_rule_<target>_<cost>`, "tie" when the interval holds 1).
"""
from __future__ import annotations

import numpy as np

from ..evaluate import (BRACKET_MAX, Curve, Resamples, at_target, bracket, bracket_ok,
                        reach_share, speedup_at, speedup_per_pass)
from ..policies import ORACLES
from ..ssd import BLOCK, RECORD, load_read_latency
from ..views import oracle_share
from .estimate import plan_summary, print_plan
from .ladders import bracket_fields, check_brackets, plan_ladders, replay_matches, time_ladders
from .pareto import oracle_curve, timed_curve, vs_rule_records, write_csv
from .saved_timings import load_timings
from .setup import Workspace

CSV_COLUMNS = ("policy", "knob", "recall_mean", "reads_mean", "reads_p99", "cpu_ms_mean",
               "disk_ms_mean", "disk_ms_p99")


def sectors_per_node(dim: int, degree: int, block: int = BLOCK) -> int:
    """Blocks one node record spans: float32 vector, neighbour count, neighbour ids."""
    record = 4 * dim + 4 + 4 * degree
    return -(-record // block)


def add_disk_costs(curve: Curve, sectors: int, t_read_s: float) -> Curve:
    """Adds per-query reads and, when the curve was timed, modelled disk seconds."""
    reads = curve.counts["nexp"] * sectors
    return Curve(curve.recall, {**curve.counts, "reads": reads}, curve.pass_seconds,
                 curve.pass_means, {**curve.extra, "disk": reads * t_read_s})


VS_RULE_COSTS = ("disk", "seconds", "reads")


def disk_at_target(curve: Curve, fixed: Curve, target: float, rs: Resamples,
                   read_oracle: Curve | None = None) -> dict:
    """Reads, CPU time and modelled disk latency at exactly `target` mean recall,
    and the share of `read_oracle`'s read saving captured."""
    out = {"reads_at_target": at_target(curve, target, "reads"),
           "reads_speedup_vs_fixed": speedup_at(fixed, curve, target, "reads", rs)}
    if read_oracle is not None:
        out["oracle_share_reads"] = oracle_share(fixed, curve, read_oracle, target, "reads", rs)
    if curve.timed:
        out["cpu_ms_at_target"] = at_target(curve, target, "seconds") * 1e3
        out["disk_ms_at_target"] = at_target(curve, target, "disk") * 1e3
        out["time_speedup_vs_fixed"] = speedup_at(fixed, curve, target, "seconds", rs)
        out["disk_speedup_vs_fixed"] = speedup_at(fixed, curve, target, "disk", rs)
        out["disk_speedup_per_pass"] = speedup_per_pass(fixed, curve, target, "disk")
    return out


def disk_model(ws: Workspace) -> tuple[dict, int, float]:
    """The model's fields for every record, sectors per node and t_read in seconds."""
    read = load_read_latency()
    sectors = sectors_per_node(ws.graph.vectors.shape[1], ws.graph.adj.shape[1])
    model = dict(t_read_ms=read["t_read_ms_mean"], t_read_record=str(RECORD),
                 t_read_date=read.get("date"), sectors_per_node=sectors)
    return model, sectors, read["t_read_ms_mean"] / 1e3


def run_disk(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg = ws.config
    folder = cfg.results_dir / "disk"
    model = disk_model(ws)
    plan = plan_ladders(ws, False, bracket_max)
    timed, source = load_timings(cfg, plan.picked, plan.ladders, list(plan.specs))
    if timed is None:
        print(f"disk: timing its own ladders ({source})")
        print_plan(ws, "disk", plan)
        timed, source = time_ladders(ws, plan), {"timings_from": "disk"}
    else:
        print(plan_summary("disk", plan, cfg.timing["reps"], None)
              + f"; reusing pareto's timings (run {source['timings_id'][:8]}), nothing timed")
    curves, matches, rs = disk_curves(ws, plan, timed, model, folder)
    records = [disk_record(ws, plan, curves, matches, name, target, rs, bracket_max, model,
                           source) for target in cfg.curve_targets for name in curves]
    for record in records:
        ws.record(folder, f"{record['target']}_{record['policy']}", **record)
    check_brackets(records, bracket_max)
    return records + vs_rule_records(ws, folder, curves, cfg.curve_targets, rs,
                                     len(plan.picked), VS_RULE_COSTS, "disk_vs_rule")


def disk_curves(ws: Workspace, plan, timed: dict, model: tuple, folder,
                oracle_sets: dict | None = None):
    """Every timed run's curve with reads and modelled disk time, and the oracles'
    (counted reads only; oracle_sets as in `pareto.pareto_curves`); writes
    disk_curves.csv. Returns (curves, matches, resamples)."""
    _, sectors, t_read_s = model
    targets = ws.config.curve_targets
    matches = replay_matches(ws, plan, timed)
    rs = Resamples(len(plan.picked), ws.config.timing["reps"], n_boot=1000)
    curves, rows = {}, []
    for name, ladder in plan.ladders.items():
        curves[name] = c = add_disk_costs(timed_curve(timed[name]), sectors, t_read_s)
        cpu = c.pass_seconds.min(1)  # each query's fastest pass
        disk = cpu + c.extra["disk"]
        rows += [dict(policy=name, knob=plan.specs[name].describe(knob),
                      recall_mean=float(c.recall[i].mean()),
                      reads_mean=float(c.counts["reads"][i].mean()),
                      reads_p99=float(np.percentile(c.counts["reads"][i], 99)),
                      cpu_ms_mean=float(cpu[i].mean() * 1e3),
                      disk_ms_mean=float(disk[i].mean() * 1e3),
                      disk_ms_p99=float(np.percentile(disk[i], 99) * 1e3))
                 for i, knob in enumerate(ladder)]
    for suffix, traces in (oracle_sets or {"": plan.traces_b}).items():
        for oracle, unit in ORACLES.items():  # counted reads only: an oracle cannot be timed
            name = oracle + suffix
            curve, _, plan.candidates[name] = oracle_curve(traces, targets, unit, name)
            if curve is not None:
                curves[name] = add_disk_costs(curve, sectors, t_read_s)
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "disk_curves.csv", rows, CSV_COLUMNS)
    return curves, matches, rs


def disk_record(ws: Workspace, plan, curves: dict, matches: dict, name: str, target: float,
                rs: Resamples, bracket_max: float, model: tuple, source: dict,
                kind: str = "disk") -> dict:
    """One curve at exactly `target` in the disk model."""
    curve = curves[name]
    b = bracket(curve.recall.mean(1), target)
    return dict(experiment=ws.config.name, kind=kind, target=target, policy=name,
                n_queries=len(plan.picked), n_passes=ws.config.timing["reps"],
                live_matches_replay=matches.get(name), bracket=b,
                bracket_ok=bracket_ok(b, bracket_max),
                draws_reaching_target=reach_share(curve, target, rs),
                **bracket_fields(plan.candidates.get(name), target, bracket_max),
                **model[0], **source,
                **disk_at_target(curve, curves["fixed"], target, rs,
                                 curves.get("oracle_expansions")))
