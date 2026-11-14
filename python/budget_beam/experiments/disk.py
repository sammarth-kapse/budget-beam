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
each policy's curve at exactly the target recall, as in the pareto step.
"""
from __future__ import annotations

import csv

import numpy as np

from ..evaluate import cost_at, speedup_at
from ..records import write_record
from ..ssd import BLOCK, RECORD, load_read_latency
from .pareto import _curve, _oracle_curve, measure_ladders
from .setup import Workspace

CSV_COLUMNS = ("policy", "knob", "recall_mean", "reads_mean", "reads_p99", "cpu_ms_mean",
               "disk_ms_mean", "disk_ms_p99")


def sectors_per_node(dim: int, degree: int, block: int = BLOCK) -> int:
    """Blocks one node record spans: float32 vector, neighbour count, neighbour ids."""
    record = 4 * dim + 4 + 4 * degree
    return -(-record // block)


def add_disk_costs(curve: dict, sectors: int, t_read_s: float) -> dict:
    """Adds per-query reads and, when the curve was timed, modelled disk seconds."""
    curve = dict(curve, reads=curve["nexp"] * sectors)
    if "seconds" in curve:
        curve["disk"] = curve["seconds"] + curve["reads"] * t_read_s
    return curve


def disk_at_target(curve: dict, fixed: dict, target: float) -> dict:
    """Reads, CPU time and modelled disk latency at exactly `target` mean recall."""
    recall = curve["recall"].mean(1)
    out = {"reads_at_target": cost_at(recall, curve["reads"].mean(1), target),
           "reads_speedup_vs_fixed": speedup_at(fixed, curve, target, "reads")}
    if "disk" in curve:
        out["cpu_ms_at_target"] = cost_at(recall, curve["seconds"].mean(1), target) * 1e3
        out["disk_ms_at_target"] = cost_at(recall, curve["disk"].mean(1), target) * 1e3
        out["time_speedup_vs_fixed"] = speedup_at(fixed, curve, target, "seconds")
        out["disk_speedup_vs_fixed"] = speedup_at(fixed, curve, target, "disk")
    return out


def run_disk(ws: Workspace) -> list[dict]:
    cfg, specs = ws.config, ws.specs()
    folder = cfg.results_dir / "disk"
    read = load_read_latency()
    t_read_s = read["t_read_ms_mean"] / 1e3
    sectors = sectors_per_node(ws.graph.vectors.shape[1], ws.graph.adj.shape[1])
    model = dict(t_read_ms=read["t_read_ms_mean"], t_read_record=str(RECORD),
                 t_read_date=read.get("date"), sectors_per_node=sectors)

    picked, ladders, timed, matches = measure_ladders(ws)
    curves, rows = {}, []
    for name, ladder in ladders.items():
        curves[name] = add_disk_costs(_curve(timed[name]), sectors, t_read_s)
        c = curves[name]
        rows += [dict(policy=name, knob=specs[name].describe(knob),
                      recall_mean=float(c["recall"][i].mean()),
                      reads_mean=float(c["reads"][i].mean()),
                      reads_p99=float(np.percentile(c["reads"][i], 99)),
                      cpu_ms_mean=float(c["seconds"][i].mean() * 1e3),
                      disk_ms_mean=float(c["disk"][i].mean() * 1e3),
                      disk_ms_p99=float(np.percentile(c["disk"][i], 99) * 1e3))
                 for i, knob in enumerate(ladder)]
    oracle = _oracle_curve(ws.test.subset(picked))
    if oracle is not None:  # counted reads only: the oracle cannot be timed
        curves["oracle"] = add_disk_costs(oracle, sectors, t_read_s)

    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "disk_curves.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, CSV_COLUMNS)
        writer.writeheader()
        writer.writerows({key: f"{value:.6g}" if isinstance(value, float) else value
                          for key, value in row.items()} for row in rows)

    records = []
    for target in cfg.targets:
        for name, curve in curves.items():
            record = dict(experiment=cfg.name, kind="disk", target=target, policy=name,
                          n_queries=len(picked), live_matches_replay=matches.get(name),
                          **model, **disk_at_target(curve, curves["fixed"], target))
            write_record(folder, f"{target}_{name}", **record)
            records.append(record)
    return records
