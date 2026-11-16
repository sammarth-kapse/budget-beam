"""From the pipelines' output to driver runs, per row, and the step's full table.

Each row's knobs come from what its own pipeline printed: DARTH's and DARTH+'s
prediction intervals (their declared target is the target), LAET's tuned
multiplier and prediction threshold. A target a pipeline refused, and every
target of a row that could not run, keeps a record with the reason.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import authors
from .driver import DriverRun
from .rows import ROWS

KINDS = ("baselines", "baselines_plain", "baselines_setup", "baselines_row_setup")


def _laet_tuning(run) -> tuple[str | None, dict]:
    training = run.tagged("LAET_TRAINING")
    threshold = training[0]["threshold"] if training else None
    selected, current = {}, None
    for tag, fields in run.lines:
        if tag == "TARGET":
            current = round(float(fields["recall"]), 9)
            selected[current] = {"tune": []}
        elif tag == "TUNE" and current is not None:
            selected[current]["tune"].append([float(fields["multiplier"]),
                                              float(fields["recall"])])
        elif tag == "SELECTED" and current is not None:
            selected[current].update(multiplier=fields["multiplier"],
                                     validation_recall=float(fields["recall"]))
    return threshold, selected


def official_runs(pipelines: dict, rows, targets, folder: Path) -> tuple[list, dict]:
    """Driver runs for every target each row's pipeline searched; refusals are kept.

    pipelines: {row name: PipelineRun}; rows without one are skipped here.
    Returns the runs and {(row name, target): entry}.
    """
    runs, info = [], {}
    for row in rows:
        run = pipelines.get(row.name)
        if run is None:
            continue
        searched = {round(float(f["target"]), 9): f for f in run.tagged("SEARCH")}
        model = Path(folder) / row.name / f"{row.name}{authors.MODEL_SUFFIX[row.method]}"
        if row.method == "laet":
            threshold, selected = _laet_tuning(run)
        else:
            intervals = {round(float(f["target"]), 9): f for f in run.tagged("INTERVALS")}
        for target in targets:
            t = round(target, 9)
            entry = {"pipeline": searched.get(t), "refused": next(
                (msg for f, msg in run.failures.items() if abs(f - target) < 1e-9), None)}
            if row.method == "laet":
                entry["tuning"] = selected.get(t)
            info[(row.name, target)] = entry
            if entry["pipeline"] is None:
                continue
            if row.method == "laet":
                knobs = (threshold, selected[t]["multiplier"], model)
                entry["knob"] = {"threshold": int(threshold),
                                 "multiplier": float(selected[t]["multiplier"])}
            else:
                knobs = (authors.target_text(target), intervals[t]["ipi"], intervals[t]["mpi"],
                         model)
                entry["knob"] = {"declared_target": target, "ipi": int(intervals[t]["ipi"]),
                                 "mpi": int(intervals[t]["mpi"])}
            entry["run"] = DriverRun(f"{row.name}_{authors.target_text(target)}",
                                     row.driver_mode, row.ef, knobs)
            runs.append(entry["run"])
    return runs, info


def row_fields(row) -> dict:
    return {"row": row.name, "method": row.method, "efSearch": row.ef, "setting": row.setting,
            "settings": row.settings()}


def refused_record(row, target: float, reason: str, memory: dict | None) -> dict:
    """A row that could not run, at one target: kept, with the reason."""
    return {"kind": "baselines", **row_fields(row), "target": target, "ran": False,
            "target_in_range": None, "refused": reason, "memory": memory}


def _order(record: dict) -> tuple:
    names = [row.name for row in ROWS]
    name = record.get("row") or record.get("method")
    return (KINDS.index(record["kind"]) if record.get("kind") in KINDS else len(KINDS),
            names.index(name) if name in names else len(names), record.get("target") or 0)


def load_records(folder: Path) -> list[dict]:
    """Every record of the step on disk, this run's and earlier runs' (the table
    is printed from all of them, so running one row never hides another)."""
    records = [json.loads(path.read_text()) for path in sorted(Path(folder).glob("*.json"))]
    return sorted(records, key=_order)
