"""Task R1 (Nov 22): a real-load run's summary copied into results/ as a record.

    PYTHONPATH=python ./.venv/bin/python -m demo.realload_record --exp msmarco1m \
        --run 20261121-104315

Copies $BUDGET_BEAM_DATA/app/loadtest/<exp>/<run_id>/run.json into
results/<exp>/realload/run.json and writes table.txt beside it. Nothing is rerun or
recomputed: every key of run.json is copied as it is (its commit, dirty flag, chip,
date, quiet checks, methods, capacities and every run's stored measures and latency
quantiles), with the record's label in `label` (the run's own in `source_label`) and a
`record` block naming the source folder and the sha256 of the run.json copied. The
per-request arrays (requests_<n>.npz, named by each run's `file`) are not copied. The
table prints stored values only (each run and each capacity repeat), never a median or
ratio. Refuses if results/<exp>/realload/ exists or the run is not complete; never
writes to the source folder. The Load Test page keeps reading the run folders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from .load import REPO

FOLDER = "realload"
LABEL = "this laptop, real load, engine only; quiet machine, Nov 21"
WHAT = ("engine only: the search engine's own worker threads serving requests from a "
        "timetable (open loop) or from N user threads (closed loop) in the same program; no "
        "web server, no network. One laptop (Apple M1 Pro). Open-loop and closed-loop "
        "milliseconds are not comparable; load control's capacity is not a capacity at equal "
        "recall (it searches less when the queue is long). DECISIONS 70")
NOT_COPIED = ("per-request arrays (requests_<n>.npz: each request's arrival, start, finish, "
              "stop and recall), left in the source folder")


class RecordRefused(RuntimeError):
    """The copy cannot be made; nothing was written."""


def loadtest_root() -> Path:
    from budget_beam.config import data_dir
    return data_dir() / "app" / "loadtest"


def record_doc(source: Path) -> dict:
    """The record: run.json's keys unchanged except `label` (moved to `source_label`),
    plus the `record` block."""
    raw = (source / "run.json").read_bytes()
    run = json.loads(raw)
    if run.get("status") != "complete":
        raise RecordRefused(f"{source}: status {run.get('status')!r}, not complete")
    if run.get("kind") != "real_load":
        raise RecordRefused(f"{source}: kind {run.get('kind')!r}, not real_load")
    files = sorted({r["file"] for r in run.get("runs", []) if r.get("file")})
    doc = {k: v for k, v in run.items() if k != "label"}
    doc["label"] = LABEL
    doc["source_label"] = run.get("label")
    doc["record"] = {"kind": "realload_copy", "task": "R1, Nov 22", "what": WHAT,
                     "source_folder": f"$BUDGET_BEAM_DATA/app/loadtest/{run['experiment']}/"
                                      f"{run['run_id']}",
                     "source_file": "run.json",
                     "source_sha256": hashlib.sha256(raw).hexdigest(),
                     "copied": "every key of run.json, unchanged ('label' is the record's; "
                               "the run's own is 'source_label')",
                     "not_copied": NOT_COPIED, "not_copied_files": files,
                     "made_at": run.get("git_sha"), "made_dirty": run.get("git_dirty"),
                     "decision": "DECISIONS 70"}
    return doc


def _cell(value, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


RUN_COLUMNS = ("rate_per_s", "throughput_per_s", "latency_ms_mean", "latency_ms_p50",
               "latency_ms_p95", "latency_ms_p99", "latency_ms_p999", "service_ms_mean",
               "queue_wait_ms_mean", "recall_mean", "recall_gap_vs_fixed", "overloaded")


def table(doc: dict) -> str:
    """Stored values only: header facts, each method's knob, each capacity repeat and
    each run's measures as run.json stores them."""
    lines = [f"== real load, {doc['experiment']} (run {doc['run_id']}): {doc['label']} ==",
             f"made at {doc['git_sha']} (dirty {doc['git_dirty']}), chip {doc['chip']}, "
             f"date {doc['date']}, quiet {doc['quiet']}, workers {doc['how']['workers']}, "
             f"target {doc['how']['target']}, {doc['how']['n_test_queries']} test queries",
             f"source {doc['record']['source_folder']}/run.json "
             f"(sha256 {doc['record']['source_sha256'][:16]}...)",
             "engine only, no web server; open-loop and closed-loop ms are not comparable; "
             "load control's capacity is not comparable (DECISIONS 70)", "",
             "method                    status  knob_calibration  knob        cap   load_gain  reason"]
    for mid, m in doc["methods"].items():
        lines.append(f"{mid:<25} {m['status']:<7} {_cell(m['knob_calibration'], 6):<17} "
                     f"{_cell(m['knob'], 6):<11} {_cell(m['cap']):<5} "
                     f"{_cell(m['load_gain']):<10} {m['reason'] or ''}")
    lines += ["", "capacity (all requests released at once), per repeat, requests per second",
              "method                    repeat  per_s"]
    for mid, reps in doc.get("capacity", {}).items():
        for c in reps:
            lines.append(f"{mid:<25} {c['repeat']:<7} {_cell(c['per_s'], 7)}")
    for reason_mid, why in (doc.get("capacity_reasons") or {}).items():
        lines.append(f"{reason_mid:<25} -       {why}")
    lines += ["", "runs (each run's stored measures; ms, requests per second, recall as a "
              "fraction)",
              "n    kind         method                    load  clients  repeat  "
              + "  ".join(RUN_COLUMNS)]
    for r in doc["runs"]:
        m = r.get("measures") or {}
        lines.append(f"{r['n']:<4} {r['kind']:<12} {r['method']:<25} {_cell(r['load']):<5} "
                     f"{_cell(r['clients']):<8} {r['repeat']:<7} "
                     + "  ".join(_cell(m.get(c)) for c in RUN_COLUMNS))
    return "\n".join(lines) + "\n"


def copy_run(exp: str, run_id: str, repo: Path = REPO, root: Path | None = None) -> Path:
    """Writes results/<exp>/realload/{run.json, table.txt}; refuses if the folder exists."""
    source = (root or loadtest_root()) / exp / run_id
    if not (source / "run.json").is_file():
        raise RecordRefused(f"no run.json in {source}")
    out = repo / "results" / exp / FOLDER
    if out.exists():
        raise RecordRefused(f"{out} exists; a real-load record is written once")
    doc = record_doc(source)
    if doc["experiment"] != exp or doc["run_id"] != run_id:
        raise RecordRefused(f"{source}/run.json names {doc['experiment']}/{doc['run_id']}")
    out.mkdir(parents=True)
    tmp = out / ".run.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1, allow_nan=False))
    os.replace(tmp, out / "run.json")
    (out / "table.txt").write_text(table(doc))
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--run", required=True, help="the run folder's name (run_id)")
    args = parser.parse_args(argv)
    out = copy_run(args.exp, args.run)
    print(f"wrote {out / 'run.json'} and {out / 'table.txt'}")


if __name__ == "__main__":
    main()
