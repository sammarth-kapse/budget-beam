"""Task K1-a: the SSD search's measured time beside the source's modelled disk time.

Counted: it reads records and times nothing. For every curve target and policy
of this experiment's `pareto` records (timed on the SSD search: every expansion
read from the node file, uncached, inside the query's timed region) it reads the
committed `disk` record of the source experiment (`graph_from`) at the same
target, which models each query as cpu + reads x t_read (in-RAM service time
plus counted reads times one measured uncached 4 KB read):
- `ratio`: measured ms over modelled ms at exactly the target, both the mean of
  each query's fastest pass. Point estimates only: the two come from different
  runs on different nights, so there is no pairing and no interval;
- reads at the target, measured (expansions x sectors per node, counted on the
  SSD run) and modelled, with their ratio (1 when both ladders sit alike);
- `implied_read_ms`: (measured ms - the model's cpu ms) / reads, the time per read
  the SSD search paid on top of the in-RAM work, beside the model's t_read;
- `same_ladder`: whether the SSD run timed the knobs the source's pareto timed
  (the disk record reused those timings), and per ladder point the measured mean
  over the modelled mean (`points`, from the source's disk_curves.csv).
Records go to results/<exp>/disk_check/ only. The SSD pareto records must have
been made with this config; the source's disk records must be committed.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from .. import records as rec
from .setup import Workspace
from .tuned_caps_timed import committed_in
from .tuned_pairs import uncommitted

STEP = "disk_check"


class DiskCheckRefused(RuntimeError):
    def __init__(self, detail: str):
        super().__init__(f"{STEP} refused: {detail}. Nothing written")


def _finite(value) -> float | None:
    if value is None or isinstance(value, (list, dict)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _ratio(a, b) -> float | None:
    a, b = _finite(a), _finite(b)
    return a / b if a is not None and b else None


def _load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def _knobs(curve: dict | None) -> list | None:
    return None if curve is None else [p["knob"] for p in curve.get("points", [])]


def _disk_points(path: Path) -> dict:
    """{policy: {knob (as printed): modelled row}} from the source's disk_curves.csv."""
    if not path.exists():
        return {}
    out: dict = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            out.setdefault(row["policy"], {})[row["knob"]] = row
    return out


def _knob_key(knob) -> str:
    return f"{knob:.6g}" if isinstance(knob, float) else str(knob)


def _points(curve: dict | None, modelled: dict) -> list[dict]:
    out = []
    for p in (curve or {}).get("points", []):
        m = modelled.get(_knob_key(p["knob"]))
        disk_ms = None if m is None else float(m["disk_ms_mean"])
        out.append(dict(knob=p["knob"], recall_mean=p.get("recall_mean"),
                        measured_ms_mean=p.get("svc_ms_mean"), modelled_ms_mean=disk_ms,
                        modelled_cpu_ms_mean=None if m is None else float(m["cpu_ms_mean"]),
                        ratio=_ratio(p.get("svc_ms_mean"), disk_ms),
                        modelled_recall_mean=None if m is None else float(m["recall_mean"])))
    return out


def run_disk_check(ws: Workspace) -> list[dict]:
    cfg = ws.config
    if cfg.storage != "ssd" or not cfg.graph_from or ws.storage is None:
        raise DiskCheckRefused("it compares an SSD experiment (storage: ssd, graph_from) "
                               "with its source's modelled disk records")
    sectors = ws.storage["sectors_per_node"]
    measured_dir = cfg.results_dir / "pareto"
    source = Path("results") / cfg.graph_from
    modelled_dir, source_pareto = source / "disk", source / "pareto"
    if not modelled_dir.exists():
        raise DiskCheckRefused(f"no modelled disk records in {modelled_dir}")
    changed = uncommitted([modelled_dir, source_pareto])
    if changed:
        raise DiskCheckRefused(f"uncommitted changes in {source}: {changed[:5]}")
    config = rec.resolved(cfg)
    names = sorted({p.stem.split("_", 1)[1] for p in measured_dir.glob("*_*.json")
                    if not p.stem.startswith(("curve_", "vs_rule_", "tail_"))})
    if not names:
        raise DiskCheckRefused(f"no pareto records in {measured_dir}; run pareto first")
    curves = {name: _load(measured_dir / f"curve_{name}.json") for name in names}
    timings = {c.get("timings_id") for c in curves.values() if c and "timings_id" in c}
    if len(timings) > 1:
        raise DiskCheckRefused(f"{measured_dir} holds curves of {len(timings)} pareto runs")
    modelled_points = _disk_points(modelled_dir / "disk_curves.csv")
    out = []
    for target in cfg.curve_targets:
        for name in names:
            m = _load(measured_dir / f"{target}_{name}.json")
            if m is None:
                continue
            if m.get("config") != config:
                raise DiskCheckRefused(f"{measured_dir / f'{target}_{name}.json'} was made "
                                       "with another config")
            d_path = modelled_dir / f"{target}_{name}.json"
            d = _load(d_path)
            timed = "ms_at_target" in m  # oracles are counted only
            reads = None if _finite(m.get("exp_at_target")) is None else \
                float(m["exp_at_target"]) * sectors
            d_reads, d_cpu = (None, None) if d is None else (
                _finite(d.get("reads_at_target")), _finite(d.get("cpu_ms_at_target")))
            source_curve = _load(source_pareto / f"curve_{name}.json")
            record = dict(
                experiment=cfg.name, kind=STEP, target=target, policy=name,
                timed=timed, counted_only=not timed,
                measured_ms=_finite(m.get("ms_at_target")),
                modelled_ms=None if d is None else _finite(d.get("disk_ms_at_target")),
                modelled_cpu_ms=d_cpu,
                ratio=_ratio(m.get("ms_at_target"),
                             None if d is None else d.get("disk_ms_at_target")),
                measured_reads=reads, modelled_reads=d_reads,
                reads_ratio=_ratio(reads, d_reads),
                implied_read_ms=(None if not timed or reads is None or not reads or
                                 d_cpu is None or _finite(m.get("ms_at_target")) is None
                                 else (float(m["ms_at_target"]) - d_cpu) / reads),
                t_read_ms=ws.storage["t_read_ms"],
                modelled_t_read_ms=None if d is None else d.get("t_read_ms"),
                sectors_per_node=sectors,
                target_in_range=m.get("target_in_range"),
                modelled_target_in_range=None if d is None else d.get("target_in_range"),
                bracket=m.get("bracket"), modelled_bracket=None if d is None else d.get(
                    "bracket"),
                same_ladder=(_knobs(curves.get(name)) == _knobs(source_curve)
                             if source_curve is not None else None),
                points=_points(curves[name], modelled_points.get(name, {}))
                if curves.get(name) and timed else None,
                measured_record=str(measured_dir / f"{target}_{name}.json"),
                measured_git_sha=m.get("git_sha"), measured_git_dirty=m.get("git_dirty"),
                measured_timings_id=(curves.get(name) or {}).get("timings_id"),
                modelled_record=str(d_path), modelled_found=d is not None,
                modelled_git_sha=None if d is None else d.get("git_sha"),
                modelled_committed_in=committed_in(d_path) if d is not None else None,
                note="point estimates of two runs (not paired, no interval)")
            ws.record(cfg.results_dir / STEP, f"{target}_{name}", **record)
            out.append(record)
    return out
