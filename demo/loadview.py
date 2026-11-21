"""The Load Test page's data (task B1, schema bb.loadtest/1): the view of one real-load
run (from its run.json only, never the npz files) and the list of runs.

Shared with the recorded rows (demo/loadrec.py): the measure names and units of
loadmeasure.MEASURES (ms, requests per second, recall as a fraction), points ordered by
load (x as `load`, the fraction of fixed ef's capacity, and `rate_per_s`) or by users,
`spread` = [min, max] over repeats, and a null value always beside its reason in
`reasons`. A point's value is the median over its repeats; nothing else is computed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .methods import LOADTEST_METHODS, TUNED
from .wording import GRAPH_LABELS, LOADTEST_LABELS

SCHEMA = "bb.loadtest/1"
NOT_RUN = "not run"
# The measure fields, shared by real-load runs (demo/loadmeasure.py) and recorded rows
# (demo/loadrec.py): ms, requests per second, recall as a fraction.
MEASURES = ("rate_per_s", "throughput_per_s", "latency_ms_mean", "latency_ms_p50",
            "latency_ms_p95", "latency_ms_p99", "latency_ms_p999", "latency_ms_max",
            "service_ms_mean", "service_ms_p99", "queue_wait_ms_mean", "queue_wait_ms_p99",
            "recall_mean", "recall_gap_vs_fixed", "overloaded")


def _alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


def effective_status(doc: dict) -> tuple[str, str | None]:
    """A run.json still "running" whose process is gone was interrupted: incomplete."""
    if doc.get("status") == "running" and not _alive(doc.get("pid")):
        return "incomplete", "interrupted: the runner stopped before the end"
    return doc.get("status"), doc.get("status_reason")


def median_point(runs: list[dict], base: dict) -> dict:
    """The median over repeats of every measure and its [min, max] spread."""
    point = {**base, "repeats": len(runs), "reasons": {}, "spread": {}}
    for f in MEASURES:
        values = [r["measures"].get(f) for r in runs]
        if f == "overloaded":
            flags = [v for v in values if v is not None]
            point[f] = bool(any(flags)) if flags else None
            point["overloaded_repeats"] = sum(bool(v) for v in flags) if flags else None
            if not flags:
                point["reasons"][f] = _reason(runs, f)
            continue
        numbers = [float(v) for v in values if v is not None]
        if not numbers:
            point[f], point["spread"][f] = None, None
            point["reasons"][f] = _reason(runs, f)
            continue
        point[f] = float(np.median(numbers))
        point["spread"][f] = [min(numbers), max(numbers)]
    return point


def _reason(runs: list[dict], field: str) -> str:
    for r in runs:
        if field in r.get("reasons", {}):
            return r["reasons"][field]
    return NOT_RUN


def empty_point(base: dict, why: str) -> dict:
    return {**base, "repeats": 0, **{f: None for f in MEASURES}, "overloaded_repeats": None,
            "spread": {f: None for f in MEASURES if f != "overloaded"},
            "reasons": {f: why for f in MEASURES}}


def method_list(doc: dict) -> list[dict]:
    """Every planned method in the app's order, with its label, knobs and status."""
    planned = doc["plan"]["methods"]
    out = []
    for mid in LOADTEST_METHODS:
        if mid not in planned:
            continue
        m = doc["methods"].get(mid) or {"status": "skipped", "reason": NOT_RUN}
        out.append({"id": mid, "label": LOADTEST_LABELS[mid], "tuned": mid in TUNED,
                    "status": m.get("status"), "reason": m.get("reason"),
                    "knob": m.get("knob"), "knob_calibration": m.get("knob_calibration"),
                    "knob_moved": m.get("knob_moved"), "knob_source": m.get("knob_source"),
                    "cap": m.get("cap"), "load_gain": m.get("load_gain")})
    return out


def capacity_block(doc: dict, methods: list[dict]) -> dict:
    out = {}
    for m in methods:
        values = [c["per_s"] for c in doc.get("capacity", {}).get(m["id"], [])]
        if not values:
            out[m["id"]] = {"median_per_s": None, "min_per_s": None, "max_per_s": None,
                            "per_repeat": [], "reason": m["reason"] or NOT_RUN}
            continue
        out[m["id"]] = {"median_per_s": float(np.median(values)), "min_per_s": min(values),
                        "max_per_s": max(values), "per_repeat": values, "reason": None}
    return out


def _series(doc: dict, methods: list[dict], kind: str, key: str, settings) -> dict:
    rates = doc.get("open_loop_rates_per_s") or {}
    series = {}
    for m in methods:
        points = []
        for s in settings:
            base, rate = {key: s}, None
            if kind == "open_loop":
                rate = rates.get(str(s))
                base["rate_per_s"] = rate
            runs = [r for r in doc["runs"] if r["kind"] == kind and r["method"] == m["id"]
                    and r[key] == s]
            if not runs:
                why = m["reason"] if m["status"] != "run" else NOT_RUN
                point = empty_point(base, why)
                if kind == "open_loop" and rate is not None:
                    point["rate_per_s"] = rate
                    point["reasons"].pop("rate_per_s")
                points.append(point)
                continue
            point = median_point(runs, base)
            if kind == "open_loop":
                point["rate_per_s"] = rate
            points.append(point)
        series[m["id"]] = points
    return series


def quiet_summary(check: dict) -> dict:
    keep = ("when", "time", "power_source", "on_battery", "low_power_mode", "thermal_warning",
            "load_average_1m", "running", "ok_to_start", "not_ok_because")
    return {**{k: check.get(k) for k in keep},
            "busy_processes": [f"{p['name']} {p['cpu_percent']:.0f}%" for p in
                               check.get("busy_processes") or []]}


def rounded(value, digits: int = 6):
    """Floats to `digits` significant digits (the page view only; run.json keeps all)."""
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return value


def run_view(folder: Path) -> dict:
    """The page view of one run folder (run.json only), floats to 6 significant digits."""
    return rounded(_run_view(folder))


def _run_view(folder: Path) -> dict:
    doc = json.loads((folder / "run.json").read_text())
    status, reason = effective_status(doc)
    methods = method_list(doc)
    plan = doc["plan"]
    runs = [{"n": r["n"], "kind": r["kind"], "method": r["method"], "load": r["load"],
             "clients": r["clients"], "repeat": r["repeat"], "quiet_check": r["quiet_check"],
             "overloaded": r["measures"].get("overloaded"),
             "overloaded_because": r["measures"].get("overloaded_because"),
             "measures": {f: r["measures"].get(f) for f in MEASURES},
             "counts": {f: r["measures"].get(f) for f in ("n_requests", "n_counted",
                                                          "window_seconds")},
             "queue_wait_ms_thirds": [r["measures"].get("queue_wait_ms_first_third"),
                                      r["measures"].get("queue_wait_ms_last_third")],
             "reasons": r["reasons"], "checks": r["checks"],
             "latency_quantiles_ms": r["latency_quantiles_ms"]} for r in doc["runs"]]
    how = doc["how"]
    return {"schema": SCHEMA, "kind": "real_load", "experiment": doc["experiment"],
            "graph": GRAPH_LABELS.get(doc["experiment"], doc["experiment"]),
            "run_id": doc["run_id"], "status": status, "status_reason": reason,
            "failed_check": doc.get("failed_check"), "date": doc.get("date"),
            "started": doc.get("started"), "finished": doc.get("finished"),
            "commit": doc.get("git_sha"), "dirty": doc.get("git_dirty"), "chip": doc.get("chip"),
            "label": doc["label"], "quiet": doc.get("quiet"),
            "labels": {"source": doc["label"], "engine_only": how["engine_only"],
                       "engine_only_closed": how["engine_only_closed"],
                       "queries": how["queries"], "open_loop": how["open_loop"],
                       "closed_loop": how["closed_loop"],
                       "target": f"each method set for {how['target']:g} mean recall on the "
                                 "test queries; the adaptive methods at least as accurate as "
                                 "fixed ef on the requests served",
                       "workers": f"{how['workers']} search threads"},
            "target": how["target"], "workers": how["workers"], "k": how["k"],
            "n_test_queries": how["n_test_queries"], "order_note": how.get("order_note"),
            "units": {"latency": "ms", "rate": "requests per second", "recall": "fraction",
                      "load": "fraction of fixed ef's capacity"},
            "plan": {k: plan[k] for k in ("levels", "clients", "warmup", "seconds",
                                          "closed_seconds", "repeats", "idle")},
            "methods": methods, "capacity": capacity_block(doc, methods),
            "fixed_capacity_per_s": doc.get("fixed_capacity_per_s"),
            "open_loop": {"label": how["open_loop"], "x": ["load", "rate_per_s"],
                          "levels": plan["levels"],
                          "series": _series(doc, methods, "open_loop", "load", plan["levels"])},
            "closed_loop": {"label": how["closed_loop"], "x": ["clients"],
                            "clients": plan["clients"],
                            "series": _series(doc, methods, "closed_loop", "clients",
                                              plan["clients"])},
            "latency_quantile_probabilities": "0 to 1 in 101 steps (0, 0.01, ..., 1)",
            "runs": runs, "quiet_checks": [quiet_summary(c) for c in doc["quiet_checks"]],
            "warm_up": doc.get("warm_up")}


def list_runs(root: Path, name, run_id) -> list[dict]:
    """Every run folder under root/<exp>/<run_id>/ with a run.json (names matching the
    given patterns only), newest first."""
    out = []
    if not root.is_dir():
        return out
    for exp in sorted(p for p in root.iterdir() if p.is_dir() and name.match(p.name)):
        for folder in sorted(p for p in exp.iterdir() if p.is_dir() and run_id.match(p.name)):
            file = folder / "run.json"
            if not file.is_file():
                continue
            doc = json.loads(file.read_text())
            status, reason = effective_status(doc)
            plan = doc.get("plan", {})
            out.append({"exp": exp.name, "graph": GRAPH_LABELS.get(exp.name, exp.name),
                        "run_id": folder.name, "date": doc.get("date"),
                        "started": doc.get("started"), "commit": doc.get("git_sha"),
                        "dirty": doc.get("git_dirty"), "status": status,
                        "status_reason": reason, "quiet": doc.get("quiet"),
                        "label": doc.get("label"),
                        "methods": [m for m in plan.get("methods", [])
                                    if doc.get("methods", {}).get(m, {}).get("status") == "run"],
                        "methods_planned": plan.get("methods", []),
                        "levels": plan.get("levels"), "clients": plan.get("clients"),
                        "n_runs": len(doc.get("runs", []))})
    return sorted(out, key=lambda r: (r["started"] or "", r["exp"]), reverse=True)
