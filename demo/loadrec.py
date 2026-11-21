"""The recorded `loaded` runs (quiet run 2, Nov 15), copied for the Load Test page (task
B1, schema bb.loadtest/1): one row per results/<exp>/loaded/<level>_<policy>.json, every
value copied from its record, never computed, with its provenance. Measures the records
do not hold are null with the reason "not recorded". Series use the field names and units
of the real-load view (demo/loadview.py).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .loadview import MEASURES, SCHEMA
from .methods import LOADTEST_METHODS, TUNED
from .recorded import clean, source
from .wording import (GRAPH_LABELS, LOADTEST_ENGINE, LOADTEST_KNOB_SOURCE, LOADTEST_LABELS,
                      LOADTEST_OPEN, LOADTEST_RECORDED, TEST_QUERIES)

EXPERIMENTS = ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m")
ROW_FIELDS = ("load", "policy", "target", "workers", "seconds", "seeds", "rate_per_s",
              "fixed_capacity_per_s", "load_gain", "knob", "knob_source", "recall_mean",
              "recall_gap_vs_fixed", "service_ms_mean", "latency_ms_mean", "latency_ms_p50",
              "latency_ms_p99", "p99_spread")
NOT_RECORDED = "not recorded"
NOT_IN_RECORD = ("latency_ms_p95", "latency_ms_p999", "latency_ms_max", "service_ms_p99",
                 "queue_wait_ms_mean", "queue_wait_ms_p99", "throughput_per_s", "overloaded",
                 "per_request")
NO_ONE_SHOT = "not run: the recorded loaded runs had no one-shot row"
HOW = ("each run served rate x 15 s requests at Poisson arrival times; the first 10% were "
       "served but not counted (start-up); latency = finish - scheduled arrival; recall read "
       "from the cached traces at each request's stop, not from the returned answers; each "
       "value is the median over 3 seeds; p99_spread is the min-max of p99 over the seeds")
# Recorded knob sources in plain words (the record's own value stays in knob_source).
PLAIN_SOURCE = {"half A": LOADTEST_KNOB_SOURCE["calibration"],
                "half A, price lowered to match fixed ef's recall on the served requests":
                    "set on the calibration queries, then its price lowered until its recall "
                    "on the served requests is at least fixed ef's"}


def _spread(text):
    """p99_spread "0.66-0.681" as [0.66, 0.681] (parsed, not computed)."""
    try:
        low, high = (float(x) for x in str(text).split("-"))
    except ValueError:
        return None
    return [low, high]


def row(repo: Path, relative: Path) -> dict:
    record, prov = source(repo, relative)
    copied = {f: clean(record.get(f)) for f in ROW_FIELDS}
    out = {**copied, **{f: None for f in NOT_IN_RECORD},
           "reasons": {f: NOT_RECORDED for f in NOT_IN_RECORD},
           "method": record["policy"], "label": LOADTEST_LABELS.get(record["policy"]),
           "tuned": record["policy"] in TUNED, "repeats": record.get("seeds"),
           "knob_source_plain": PLAIN_SOURCE.get(record.get("knob_source"),
                                                 record.get("knob_source")),
           "source": {"path": prov["path"], "made_at": record.get("git_sha"),
                      "committed_in": prov.get("committed_in"), "date": record.get("date"),
                      "chip": record.get("chip"), "changed": prov.get("uncommitted"),
                      "dirty_when_made": record.get("git_dirty")}}
    for f in ROW_FIELDS:
        if copied[f] is None:
            out["reasons"][f] = "the record holds no value"
    return out


def _point(r: dict) -> dict:
    point = {"load": r["load"], "rate_per_s": r["rate_per_s"], "repeats": r["repeats"],
             **{f: r.get(f) for f in MEASURES}, "overloaded_repeats": None,
             "reasons": {f: why for f, why in r["reasons"].items() if f in MEASURES},
             "spread": {f: None for f in MEASURES if f != "overloaded"}}
    point["spread"]["latency_ms_p99"] = _spread(r["p99_spread"])
    point["reasons"]["overloaded_repeats"] = NOT_RECORDED
    point["reasons"]["spread"] = "recorded for p99 only (p99_spread, min-max over the seeds)"
    return point


def experiment(repo: Path, exp: str) -> dict:
    folder = Path("results") / exp / "loaded"
    files = sorted((repo / folder).glob("*.json"))
    rows = [row(repo, folder / f.name) for f in files]
    order = {m: i for i, m in enumerate(LOADTEST_METHODS)}
    rows.sort(key=lambda r: (order.get(r["method"], len(order)), r["load"]))
    present = {r["method"] for r in rows}
    methods = [{"id": m, "label": LOADTEST_LABELS[m], "tuned": m in TUNED,
                "status": "recorded" if m in present else "not run",
                "reason": None if m in present else NO_ONE_SHOT} for m in LOADTEST_METHODS]
    capacity = {m["id"]: {"median_per_s": None, "min_per_s": None, "max_per_s": None,
                          "per_repeat": [], "reason": NOT_RECORDED if m["id"] in present else
                          NO_ONE_SHOT} for m in methods}
    fixed_caps = sorted({r["fixed_capacity_per_s"] for r in rows})
    if len(fixed_caps) == 1:
        capacity["fixed"] = {"median_per_s": fixed_caps[0], "min_per_s": None,
                             "max_per_s": None, "per_repeat": [],
                             "reason": "recorded once (fixed_capacity_per_s); no spread"}
    series = {m["id"]: [_point(r) for r in rows if r["method"] == m["id"]] for m in methods}
    first = rows[0] if rows else {}
    return {"experiment": exp, "graph": GRAPH_LABELS.get(exp, exp),
            "target": first.get("target"), "workers": first.get("workers"),
            "seconds": first.get("seconds"), "fixed_capacity_per_s": fixed_caps[0]
            if len(fixed_caps) == 1 else None, "methods": methods, "capacity": capacity,
            "rows": rows,
            "open_loop": {"label": LOADTEST_OPEN, "x": ["load", "rate_per_s"],
                          "levels": sorted({r["load"] for r in rows}), "series": series,
                          "series_reasons": {m["id"]: NO_ONE_SHOT for m in methods
                                             if m["id"] not in present}},
            "closed_loop": None,
            "closed_loop_reason": "not run: the recorded loaded runs were open loop only"}


def _signature(repo: Path) -> tuple:
    return tuple((str(p), p.stat().st_mtime_ns) for e in EXPERIMENTS
                 for p in sorted((repo / "results" / e / "loaded").glob("*.json")))


@lru_cache(maxsize=4)
def _recorded(repo: Path, signature: tuple) -> dict:
    return {"schema": SCHEMA, "kind": "recorded", "label": LOADTEST_RECORDED,
            "labels": {"source": LOADTEST_RECORDED, "engine_only": LOADTEST_ENGINE,
                       "queries": TEST_QUERIES, "open_loop": LOADTEST_OPEN},
            "how": HOW, "units": {"latency": "ms", "rate": "requests per second",
                                  "recall": "fraction",
                                  "load": "fraction of fixed ef's capacity"},
            "experiments": [experiment(repo, e) for e in EXPERIMENTS]}


def recorded(repo: Path) -> dict:
    """The whole recorded block (cached while the record files are unchanged)."""
    return json.loads(json.dumps(_recorded(repo, _signature(repo))))
