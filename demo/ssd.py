"""Task K1-b: the app's data for an SSD experiment (`storage: ssd`, DECISIONS 69).

msmarco1m_vamana_ssd searches msmarco1m_vamana's graph with the same traces, models and
half-A knobs; only its timed passes read every expanded node's record from the SSD.
So every counted field of its export, groups and replays must equal msmarco1m_vamana's
exactly (checked here; a difference stops the run and writes nothing), and every time
field comes from the SSD session (`probe.timed_session`). The tuned one-shot rules are
the source's committed ones, as the SSD run's own tuned_caps_timed read them
(`rules_view`). Sections the SSD experiment has no records for are present with status
"not run for this graph" and the reason (`SECTIONS`), never borrowed from the source.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from .wording import NOT_RUN_FOR_GRAPH, SSD_NOTE, SSD_TIME_LABEL

DISK_CHECK = "disk_check"
# Why each section of the four in-RAM graphs has no SSD counterpart.
SECTIONS = {
    "authors": "the authors' DARTH and LAET search HNSW only; their code was not run on "
               "Vamana or with SSD reads",
    "tuned_pareto": "the V3 tuned rows (tuned/pareto: grid10 and cap256) were not timed with "
                    "SSD reads; this graph's one_shot_cap256 row is from tuned/caps_timed",
    "one_shot_best": "T2b (tuned_caps_timed --best) was not run with SSD reads, so "
                     "one_shot_best has no timed row on this graph",
    "k": "task K (k = 1 and 100) ran on the two HNSW experiments only",
    "holdout": "the holdout step is counted and would repeat msmarco1m_vamana's records "
               "exactly; steps other than pareto, tuned_caps_timed, timed and disk_check are "
               "refused under storage: ssd (DECISIONS 69)",
    "loaded": "the loaded step serves through the in-RAM server, which has no SSD path "
              "(DECISIONS 69)",
    "tuned_counted": "the counted half-B ratios of tuned/caps and tuned/best are "
                     "msmarco1m_vamana's records (identical counted work); not copied here",
}
COUNTED_TARGET_KEYS = ("knobs", "price", "oracle", "best_tuned", "aggregates",
                       "fixed_matched", "picks")
QUERY_KEYS = ("test_index", "path", "checkpoints", "rules", "decisions")
GROUP_SKIP = ("time", "at_target")  # timed: from this experiment's own records


class CountedMismatch(RuntimeError):
    """A counted field differs from the source experiment's: nothing is written."""


def is_ssd(cfg) -> bool:
    return getattr(cfg, "storage", None) == "ssd"


def section(name: str) -> dict:
    return {"status": NOT_RUN_FOR_GRAPH, "reason": SECTIONS[name]}


def sections() -> dict:
    return {name: section(name) for name in SECTIONS}


def source_config(cfg):
    """The source experiment's config: the SSD config with its own name, graph_from and
    storage taken away (the fields tuned_caps_timed lets them differ in)."""
    return dataclasses.replace(cfg, name=cfg.graph_from, graph_from=None, storage=None)


def rules_view(ws):
    """The workspace as the source experiment's (same graph, traces and models), so the
    tuned rivals' committed rules are read from the source's records."""
    return dataclasses.replace(ws, config=source_config(ws.config)) if is_ssd(ws.config) else ws


def storage_block(ws) -> dict | None:
    """What the app shows about the storage: the note, the time label, the node file and
    the cache probe made when the workspace opened."""
    st = getattr(ws, "storage", None)
    if not st:
        return None
    keep = ("kind", "file", "block", "sectors_per_node", "stride", "file_bytes", "t_read_ms",
            "t_read_record", "t_read_date", "reused_from", "real", "not_real")
    return {"note": SSD_NOTE, "time_label": SSD_TIME_LABEL,
            **{k: st.get(k) for k in keep}, "cache_probe": st.get("cache_probe"),
            "cache_probe_what": "random node records read twice, uncached, when this "
                                "experiment was opened; the second reads must not come back "
                                "at page-cache speed (ssd_nodes.cache_probe), else it refuses",
            "trace_check_equal": (st.get("trace_check") or {}).get("equal")}


WORDING = ("numbers, booleans, ids and lists compared exactly; strings inside target and "
           "group blocks (labels, rules, notes, reasons) are wording, which changed after the "
           "source files were made (Nov 20), and are not compared; queries' paths and "
           "decision codes are compared exactly")


def counted(x):
    """x without its strings (wording): what a counted comparison holds."""
    if isinstance(x, dict):
        return {k: counted(v) for k, v in x.items() if not isinstance(v, str)}
    if isinstance(x, (list, tuple)):
        return [counted(v) for v in x]
    return x


def _differ(ours, theirs, where: str, out: list, exact: bool = False) -> None:
    if (ours != theirs) if exact else (counted(ours) != counted(theirs)):
        out.append(where)


def check_export(doc: dict, source: dict | None) -> dict:
    """Every counted field of an SSD export equals the source experiment's export."""
    if source is None:
        raise CountedMismatch("no source export to compare with; build the source "
                              "experiment's export first")
    bad: list = []
    _differ(doc["meta"]["random"].get("test_indices"),
            source["meta"]["random"].get("test_indices"), "meta.random", bad)
    _differ(sorted(doc["targets"]), sorted(source["targets"]), "targets", bad)
    for key, t in doc["targets"].items():
        for field in COUNTED_TARGET_KEYS:
            _differ(t.get(field), source["targets"].get(key, {}).get(field),
                    f"targets[{key}].{field}", bad)
    theirs = {q["test_index"]: q for q in source["queries"]}
    _differ(sorted(q["test_index"] for q in doc["queries"]), sorted(theirs), "queries", bad)
    for q in doc["queries"]:
        for field in QUERY_KEYS:
            _differ(q.get(field), theirs.get(q["test_index"], {}).get(field),
                    f"queries[{q['test_index']}].{field}", bad, exact=True)
    if bad:
        raise CountedMismatch(f"counted fields differ from the source export: {bad[:20]}")
    return {"status": "equal", "source": source["meta"]["experiment"],
            "source_git_sha": source["meta"].get("git_sha"),
            "source_date": source["meta"].get("date"),
            "fields": "meta.random, targets[t]." + ", ".join(COUNTED_TARGET_KEYS)
                      + ", queries[]." + ", ".join(QUERY_KEYS), "compared": WORDING}


def check_groups(doc: dict, source: dict | None) -> dict:
    """Every counted field of an SSD groups file equals the source's (members, rows,
    means, counted ratios, representatives); at_target and time are this graph's own."""
    if source is None:
        raise CountedMismatch("no source groups file to compare with")
    bad: list = []
    for field in ("test_index", "need_list", "need_dist", "replay"):
        _differ(doc[field], source[field], field, bad)
    for key, t in doc["targets"].items():
        s = source["targets"].get(key, {})
        for field in t:
            if field != "groups":
                _differ(t[field], s.get(field), f"targets[{key}].{field}", bad)
        for g, block in t["groups"].items():
            theirs = s.get("groups", {}).get(g, {})
            for field in block:
                if field not in GROUP_SKIP:
                    _differ(block[field], theirs.get(field),
                            f"targets[{key}].groups[{g}].{field}", bad)
    if bad:
        raise CountedMismatch(f"counted fields differ from the source groups: {bad[:20]}")
    return {"status": "equal", "source": source["meta"]["experiment"],
            "source_generated": source["meta"].get("generated", {}).get("date"),
            "compared": WORDING}


def check_replay(entry: dict, source: dict | None) -> None:
    if source is None:
        raise CountedMismatch(f"test query {entry['test_index']}: no source replay")
    bad = [f for f in QUERY_KEYS if entry.get(f) != source.get(f)]
    if bad:
        raise CountedMismatch(f"test query {entry['test_index']}: counted fields {bad} "
                              "differ from the source replay; nothing more is written")


# ------------------------------------------------------------------- disk_check block

DISK_FIELDS = ("target", "policy", "target_in_range", "measured_ms", "modelled_ms", "ratio",
               "modelled_cpu_ms", "measured_reads", "modelled_reads", "implied_read_ms",
               "t_read_ms", "same_ladder", "measured_record", "modelled_record",
               "modelled_git_sha", "modelled_committed_in", "note")
DISK_WHAT = ("measured: this experiment's pareto time at exactly the target (every node read "
             "from the SSD, uncached); modelled: msmarco1m_vamana's committed disk record at "
             "the same knobs (in-RAM CPU time plus counted reads times one read measured on "
             "Nov 15, results/ssd/read_4k.json); ratio = measured / modelled; point "
             "estimates of two runs, not paired, no interval")


def disk_check_block(repo: Path, experiment: str) -> dict:
    """The disk_check records, copied, and a summary read off them (ranges of the
    records' own values; the speedup pairs copied from the two pareto-style records)."""
    from .recorded import clean, source
    folder = Path("results") / experiment / DISK_CHECK
    files = sorted((repo / folder).glob("*_*.json"))
    if not files:
        return {"status": NOT_RUN_FOR_GRAPH, "reason": f"no records in {folder}",
                "note": SSD_NOTE}
    rows, made = [], set()
    for path in files:
        record, prov = source(repo, path.relative_to(repo))
        rows.append({**{k: clean(record.get(k)) for k in DISK_FIELDS}, "source": prov})
        made.add(record.get("git_sha"))
    timed = [r for r in rows if r["target_in_range"] and r["ratio"] is not None]
    speedups = []
    for r in timed:
        if r["policy"] == "fixed":
            continue
        measured, _ = source(repo, Path(r["measured_record"]))
        modelled, _ = source(repo, Path(r["modelled_record"]))
        a = (measured or {}).get("time_speedup") or [None]
        b = (modelled or {}).get("disk_speedup_vs_fixed") or [None]
        if a[0] is not None and b[0] is not None:
            speedups.append({"target": r["target"], "policy": r["policy"],
                             "measured_time_speedup": a[0], "modelled_disk_speedup": b[0],
                             "difference": a[0] - b[0]})
    diffs = [abs(s["difference"]) for s in speedups]
    bb = [abs(s["difference"]) for s in speedups if s["policy"] == "budget_beam"]
    ratio = [r["ratio"] for r in timed]
    read = [r["implied_read_ms"] for r in timed if r["implied_read_ms"] is not None]
    summary = {
        "measured_over_modelled": {"min": min(ratio), "max": max(ratio), "rows": len(ratio)},
        "implied_read_ms": {"min": min(read), "max": max(read)},
        "t_read_ms_nov15": timed[0]["t_read_ms"],
        "speedup_difference_max_abs": max(diffs) if diffs else None,
        "speedup_difference_max_abs_budget_beam": max(bb) if bb else None,
        "speedup_pairs": speedups,
        "speedup_what": "time speedup over fixed ef at exactly the target: measured (this "
                        "experiment's pareto/<t>_<policy>.time_speedup) against modelled "
                        "(msmarco1m_vamana's disk/<t>_<policy>.disk_speedup_vs_fixed); "
                        "difference = measured - modelled"}
    summary["text"] = (
        f"Measured over modelled time: {summary['measured_over_modelled']['min']:.2f} to "
        f"{summary['measured_over_modelled']['max']:.2f}. A read costs about "
        f"{sum(read) / len(read):.3f} ms in this run ({min(read):.4f} to {max(read):.4f}), "
        f"against {summary['t_read_ms_nov15']:.3f} ms measured on Nov 15. Speedups over "
        f"fixed ef agree with the modelled ones within "
        f"{summary['speedup_difference_max_abs']:.3f} (Budget Beam within "
        f"{summary['speedup_difference_max_abs_budget_beam']:.3f}); "
        f"{sum(s['difference'] < 0 for s in speedups)} of {len(speedups)} measured speedups "
        "are below the modelled ones.")
    return {"status": "available", "folder": str(folder), "made_at": sorted(made),
            "what": DISK_WHAT, "note": SSD_NOTE, "summary": summary, "rows": rows}


