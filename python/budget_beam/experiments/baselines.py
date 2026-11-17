"""The authors' DARTH, DARTH+ and LAET against their own plain HNSW (tasks B1, B2, B3).

Everything runs in the authors' code (the DARTH repository at the pinned
commit, which ships DARTH+, LAET and the plain baseline), built outside our
core by `scripts/build_baselines.sh`:
1. export base, train, half A and half B (`data/export.py`, as
   `scripts/export_fvecs.py --halves`) and link them under the names their
   loader opens;
2. per row (`official/rows.py`: a method at one efSearch), their pipeline
   builds HNSW (M 16, efConstruction 200, shared by all rows), trains on our
   training queries, takes half A as its validation split (LAET tunes its
   multiplier there) and searches half B; a pipeline that would not fit in
   memory (`official/memory.py`) is not started and its row is recorded as
   refused;
3. our driver reruns their searches with the saved models on half B, single
   thread: a counting pass, then timed passes in a rotated order. Its ids must
   equal the pipelines' ids, and their printed recall must equal ours under
   their definition;
4. their plain HNSW is sampled at integer efSearch values bracketing every
   official run's recall and every target (`official/ladder.py`), timed in the
   same passes, and read at exactly equal recall (`official/matched.py`).
Only ratios within their codebase and distance counts leave this step;
milliseconds are never compared with ours. Records: results/<exp>/baselines/,
one set per row; `plain_hnsw_*` and `setup` only from a run that includes the
B1/B2 rows (darth and laet), so running another row leaves them as they are.
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from ..config import data_dir
from ..data.export import export_bundle
from ..data.vecs import read_vecs
from ..evaluate import Resamples
from ..official import authors, matched, memory, report, rows as baseline_rows
from ..official.driver import DriverRun, run_driver
from ..official.external import load_build
from ..official.ladder import plan_ladder
from ..official.runs import load_records, official_runs, refused_record, row_fields
from .ladders import BracketError

# The only k the export, the authors' pipelines and the driver are checked at.
BASELINES_K = 10


def _clean(value):
    """NaN (a cost the curve does not reach) is stored as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _probe(row, build, layout, index, work, targets, counts, k, threads, key, limit,
           saved_only=False):
    """The memory estimate of one row's pipeline, from two small runs of it
    (saved_only: from saved probes, or None if there are none)."""
    probes = []
    for small in memory.probe_counts(counts):
        out = work / row.name / f"memory_probe_{small['train']}"
        args = authors.pipeline_args(row.method, layout, index, out, targets, small, k,
                                     threads, row.settings(), "probe")
        if saved_only and not authors.is_cached(args, out, key, index):
            return None
        probes.append((small, authors.execute(
            build.binary(authors.BINARIES[row.method]),
            f"{row.name} memory probe, {small['train']} training queries", args, out, key,
            index)))
    return memory.estimate(row.method, probes, counts, limit)


def _pipeline_info(p) -> dict:
    return {"reused": p.reused, "seconds": p.seconds, "returncode": p.returncode,
            "peak_rss_bytes": p.peak_rss_bytes, "args": p.args,
            "metrics": p.tagged("METRICS"), "train": p.tagged("TRAIN"),
            "generate": p.tagged("GENERATE"), "intervals": p.tagged("INTERVALS"),
            "laet_training": p.tagged("LAET_TRAINING"),
            "refused": {str(t): msg for t, msg in p.failures.items()}}


def run_baselines(ws, rows=None, memory_gb: float | None = None) -> list[dict]:
    cfg = ws.config
    kind, _ = cfg.graph_spec
    if kind != "hnsw":
        raise ValueError("the authors' DARTH and LAET run on HNSW; use an HNSW experiment")
    if cfg.k != BASELINES_K:
        raise ValueError(f"the baselines step runs at k = {BASELINES_K} only (config k = "
                         f"{cfg.k}): the export and the authors' pipelines are not checked at "
                         "other k (DECISIONS 54, docs/BASELINES.md)")
    selected = baseline_rows.select(rows)
    build = load_build()
    targets, k, reps = tuple(cfg.curve_targets), cfg.k, cfg.timing["reps"]
    picked = ws.half_b[: cfg.timing["max_queries"]]
    work = data_dir() / cfg.name / "baselines"
    out_dir = cfg.results_dir / "baselines"

    bundle = ws.bundle
    export = export_bundle(bundle, data_dir() / f"{bundle.name}_fvecs",
                           {"half_a": ws.half_a, "half_b": picked})
    paths = export["paths"]
    kth_b, gt_b = bundle.kth_test[picked].copy(), bundle.gt_test[picked].copy()
    counts = {"train": len(bundle.train), "half_a": len(ws.half_a), "half_b": len(picked)}
    del bundle
    if hasattr(ws, "release_bundle"):
        ws.release_bundle()  # their pipelines hold the vectors twice; we read files from here
    queries_b = read_vecs(paths["half_b"])

    layout = authors.make_layout(work / "authors", paths)
    index = work / f"hnsw_M{authors.INDEX['M']}_efC{authors.INDEX['efConstruction']}.index"
    threads = cfg.threads or os.cpu_count()
    data_key = hashlib.sha256(json.dumps(export["digests"], sort_keys=True).encode()).hexdigest()
    limit = memory.budget(memory_gb)
    pipelines, refused, estimates = {}, {}, {}
    for row in selected:
        out = work / row.name
        args = authors.pipeline_args(row.method, layout, index, out, targets, counts, k,
                                     threads, row.settings(), row.name)
        try:
            cached = authors.is_cached(args, out, data_key, index)
            estimates[row.name] = _probe(row, build, layout, index, work, targets, counts, k,
                                         threads, data_key, limit, saved_only=cached)
            if not cached:
                if not estimates[row.name]["fits"]:
                    refused[row.name] = estimates[row.name]["reason"]
                    print(f"baselines: {row.name} refused: {refused[row.name]}")
                    continue
            pipelines[row.name] = authors.run_pipeline(
                build.binary(authors.BINARIES[row.method]), row.name, args, out, data_key,
                targets, index)
        except RuntimeError as err:
            refused[row.name] = f"the pipeline did not finish: {err}"
            print(f"baselines: {row.name} refused: {refused[row.name]}")
    official, info = official_runs(pipelines, selected, targets, work)

    common = {"experiment": cfg.name, "source": build.source(),
              "rows_in_run": [row.name for row in selected]}
    failed = []

    def write(name, record):
        ws.record(out_dir, name, **_clean(record))

    def row_setup(row, **fields):
        return {"kind": "baselines_row_setup", **row_fields(row), **common,
                "refused": refused.get(row.name), "memory": estimates.get(row.name),
                "memory_budget_bytes": limit["bytes"], "queries": counts,
                "threads_pipelines": threads, **fields}

    for row in selected:
        if row.name in refused:  # every target keeps a record, with the reason
            for target in targets:
                write(f"{row.name}_{target}", {**refused_record(
                    row, target, refused[row.name], estimates.get(row.name)), **common})
            write(f"setup_{row.name}", row_setup(row, pipeline=None))
    if not official:
        return load_records(out_dir)

    driver = build.binary("driver")
    rounds = {"n": 0}

    def drive(runs, tag, passes):
        return run_driver(driver, index, paths["half_b"], paths["gt_half_b"], k, runs,
                          work / "driver" / tag, passes)

    def recall_of(result):
        return report.recalls(result.ids, queries_b, paths["base"], kth_b, gt_b)

    first = drive(official, "official_count", 0)
    levels = list(targets)
    for (name, target), entry in info.items():
        if "run" not in entry:
            continue
        result = first[entry["run"].name]
        prefix = work / name / f"{name}-target{authors.target_text(target)}.ivecs"
        entry["ids_match_pipeline"] = bool(np.array_equal(result.ids, read_vecs(prefix)))
        tie, theirs = recall_of(result)
        entry["recall_agrees"] = bool(abs(theirs.mean() - float(entry["pipeline"]["recall"]))
                                      < 1e-9)
        if not (entry["ids_match_pipeline"] and entry["recall_agrees"]):
            raise RuntimeError(f"{name} at {target}: the driver does not reproduce the "
                               f"authors' pipeline (see {work / 'driver'})")
        levels.append(float(tie.mean()))

    def plain_recall_at(efs):
        rounds["n"] += 1
        got = drive([DriverRun(f"plain_{ef}", "baseline", ef) for ef in efs],
                    f"plan_{rounds['n']}", 0)
        return {ef: float(recall_of(got[f"plain_{ef}"])[0].mean()) for ef in efs}

    plan = plan_ladder(plain_recall_at, levels, list(cfg.search.fixed_efs), k, cfg.grid[-1])
    efs = np.array(plan["ladder"])
    runs = official + [DriverRun(f"{mode}_{ef}", mode, int(ef))
                       for mode in ("baseline", "faiss") for ef in efs]
    print(f"baselines: timing {len(runs)} runs x {reps} passes on {len(picked)} half-B "
          f"queries, single thread (the authors' searches; rows {sorted(pipelines)})")
    timed = drive(runs, "timed", reps)

    plain_recall = np.stack([recall_of(timed[f"baseline_{ef}"])[0] for ef in efs])
    plains = {mode: matched.ladder_curve(
        plain_recall, np.stack([timed[f"{mode}_{ef}"].ndist for ef in efs]),
        np.stack([timed[f"{mode}_{ef}"].pass_seconds for ef in efs])) for mode in
        ("baseline", "faiss")}
    identical = all(np.array_equal(timed[f"baseline_{ef}"].ids, timed[f"faiss_{ef}"].ids) and
                    np.array_equal(timed[f"baseline_{ef}"].ndist, timed[f"faiss_{ef}"].ndist)
                    for ef in efs)
    common.update(ids_stable_across_passes=all(r.ids_match for r in timed.values()),
                  plain_variants_identical=identical)
    rs = Resamples(len(picked), reps)
    ladder = {"efs": plan["ladder"], "recall_by_ef": plan["recall"],
              "levels": sorted(set(levels)),
              "outside": {str(lv): why for lv, why in plan["outside"].items()}}

    for row in selected:
        if row.name not in pipelines:
            continue
        pipeline = pipelines[row.name]
        for target in targets:
            entry = info[(row.name, target)]
            base = {"kind": "baselines", **row_fields(row), **common,
                    "pipeline_search": entry["pipeline"], "refused": entry["refused"],
                    "tuning": entry.get("tuning"), "pipeline_peak_rss_bytes":
                    pipeline.peak_rss_bytes, "memory": estimates.get(row.name)}
            if "run" not in entry:
                record = {"target": target, "target_in_range": False, **base}
            else:
                result = timed[entry["run"].name]
                tie, theirs = recall_of(result)
                record = {**report.official_record(
                    row.method, target, tie, theirs, result.ndist, result.layer0_ndist,
                    result.pass_seconds, plains, plain_recall, efs, rs), **base,
                    "knob": entry["knob"], "ids_match_pipeline": entry["ids_match_pipeline"],
                    "counts_reproduce": bool(np.array_equal(result.ndist,
                                                            first[entry["run"].name].ndist)),
                    "ours": report.ours_beside(cfg.results_dir, target)}
                if row.driver_mode == "darth_plus":  # inside every timed pass; measured apart
                    record["query_features_share"] = float(
                        result.features_seconds / result.pass_seconds.min())
                if not record["bracket_ok"]:
                    failed.append(f"{row.name} at {target}")
            write(f"{row.name}_{target}", record)
        write(f"setup_{row.name}", row_setup(row, pipeline=_pipeline_info(pipeline),
                                             plain_ladder=ladder))

    if set(baseline_rows.ORIGINAL) <= set(pipelines):
        for target in targets:
            record = {"kind": "baselines_plain", **common,
                      **report.plain_record(target, plains, plain_recall, efs, rs),
                      "ours": report.ours_beside(cfg.results_dir, target)}
            if not record["bracket_ok"]:
                failed.append(f"plain HNSW at {target}")
            write(f"plain_hnsw_{target}", record)
        write("setup", {
            "kind": "baselines_setup", **common, "index": {
                **authors.INDEX, "source": authors.INDEX_SOURCE, "path": str(index),
                "build": pipelines["darth"].tagged("INDEX")},
            "queries": counts, "threads_pipelines": threads,
            "authors_dataset_slot": authors.SLOT, "export_reused": export["reused"],
            "export_digests": export["digests"],
            "pipelines": {name: _pipeline_info(p) for name, p in pipelines.items()},
            "plain_ladder": ladder})
    everything = load_records(out_dir)
    if failed:
        raise BracketError(f"plain HNSW has no point within 0.3 recall points of "
                           f"{', '.join(failed)}", everything)
    return everything
