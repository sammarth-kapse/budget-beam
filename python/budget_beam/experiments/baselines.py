"""The authors' DARTH and LAET against their own plain HNSW (tasks B1, B2).

Everything runs in the authors' code (the DARTH repository at the pinned
commit, which ships LAET and the plain baseline), built outside our core by
`scripts/build_baselines.sh`:
1. export base, train, half A and half B (`data/export.py`, as
   `scripts/export_fvecs.py --halves`) and link them under the names their
   loader opens;
2. their pipelines build HNSW (M 16, efConstruction 200), train on our
   training queries, take half A as their validation split (LAET tunes its
   multiplier there) and search half B;
3. our driver reruns their searches with the saved models on half B, single
   thread: a counting pass, then timed passes in a rotated order. Its ids must
   equal the pipelines' ids, and their printed recall must equal ours under
   their definition;
4. their plain HNSW is sampled at integer efSearch values bracketing every
   official run's recall and every target (`official/ladder.py`), and read at
   exactly equal recall (`official/matched.py`).
Only ratios within their codebase and distance counts leave this step;
milliseconds are never compared with ours. Records: results/<exp>/baselines/.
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
from ..official import authors, matched, report
from ..official.driver import DriverRun, run_driver
from ..official.external import load_build
from ..official.ladder import plan_ladder
from .ladders import BracketError

METHODS = ("darth", "laet")


def _clean(value):
    """NaN (a cost the curve does not reach) is stored as null."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _official_runs(pipelines: dict, targets, folder) -> tuple[list, dict]:
    """Driver runs for every target each pipeline searched; refusals are kept."""
    runs, info = [], {}
    darth, laet = pipelines["darth"], pipelines["laet"]
    intervals = {round(float(f["target"]), 9): f for f in darth.tagged("INTERVALS")}
    threshold = laet.tagged("LAET_TRAINING")[0]["threshold"] if laet.tagged(
        "LAET_TRAINING") else None
    selected, current = {}, None
    for tag, fields in laet.lines:
        if tag == "TARGET":
            current = round(float(fields["recall"]), 9)
            selected[current] = {"tune": []}
        elif tag == "TUNE" and current is not None:
            selected[current]["tune"].append([float(fields["multiplier"]),
                                              float(fields["recall"])])
        elif tag == "SELECTED" and current is not None:
            selected[current].update(multiplier=fields["multiplier"],
                                     validation_recall=float(fields["recall"]))
    for method, run in pipelines.items():
        searched = {round(float(f["target"]), 9): f for f in run.tagged("SEARCH")}
        model = folder / method / f"{method}{authors.MODEL_SUFFIX[method]}"
        ef = authors.SETTINGS[method]["efSearch"][0]
        for target in targets:
            t = round(target, 9)
            entry = {"pipeline": searched.get(t), "refused": next(
                (msg for f, msg in run.failures.items() if abs(f - target) < 1e-9), None)}
            if method == "laet":
                entry["tuning"] = selected.get(t)
            if entry["pipeline"] is None:
                info[(method, target)] = entry
                continue
            name = f"{method}_{authors.target_text(target)}"
            if method == "darth":
                knobs = (authors.target_text(target), intervals[t]["ipi"], intervals[t]["mpi"],
                         model)
                entry["knob"] = {"declared_target": target, "ipi": int(intervals[t]["ipi"]),
                                 "mpi": int(intervals[t]["mpi"])}
            else:
                knobs = (threshold, selected[t]["multiplier"], model)
                entry["knob"] = {"threshold": int(threshold),
                                 "multiplier": float(selected[t]["multiplier"])}
            entry["run"] = DriverRun(name, method, ef, knobs)
            runs.append(entry["run"])
            info[(method, target)] = entry
    return runs, info


def run_baselines(ws) -> list[dict]:
    cfg = ws.config
    kind, _ = cfg.graph_spec
    if kind != "hnsw":
        raise ValueError("the authors' DARTH and LAET run on HNSW; use an HNSW experiment")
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
    pipelines = {}
    for method in METHODS:
        args = authors.pipeline_args(method, layout, index, work / method, targets, counts, k,
                                     threads)
        pipelines[method] = authors.run_pipeline(build.binary(authors.BINARIES[method]), method,
                                                 args, work / method, data_key, targets, index)
    official_runs, info = _official_runs(pipelines, targets, work)

    driver = build.binary("driver")
    rounds = {"n": 0}

    def drive(runs, tag, passes):
        return run_driver(driver, index, paths["half_b"], paths["gt_half_b"], k, runs,
                          work / "driver" / tag, passes)

    def recall_of(result):
        return report.recalls(result.ids, queries_b, paths["base"], kth_b, gt_b)

    first = drive(official_runs, "official_count", 0) if official_runs else {}
    levels = list(targets)
    for (method, target), entry in info.items():
        if "run" not in entry:
            continue
        result = first[entry["run"].name]
        prefix = work / method / f"{method}-target{authors.target_text(target)}.ivecs"
        entry["ids_match_pipeline"] = bool(np.array_equal(result.ids, read_vecs(prefix)))
        tie, theirs = recall_of(result)
        entry["recall_agrees"] = bool(abs(theirs.mean() - float(entry["pipeline"]["recall"]))
                                      < 1e-9)
        if not (entry["ids_match_pipeline"] and entry["recall_agrees"]):
            raise RuntimeError(f"{method} at {target}: the driver does not reproduce the "
                               f"authors' pipeline (see {work / 'driver'})")
        levels.append(float(tie.mean()))

    def plain_recall_at(efs):
        rounds["n"] += 1
        got = drive([DriverRun(f"plain_{ef}", "baseline", ef) for ef in efs],
                    f"plan_{rounds['n']}", 0)
        return {ef: float(recall_of(got[f"plain_{ef}"])[0].mean()) for ef in efs}

    plan = plan_ladder(plain_recall_at, levels, list(cfg.search.fixed_efs), k, cfg.grid[-1])
    efs = np.array(plan["ladder"])
    runs = official_runs + [DriverRun(f"{mode}_{ef}", mode, int(ef))
                            for mode in ("baseline", "faiss") for ef in efs]
    print(f"baselines: timing {len(runs)} runs x {reps} passes on {len(picked)} half-B "
          "queries, single thread (the authors' searches)")
    timed = drive(runs, "timed", reps)

    plain_recall = np.stack([recall_of(timed[f"baseline_{ef}"])[0] for ef in efs])
    plains = {mode: matched.ladder_curve(
        plain_recall, np.stack([timed[f"{mode}_{ef}"].ndist for ef in efs]),
        np.stack([timed[f"{mode}_{ef}"].pass_seconds for ef in efs])) for mode in
        ("baseline", "faiss")}
    identical = all(np.array_equal(timed[f"baseline_{ef}"].ids, timed[f"faiss_{ef}"].ids) and
                    np.array_equal(timed[f"baseline_{ef}"].ndist, timed[f"faiss_{ef}"].ndist)
                    for ef in efs)
    stable = all(r.ids_match for r in timed.values())
    rs = Resamples(len(picked), reps)
    common = {"experiment": cfg.name, "source": build.source(),
              "ids_stable_across_passes": stable, "plain_variants_identical": identical}

    records, failed = [], []
    for (method, target), entry in info.items():
        base = {"kind": "baselines", **common, "settings": authors.SETTINGS[method],
                "pipeline_search": entry["pipeline"], "refused": entry["refused"],
                "tuning": entry.get("tuning")}
        if "run" not in entry:
            record = {"method": method, "target": target, "target_in_range": False, **base}
        else:
            result = timed[entry["run"].name]
            tie, theirs = recall_of(result)
            record = {**report.official_record(
                method, target, tie, theirs, result.ndist, result.layer0_ndist,
                result.pass_seconds, plains, plain_recall, efs, rs), **base,
                "knob": entry["knob"], "ids_match_pipeline": entry["ids_match_pipeline"],
                "counts_reproduce": bool(np.array_equal(result.ndist,
                                                        first[entry["run"].name].ndist)),
                "ours": report.ours_beside(cfg.results_dir, target)}
            if not record["bracket_ok"]:
                failed.append(f"{method} at {target}")
        records.append(_clean(record))
        ws.record(out_dir, f"{method}_{target}", **records[-1])
    for target in targets:
        record = {"kind": "baselines_plain", **common,
                  **report.plain_record(target, plains, plain_recall, efs, rs),
                  "ours": report.ours_beside(cfg.results_dir, target)}
        if not record["bracket_ok"]:
            failed.append(f"plain HNSW at {target}")
        records.append(_clean(record))
        ws.record(out_dir, f"plain_hnsw_{target}", **records[-1])
    setup = {"kind": "baselines_setup", **common, "index": {
        **authors.INDEX, "source": authors.INDEX_SOURCE, "path": str(index),
        "build": pipelines["darth"].tagged("INDEX")},
        "queries": counts, "threads_pipelines": threads, "authors_dataset_slot": authors.SLOT,
        "export_reused": export["reused"], "export_digests": export["digests"],
        "pipelines": {m: {"reused": p.reused, "seconds": p.seconds, "returncode": p.returncode,
                          "args": p.args, "metrics": p.tagged("METRICS"),
                          "train": p.tagged("TRAIN"), "generate": p.tagged("GENERATE"),
                          "intervals": p.tagged("INTERVALS"),
                          "laet_training": p.tagged("LAET_TRAINING"),
                          "refused": {str(t): msg for t, msg in p.failures.items()}}
                      for m, p in pipelines.items()},
        "plain_ladder": {"efs": plan["ladder"], "recall_by_ef": plan["recall"],
                         "levels": sorted(set(levels)),
                         "outside": {str(lv): why for lv, why in plan["outside"].items()}}}
    records.append(_clean(setup))
    ws.record(out_dir, "setup", **records[-1])
    if failed:
        raise BracketError(f"plain HNSW has no point within 0.3 recall points of "
                           f"{', '.join(failed)}", records)
    return records
