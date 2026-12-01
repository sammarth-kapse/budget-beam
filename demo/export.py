"""Writes the demo screen's JSON for one experiment (task D3).

    PYTHONPATH=python ./.venv/bin/python -m demo.export --exp msmarco1m

Reads the experiment's caches (never builds them) and the committed records. Runs
every method at its half-A knob on all half-B queries (counted replays, each stop
checked against the untimed live search), adds fixed ef matched to Budget Beam's
recall on those queries, picks the shown queries by stated rules, and stores those
queries' paths and every method's stops so the screen works before the live server
answers. The recorded block is copied from committed records (`recorded.py`).
For the app's fixed Results page, each stored query is also run once on the
instrumented pass with a clock at every checkpoint (`probe.py`: never the timed
loop; warm caches, this machine, not a quiet run), labelled as such in `meta.probe`.
Writes $BUDGET_BEAM_DATA/demo/<exp>.json and nothing else. No recorded result is timed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.evaluate import summarize
from budget_beam.experiments.setup import ExperimentConfig, load_config
from budget_beam.policies import Outcome
from budget_beam.records import code_state, machine, resolved

from .encode import DESCRIPTION, encode_path, float32_text
from .load import REPO, open_read_only, split_check
from .matched import matched_fixed
from .methods import BEST_TUNED_RULE, LABELS, METHOD_NOTES, METHODS, TUNED, MethodTable
from .picks import PICKS, RANDOM_RULE, pick, random_draws
from .probe import PROBE_RUNS, on_ssd, probe, timed_session
from .recorded import NOTE, recorded
from .ssd import check_export, disk_check_block, is_ssd, sections, storage_block
from . import embedding as EB
from .wording import SSD_NOTE, SSD_TIME_LABEL
from .rules import horizon_scores, oracle_rule, run_rule

STATEMENT = ("left: counted replays at half-A knobs, live search on request; right: copied "
             "from committed records")
DECISION_CODES = ("per checkpoint: 1 = Budget Beam's best score >= its price (continue), "
                  "0 = below it (stop), - = the last checkpoint (the policy is not asked)")
RANDOM_SEED, RANDOM_DRAWS = 0, 12
PROBE_NOTE = ("cumulative time at each checkpoint from the instrumented pass "
              "(TimedSearch.run_instrumented_stages: clocks at every checkpoint, never in the "
              "timed loop), median of {runs} runs per stored query, each rule's runs back to "
              "back after one warm-up, each checkpoint of the path as its own run, measured "
              "once when this export was made: warm caches, this machine, not a quiet run, a "
              "little slower than the timed loop; not a recorded result")
SSD_PROBE_NOTE = ("each rule's whole-query time from the SSD search's instrumented pass "
                  "(SsdTimedSearch.run_instrumented_pass: every expanded node read from the "
                  "SSD file, uncached; no clock at each checkpoint, so stage_us is null and the "
                  "plain path is not probed), median of {runs} runs per stored query, each "
                  "rule's runs back to back after one warm-up, measured once when this export was made: warm cache except "
                  "the node file, which is read uncached from SSD, this laptop; not a quiet "
                  "run; not a recorded result")


def probe_note(session, runs: int) -> str:
    return (SSD_PROBE_NOTE if on_ssd(session) else PROBE_NOTE).format(runs=runs)


def plans_at(table: MethodTable, t: float, runs: dict, i: int) -> tuple[dict, dict]:
    """{method: (curve, knob, schedule, policy)} and {method: stop entry} for query i at
    target t: every run method, matched fixed ef and the oracle as plain searches."""
    plans, stops = {}, {}
    for m, e in table.runnable(t).items():
        spec = table.specs[e.curve]
        plans[m] = (e.curve, e.knob, spec.schedule(e.knob), spec.build(e.knob))
        stops[m] = entry(runs[m], i)
    for m in ("fixed_matched", "oracle"):
        if m in runs:
            size = int(runs[m]["stop"][i])
            plans[m] = ("fixed", size, [size], None)
            stops[m] = entry(runs[m], i)
    return plans, stops


def decisions(best: np.ndarray, price: float, grid: tuple, stops: np.ndarray) -> list[str]:
    """Thresholds the C++ scores at the price, as `BudgetBeam.stops` does, and checks that
    each query's first stop is where the replay and live search stopped."""
    go = best >= np.float32(price)
    first_stop = np.where((~go[:, :-1]).any(1), (~go[:, :-1]).argmax(1), len(grid) - 1)
    if not np.array_equal(np.asarray(grid)[first_stop], stops):
        raise RuntimeError(f"decisions at price {price} do not give Budget Beam's stops")
    return ["".join("1" if g else "0" for g in row[:-1]) + "-" for row in go]


def entry(run: dict, i: int) -> dict:
    out = {"stop": int(run["stop"][i]), "dist": int(run["ndist"][i]),
           "exp": int(run["nexp"][i]), "recall": float(run["recall"][i]),
           "calls": int(run["calls"][i]) if "calls" in run else 0}
    return out


def aggregate(run: dict, target: float) -> dict:
    out = summarize(Outcome(run["recall"].astype(np.float32), run["ndist"].astype(np.float64),
                            run["nexp"].astype(np.float64)), target)
    out["model_calls_mean"] = float(run["calls"].mean()) if "calls" in run else 0.0
    return out


def target_runs(ws, table: MethodTable, t: float, rows: np.ndarray, traces) -> dict:
    """{method: per-query run} at target t; methods with nothing to run are absent."""
    runs: dict = {}
    by_curve: dict = {}
    for method, e in table.runnable(t).items():
        key = (e.curve, e.knob)
        if key not in by_curve:
            by_curve[key] = run_rule(ws, table.specs[e.curve], e.knob, rows, traces)
        runs[method] = by_curve[key]
    bb = table.entries[t]["budget_beam"]
    block, matched = matched_fixed(ws, table.specs["fixed"], rows, traces, runs, t,
                                   bb.in_range)
    if matched is not None and bb.in_range:  # nothing to match where Budget Beam misses t
        runs["fixed_matched"] = matched
    runs["oracle"] = oracle_rule(ws, traces, table.oracle[t]["price"])
    runs["oracle"]["calls"] = np.zeros(len(rows), np.int64)
    return {"runs": runs, "matched": block}


def _meta(ws, cfg: ExperimentConfig, n: int, split: dict, files: dict, table) -> dict:
    config = resolved(cfg)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    caches = {name: {"path": os.path.relpath(path, data_dir()), "bytes": path.stat().st_size}
              for name, path in files.items()}
    return {"experiment": cfg.name, "dataset": dict(cfg.dataset),
            "graph": {"kind": ws.graph.kind, **ws.graph.meta},
            "n_base": int(ws.bundle.base.shape[0]), "dim": int(ws.bundle.base.shape[1]),
            "k": cfg.k, "grid": list(cfg.grid), "horizons": list(cfg.horizons),
            "targets": list(cfg.curve_targets), "methods": list(METHODS),
            "method_labels": LABELS, "method_notes": METHOD_NOTES, "tuned": list(TUNED), "best_tuned_rule": BEST_TUNED_RULE,
            "rivals_error": table.rivals_error,
            **code_state(), "chip": machine()["chip"], "config_digest": digest,
            "config": config, "queries_from": "half_b", "n": n,
            "half_sizes": {"train": len(ws.bundle.train), "half_a": len(ws.half_a),
                           "half_b": len(ws.half_b)},
            "split_check": split, "statement": STATEMENT, "path_encoding": DESCRIPTION,
            "decision_codes": DECISION_CODES, "recorded_note": NOTE,
            "random": {"seed": RANDOM_SEED, "rule": RANDOM_RULE},
            "units": {"dist": "distance computations", "exp": "node expansions",
                      "recall": "tie-aware recall@k (metrics.py)",
                      "ratio": "Budget Beam's predicted recall gain per extra distance"},
            "caches": caches, "date": date.today().isoformat()}


@dataclass
class Replayed:
    """Every method replayed at its half-A knob on all test queries, per curve target:
    what the export, the replay store (`replays.py`) and their checks share."""
    ws: object
    files: dict
    rows: np.ndarray            # test indices, ascending
    split: dict
    traces: object              # the rows' cached traces
    table: MethodTable
    shown_ratio: np.ndarray     # per-horizon scores, NaN at the last checkpoint
    shown_best: np.ndarray
    runs: dict = field(default_factory=dict)      # target key -> {method: per-query run}
    matched: dict = field(default_factory=dict)   # target key -> matched fixed ef block
    codes: dict = field(default_factory=dict)     # target key -> decision codes per query

    def __post_init__(self):
        k = self.ws.config.k
        self.position = {int(r): i for i, r in enumerate(self.rows)}
        self.hits = np.rint(self.traces.list_recall[:, k:] * k).astype(np.int64)


def replay_targets(cfg: ExperimentConfig, progress=print) -> Replayed:
    """Counted replays of every method at every curve target (each stop checked against
    the untimed live search by `rules.run_rule`) and Budget Beam's decision codes."""
    if cfg.budget_beam:
        raise ValueError(f"budget_beam overrides {cfg.budget_beam}: the demo shows the "
                         "default configuration only")
    ws, files = open_read_only(cfg)
    rows = np.sort(np.asarray(ws.half_b))
    split = split_check(ws, rows)
    traces = ws.test.subset(rows)
    table = MethodTable(ws, progress)
    per_horizon, best = horizon_scores(ws, traces)
    shown_ratio, shown_best = per_horizon.copy(), best.copy()
    shown_ratio[:, -1] = shown_best[:, -1] = np.nan  # the policy is not asked there
    rp = Replayed(ws, files, rows, split, traces, table, shown_ratio, shown_best)
    for t in cfg.curve_targets:
        progress(f"replaying every method at {t} on {len(rows)} test queries")
        key = f"{t}"
        got = target_runs(ws, table, t, rows, traces)
        bb = table.entries[t]["budget_beam"]
        rp.codes[key] = decisions(best, bb.knob, tuple(cfg.grid),
                                  got["runs"]["budget_beam"]["stop"])
        rp.runs[key], rp.matched[key] = got["runs"], got["matched"]
    return rp


def query_entry(rp: Replayed, session, test_index: int, runs: int = PROBE_RUNS) -> dict:
    """One test query as the export stores it: path, checkpoints, every method's stop
    and Budget Beam's decisions per target, and the instrumented probe (`runs` rounds)."""
    ws, traces, k = rp.ws, rp.traces, rp.ws.config.k
    grid = tuple(ws.config.grid)
    i = rp.position[test_index]
    q = {"test_index": test_index,
         "path": encode_path(rp.hits[i], traces.list_work[i, k:, 0],
                             traces.list_work[i, k:, 1], k),
         "checkpoints": {"dist": traces.work[i, :, 0].tolist(),
                         "exp": traces.work[i, :, 1].tolist(),
                         "hits": np.rint(traces.recall[i] * k).astype(int).tolist(),
                         "ratio": [float32_text(r) for r in rp.shown_ratio[i]],
                         "best": float32_text(rp.shown_best[i])},
         "rules": {}, "decisions": {}}
    vector = ws.bundle.test[[test_index]]
    got = probe(session, grid, vector, {}, {}, traces.work[i], runs=runs)
    q["probe"] = {"path": got["path"], "targets": {}}
    for note in ("path_reason", "path_note"):
        if note in got:
            q["probe"][note] = got[note]
    for key, by_method in rp.runs.items():
        q["rules"][key] = {m: (entry(by_method[m], i) if m in by_method else None)
                           for m in METHODS}
        q["decisions"][key] = rp.codes[key][i]
        plans, stops = plans_at(rp.table, float(key), by_method, i)
        q["probe"]["targets"][key] = probe(session, grid, vector, plans, stops,
                                           traces.work[i], runs=runs, path=False)["methods"]
    return q


def build(cfg: ExperimentConfig, repo: Path = REPO, progress=print) -> dict:
    rp = replay_targets(cfg, progress)
    ws, rows, table = rp.ws, rp.rows, rp.table
    source_of = cfg.graph_from if is_ssd(cfg) else None
    emb = EB.sections(repo, cfg.name, ws.graph.kind) if EB.is_embedding(cfg) else None
    targets = {}
    for t in cfg.curve_targets:
        key = f"{t}"
        runs = rp.runs[key]
        bb = table.entries[t]["budget_beam"]
        targets[key] = {
            "knobs": table.describe(t), "price": bb.knob, "oracle": table.oracle[t],
            "best_tuned": table.best_tuned(t),
            "aggregates": {m: aggregate(r, t) for m, r in runs.items()},
            "fixed_matched": rp.matched[key],
            "picks": pick(runs.get("fixed_matched"), runs["budget_beam"], rows),
            "recorded": recorded(repo, cfg.name, t, source_of, emb)}
    shown = random_draws(rows, RANDOM_SEED, RANDOM_DRAWS)
    for t in targets.values():
        shown += [p["test_index"] for p in t["picks"].values() if p]
    session = timed_session(ws, cfg.k, cfg.grid[-1])
    progress(f"timing {len(set(shown))} stored queries on the instrumented pass")
    queries = [query_entry(rp, session, test_index) for test_index in sorted(set(shown))]
    meta = _meta(ws, cfg, len(rows), rp.split, rp.files, table)
    meta["random"]["test_indices"] = shown[:RANDOM_DRAWS]
    meta["picks"] = list(PICKS)
    meta["probe"] = {"runs": PROBE_RUNS, "note": probe_note(session, PROBE_RUNS),
                     "units": "microseconds"}
    doc = {"meta": meta, "targets": targets, "queries": queries}
    if source_of:
        add_ssd(doc, ws, repo, source_of)
    if emb is not None:  # task UI-EB: another embedding, Results only, never paired
        EB.add_meta(meta, ws, repo)
    return doc


def add_ssd(doc: dict, ws, repo: Path, source_of: str) -> None:
    """An SSD experiment's export (task K1-b): its note, storage and cache probe, the
    sections it has no records for, its disk_check block, and the check that every counted
    field equals the source experiment's export (else nothing is written)."""
    meta = doc["meta"]
    meta.update(storage=storage_block(ws), note=SSD_NOTE, time_label=SSD_TIME_LABEL,
                rules_from=source_of, sections=sections())
    doc["disk_check"] = disk_check_block(repo, meta["experiment"])
    path = data_dir() / "demo" / f"{source_of}.json"
    theirs = json.loads(path.read_text()) if path.exists() else None
    meta["source_check"] = check_export(doc, theirs)


def write(doc: dict, name: str) -> Path:
    folder = data_dir() / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    path, tmp = folder / f"{name}.json", folder / f".{name}.json.tmp"
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, path)
    return path


def _ratio_text(ratio) -> str:
    if not ratio:
        return "-"
    est, lo, hi = ratio
    return f"{est:.3f}x" + ("" if lo is None else f" [{lo:.3f}, {hi:.3f}]")


def summary(doc: dict) -> str:
    meta = doc["meta"]
    lines = [f"{meta['experiment']}: all {meta['n']} test queries; {STATEMENT}"]
    if meta["rivals_error"]:
        lines.append(f"  tuned rivals not read: {meta['rivals_error']}")
    for key, t in doc["targets"].items():
        outside = [m for m, kn in t["knobs"].items()
                   if kn["curve"] and not (kn["in_range"] and kn["reached"])]
        m = t["fixed_matched"]
        matched = (f"matched fixed ef L = {m['list_size']}" if m["list_size"] else
                   f"matched fixed ef: none (max {m['max_recall_mean']:.4f})")
        picks = ", ".join(f"{n} {'-' if p is None else p['test_index']}"
                          f"{'' if p is None else f' (pool {p['pool']})'}"
                          for n, p in t["picks"].items())
        bb = next(r for r in t["recorded"]["rows"] if r["method"] == "budget_beam")
        time_ratio = bb["time"]["ratio"] if bb.get("time") else None
        lines.append(f"  {key}: {matched}; recorded Budget Beam time "
                     f"{_ratio_text(time_ratio)}; picks {picks}"
                     + (f"; out of range on half A: {', '.join(outside)}" if outside else ""))
    lines.append(f"  {len(doc['queries'])} queries stored with paths and stops")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", required=True, help="experiment name (configs/<exp>.yaml)")
    parser.add_argument("--config", type=Path, help="config file (default configs/<exp>.yaml)")
    args = parser.parse_args(argv)
    config = (args.config.resolve() if args.config else REPO / "configs" / f"{args.exp}.yaml")
    os.chdir(REPO)  # the tuned rivals' records are read from results/ under the repository root
    cfg = load_config(config)
    if cfg.name != args.exp:
        raise SystemExit(f"the config names experiment {cfg.name!r}, not {args.exp!r}")
    start = time.perf_counter()
    doc = build(cfg)
    path = write(doc, cfg.name)
    print(summary(doc))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) in "
          f"{time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
