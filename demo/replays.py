"""The replay store: every test query saved as the export saves its example queries.

    PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp msmarco1m [--runs N]
    PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp msmarco1m --estimate 20

The export (`export.py`) stores the path, checkpoints, every method's stop per target,
Budget Beam's decisions and an instrumented probe for its 30 to 39 example queries.
This writes the same entry (`export.query_entry`, the same code) for every test query,
one file each: $BUDGET_BEAM_DATA/demo/replays/<exp>/<test_index>.json, then index.json.
Each file is an export `queries[]` entry plus `meta` (run count, label, commit).

Counted fields come from the counted replays (`export.replay_targets`, each stop checked
against the untimed live search); for every query the export stores, they must equal
the export's entry exactly, or nothing more is written. Probe times come from the
instrumented pass (`probe.py`: each rule's runs back to back after a warm-up, each path
checkpoint as its own run; before UI-3c, rounds in rotated order): warm cache
(the same query again), this laptop, not a quiet machine, never a recorded result.
Reads the experiment's caches (never builds them); writes only the replays folder.
`--estimate N` times N queries' entries, prints the projected run time and writes
nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date, datetime
from pathlib import Path

from budget_beam.config import data_dir
from budget_beam.records import code_state, machine

from .encode import DESCRIPTION
from .export import DECISION_CODES, probe_note, query_entry, replay_targets
from .load import REPO
from .methods import LABELS, METHOD_NOTES, METHODS
from .probe import PROBE_RUNS, timed_session
from . import embedding as EB
from .ssd import check_replay, is_ssd, storage_block
from .wording import SSD_NOTE, SSD_TIME_LABEL

SCHEMA, INDEX_SCHEMA = "bb.replay/1", "bb.replays/1"
# Rounds per query: the export's own count; on an M1 Pro msmarco1m projected 0.35 s per
# query at 30 (--estimate 60, Nov 20), about 15 min for 2,500, under the ~20 min asked.
REPLAY_RUNS = PROBE_RUNS
LABEL = "warm cache, this laptop, not a recorded result"
COUNTED = ("test_index", "path", "checkpoints", "rules", "decisions")


def folder(name: str) -> Path:
    return data_dir() / "demo" / "replays" / name


def counted_part(entry: dict) -> dict:
    """What a replay shares with the export and must equal: everything but the clocks
    (the probe's visited checkpoints and list sizes are counted too)."""
    probe = entry["probe"]
    stages = lambda run: None if run is None else (run["stage"], run["list"])  # noqa: E731
    return {**{k: entry[k] for k in COUNTED},
            "probe": {"path": stages(probe["path"]),
                      "targets": {t: {m: stages(r) for m, r in ms.items()}
                                  for t, ms in probe["targets"].items()}}}


def check_stored(entry: dict, stored: dict) -> None:
    if counted_part(entry) != counted_part(stored):
        ours, theirs = counted_part(entry), counted_part(stored)
        keys = [k for k in ours if ours[k] != theirs.get(k)]
        raise RuntimeError(f"test query {entry['test_index']}: the replay's counted fields "
                           f"{keys} differ from the export's stored entry; nothing more is "
                           "written")


def _write(path: Path, doc: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, path)


def build(cfg, runs: int = REPLAY_RUNS, progress=print, limit: int | None = None) -> dict:
    """Writes every test query's file (unless `limit`: time that many, write nothing)
    and returns the index."""
    start = time.perf_counter()
    rp = replay_targets(cfg, progress)
    export_path = data_dir() / "demo" / f"{cfg.name}.json"
    export = json.loads(export_path.read_text()) if export_path.exists() else None
    stored = {q["test_index"]: q for q in export["queries"]} if export else {}
    session = timed_session(rp.ws, cfg.k, cfg.grid[-1])
    state = code_state()
    ssd = is_ssd(cfg)
    meta = {"schema": SCHEMA, "experiment": cfg.name, "probe_runs": runs,
            "label": f"{SSD_TIME_LABEL}, not a recorded result" if ssd else LABEL,
            "probe_note": probe_note(session, runs), "date": date.today().isoformat(),
            "git_sha": state["git_sha"], "git_dirty": state["git_dirty"],
            "chip": machine()["chip"],
            "shape": "an export queries[] entry (demo/<exp>.json meta has the encodings)"}
    if ssd:  # task K1-b: counted fields equal the source's replays, time is the SSD's
        meta.update(note=SSD_NOTE, storage_kind="ssd", rules_from=cfg.graph_from,
                    source_check=f"counted fields ({', '.join(COUNTED)}) equal "
                                 f"demo/replays/{cfg.graph_from}/<test_index>.json")
    emb: dict = {}
    if EB.is_embedding(cfg):  # task UI-EB: another embedding, Results only
        EB.add_meta(emb, rp.ws, REPO)
        emb["graph_label"] = emb.pop("label")  # `label` here is the timing label
        meta.update({k: v for k, v in emb.items() if k != "sections"})
    out = folder(cfg.name)
    rows = [int(i) for i in rp.rows][:limit] if limit else [int(i) for i in rp.rows]
    if not limit:
        out.mkdir(parents=True, exist_ok=True)
    replayed = time.perf_counter()
    equal = 0
    for n, test_index in enumerate(rows, 1):
        entry = query_entry(rp, session, test_index, runs)
        if ssd:
            theirs = folder(cfg.graph_from) / f"{test_index}.json"
            check_replay(entry, json.loads(theirs.read_text()) if theirs.exists() else None)
        if test_index in stored:
            check_stored(entry, stored[test_index])
            equal += 1
        if not limit:
            check = "equal to the export's stored entry" if test_index in stored else \
                "not stored in the export"
            _write(out / f"{test_index}.json",
                   {**entry, "meta": {**meta, "test_index": test_index,
                                      "counted_check": check}})
        if n % 250 == 0 or n == len(rows):
            progress(f"{n} / {len(rows)} queries ({time.perf_counter() - start:.0f} s)")
    per_query = (time.perf_counter() - replayed) / max(len(rows), 1)
    index = {"schema": INDEX_SCHEMA, "experiment": cfg.name, "n": len(rows),
             "test_indices": rows, "probe_runs": runs, "label": LABEL,
             "probe_note": meta["probe_note"], "date": meta["date"],
             "finished": datetime.now().isoformat(timespec="seconds"),
             "git_sha": state["git_sha"], "git_dirty": state["git_dirty"],
             "chip": meta["chip"], "elapsed_s": round(time.perf_counter() - start, 1),
             "seconds_per_query": round(per_query, 4),
             "export_check": {"stored_in_export": len(stored), "equal": equal,
                              "export_git_sha": export["meta"]["git_sha"] if export else None,
                              "export_date": export["meta"]["date"] if export else None},
             "targets": [f"{t}" for t in cfg.curve_targets], "methods": list(METHODS),
             "method_labels": LABELS, "method_notes": METHOD_NOTES, "grid": list(cfg.grid), "k": cfg.k,
             "path_encoding": DESCRIPTION, "decision_codes": DECISION_CODES,
             "units": {"probe": "microseconds", "dist": "distance computations",
                       "recall": "tie-aware recall@k (metrics.py)"},
             "file": "/data/replays/{exp}/<test_index>.json".format(exp=cfg.name),
             "command": f"PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp "
                        f"{cfg.name} --runs {runs}"}
    if ssd:
        index.update(note=SSD_NOTE, storage=storage_block(rp.ws), rules_from=cfg.graph_from,
                     source_check=meta["source_check"])
    if EB.is_embedding(cfg):
        index.update(emb)
    if equal != len([i for i in rows if i in stored]):
        raise RuntimeError("not every stored export query was checked")
    if not limit:
        _write(out / "index.json", index)
    return index


def main(argv: list[str] | None = None) -> None:
    from budget_beam.experiments.setup import load_config
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--runs", type=int, default=REPLAY_RUNS,
                        help=f"instrumented rounds per query (default {REPLAY_RUNS})")
    parser.add_argument("--estimate", type=int, metavar="N",
                        help="time N queries' entries, print the projection, write nothing")
    args = parser.parse_args(argv)
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1")
    config = args.config.resolve() if args.config else REPO / "configs" / f"{args.exp}.yaml"
    os.chdir(REPO)  # the tuned rivals' records are read from results/
    cfg = load_config(config)
    if cfg.name != args.exp:
        raise SystemExit(f"the config names experiment {cfg.name!r}, not {args.exp!r}")
    index = build(cfg, args.runs, limit=args.estimate)
    if args.estimate:
        n = len(index["test_indices"])
        total = index["seconds_per_query"] * 2500
        print(f"{n} queries at {args.runs} runs: {index['seconds_per_query']:.3f} s per "
              f"query; about {total / 60:.1f} min for 2,500 queries plus the replays "
              f"({index['elapsed_s'] - index['seconds_per_query'] * n:.0f} s); wrote nothing")
        return
    print(f"wrote {index['n']} replays and index.json to {folder(cfg.name)} in "
          f"{index['elapsed_s']:.0f} s ({index['probe_runs']} runs per query; "
          f"{index['export_check']['equal']} equal to the export's stored queries)")


if __name__ == "__main__":
    main()
