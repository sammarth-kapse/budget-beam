"""Task T1 part A: v1 against each tuned one-shot rival, from saved tuned timings.

The tuned steps used to pair v1 only with the default rules. `tuned_pareto` and
`tuned_disk` now write `v1_vs_*` records themselves (`tuned.v1_pair_records`);
this step derives the same records from the timings a past `tuned_pareto` run
saved (`$BUDGET_BEAM_DATA/<experiment>/tuned_timings.npz`) and times nothing.

`saved_timings.load_timings` accepts only timings from the commit being run, so
that `tuned_disk` never mixes code. Here the commit may differ, so the reader
asks for more instead, and stops, writing nothing, unless all of these hold:
  (a) the file's timings_id is the one every committed tuned curve record (and
      every tuned disk record) names, and its commit, chip and resolved config
      are theirs; none of those records is dirty or has uncommitted changes, the
      tree is clean now, and the config being run is the timing run's;
  (b) the picked queries and every ladder's knobs equal what the ladder plan
      gives now from the caches, and every saved stop equals the offline replay;
  (c) recomputed from the saved timings with the code as it is now, every
      committed vs_rule_*, vs_v1_* and vs_one_shot_* record of tuned/pareto and
      tuned/disk has the same ratio and interval ends (to 1e-9), rival and
      verdict.
Records go to results/<experiment>/tuned/pairs/{pareto,disk}/ only. Disk pairs
use the read latency and sectors stored in the committed tuned/disk records.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import records as rec
from ..evaluate import BRACKET_MAX, Resamples
from .disk import VS_RULE_COSTS as DISK_COSTS
from .disk import add_disk_costs
from .ladders import replay_matches
from .pareto import VS_RULE_COSTS, timed_curve, vs_rule_records
from .saved_timings import _result, provenance, timings_path
from .setup import Workspace
from .tuned import STEP, _setup, pairing_records, v1_pair_records

TOL = 1e-9
REPRODUCED = ("vs_rule_", "vs_v1_", "vs_one_shot_")  # committed record names checked in (c)
AGAIN = "the pairs then need a new tuned_pareto run on a quiet machine"


class TimingsRefused(RuntimeError):
    """The saved tuned timings cannot serve tuned_pairs; nothing was written."""

    def __init__(self, condition: str, detail: str):
        super().__init__(f"tuned_pairs refused, {condition}: {detail}. Nothing written; {AGAIN}")
        self.condition = condition


def uncommitted(folders) -> list[str]:
    """Changed or untracked files under `folders` (git status); a failure to ask
    git counts as a change."""
    out = rec._git("status", "--porcelain", "--untracked-files=all", "--",
                   *[str(Path(f).resolve()) for f in folders])
    if out is None:
        return ["(git status failed)"]
    return [line[3:] for line in out.splitlines() if line.strip()]


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _check_provenance(ws: Workspace, meta: dict, pareto: Path, disk: Path) -> dict:
    """Condition (a); returns the disk model's fields from the committed disk records."""
    bad = lambda detail: TimingsRefused("(a) provenance", detail)  # noqa: E731
    if meta.get("git_dirty") is not False:
        raise bad("the saved timings come from a dirty tree")
    curves = {p: _load(p) for p in sorted(pareto.glob("curve_*.json"))}
    curves = {p: r for p, r in curves.items() if "timings_id" in r}
    disks = {p: _load(p) for p in sorted(disk.glob("*.json"))}
    disks = {p: r for p, r in disks.items() if r.get("kind") == "tuned_disk"}
    if not curves or not disks:
        raise bad(f"no committed tuned curve records in {pareto} or disk records in {disk}")
    named = {r.get("policy") for r in curves.values()}
    missing = [name for name in meta["names"] if name not in named]
    if missing:
        raise bad(f"no tuned curve record for {missing}")
    for path, record in {**curves, **disks}.items():
        if path.parent == disk and record.get("timings_from") != "tuned":
            raise bad(f"{path} did not reuse tuned_pareto's timings")
        if record.get("timings_id") != meta["timings_id"]:
            raise bad(f"{path} names timings {record.get('timings_id')}, the file holds "
                      f"{meta['timings_id']}")
        if record.get("git_dirty") is not False:
            raise bad(f"{path} was made on a dirty tree")
        for key in ("git_sha", "chip", "config"):
            if record.get(key) != meta.get(key):
                raise bad(f"{path} has another {key.replace('git_sha', 'commit')} than the "
                          "saved timings")
    changed = uncommitted([pareto, disk])
    if changed:
        raise bad(f"uncommitted changes in the tuned records: {changed[:5]}")
    now = provenance(ws.config)
    if now["git_dirty"] is not False:
        raise bad("the current tree has uncommitted changes")
    if now["config"] != meta["config"]:
        raise bad("the config being run differs from the timing run's")
    model = {key: disks[next(iter(disks))].get(key) for key in
             ("t_read_ms", "t_read_record", "t_read_date", "sectors_per_node")}
    for path, record in disks.items():
        if any(record.get(key) != value for key, value in model.items()):
            raise bad(f"{path} has another read latency or sector count")
    return model


def _check_plan(ws: Workspace, plan, saved, meta: dict) -> dict:
    """Condition (b); returns the saved timings of every ladder."""
    bad = lambda detail: TimingsRefused("(b) ladders", detail)  # noqa: E731
    if not np.array_equal(saved["picked"], plan.picked):
        raise bad("the saved timings hold other queries than the plan picks now")
    for name, ladder in plan.ladders.items():
        if name not in meta["names"]:
            raise bad(f"the saved timings have no ladder for {name}")
        if not np.array_equal(saved[f"{name}.knobs"], np.asarray(ladder, np.float64)):
            raise bad(f"the ladder of {name} differs from the one the plan gives now")
    timed = {name: [_result(saved, f"{name}.{i}.") for i in range(len(ladder))]
             for name, ladder in plan.ladders.items()}
    stale = [name for name, ok in replay_matches(ws, plan, timed).items() if not ok]
    if stale:
        raise bad(f"saved stops differ from the offline replay for {stale}")
    return timed


def _name(record: dict) -> str:
    """The file name the tuned steps give a vs record."""
    t, cost, policy = record["target"], record["cost"], record["policy"]
    if record["kind"].endswith("_vs_rule"):
        return f"vs_rule_{t}_{cost}"
    if record["against"] == "best_rule":
        return f"vs_rule_{t}_{policy}_{cost}"
    return f"vs_{record['against']}_{t}_{policy}_{cost}"


def _same(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return len(a) == len(b) and all(
        (x is None and y is None) or (x is not None and y is not None and abs(x - y) <= TOL)
        for x, y in zip(a, b))


def _check_reproduces(folder: Path, recomputed: list[dict]) -> int:
    """Condition (c) for one folder; returns how many records were compared."""
    by_name = {_name(r): r for r in recomputed}
    committed = sorted(p for p in folder.glob("vs_*.json") if p.stem.startswith(REPRODUCED))
    if not committed:
        raise TimingsRefused("(c) reproduction", f"no committed vs records in {folder}")
    for path in committed:
        old, new = _load(path), by_name.get(path.stem)
        if new is None:
            raise TimingsRefused("(c) reproduction", f"{path} has no recomputed counterpart")
        each_old, each_new = old.get("vs_each_rule") or {}, new.get("vs_each_rule") or {}
        if not (_same(old.get("ratio"), new.get("ratio")) and old.get("rival") == new["rival"]
                and old.get("verdict") == new["verdict"] and set(each_old) == set(each_new)
                and all(_same(each_old[k], each_new[k]) for k in each_old)):
            raise TimingsRefused("(c) reproduction",
                                 f"{path} does not reproduce: committed {old.get('rival')} "
                                 f"{old.get('ratio')} {old.get('verdict')}, now {new['rival']} "
                                 f"{new['ratio']} {new['verdict']}")
    return len(committed)


def run_tuned_pairs(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg = ws.config
    tuned = cfg.results_dir / STEP
    pareto, disk, out = tuned / "pareto", tuned / "disk", tuned / "pairs"
    path = timings_path(cfg, STEP)
    if not path.exists():
        raise TimingsRefused("(a) provenance", f"no saved tuned timings at {path}")
    plan, _, _ = _setup(ws, False, bracket_max)
    with np.load(path) as saved:
        meta = json.loads(str(saved["meta"]))
        model = _check_provenance(ws, meta, pareto, disk)
        timed = _check_plan(ws, plan, saved, meta)
    rs = Resamples(len(plan.picked), cfg.timing["reps"], n_boot=1000)
    n = len(plan.picked)
    sectors, t_read_s = model["sectors_per_node"], model["t_read_ms"] / 1e3
    views = {
        "pareto": (pareto, {name: timed_curve(timed[name]) for name in plan.ladders},
                   VS_RULE_COSTS, {}),
        "disk": (disk, {name: add_disk_costs(timed_curve(timed[name]), sectors, t_read_s)
                        for name in plan.ladders}, DISK_COSTS, model)}
    pending = []
    for view, (folder, curves, costs, fields) in views.items():
        recomputed = (vs_rule_records(ws, None, curves, cfg.curve_targets, rs, n, costs,
                                      f"tuned_{view}_vs_rule") +
                      pairing_records(ws, plan, None, curves, rs, costs, f"tuned_{view}_vs",
                                      bracket_max))
        checked = _check_reproduces(folder, recomputed)
        extra = dict(timings_from=STEP, timings_id=meta["timings_id"],
                     timings_git_sha=meta["git_sha"], derived_without_timing=True,
                     records_reproduced=checked, reproduced_from=str(folder), **fields)
        pending.append((out / view, curves, costs, f"tuned_{view}_v1_vs", extra))
    print(f"tuned_pairs: saved timings of run {meta['timings_id'][:8]} (timed at "
          f"{meta['git_sha']}) reproduce every committed vs record; nothing timed")
    records = []
    for folder, curves, costs, kind, extra in pending:  # every check passed: now write
        records += v1_pair_records(ws, plan, folder, curves, rs, costs, kind, bracket_max,
                                   extra)
    return records
