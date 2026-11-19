"""Reported numbers for the demo, copied from committed records, never computed.

Each entry names its record's path (or "none") and copies the listed fields as
they are. `committed_in` and `uncommitted` come from git, read-only.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from budget_beam.evaluate import verdict

COMMON = ("target", "n_queries", "label", "tuned", "target_in_range", "git_sha", "git_dirty",
          "chip", "date")
# name -> (record path under results/<exp>/, fields copied besides COMMON)
SOURCES = {
    "pareto_budget_beam": ("pareto/{t}_budget_beam.json",
                           ("time_speedup", "baseline", "dist_speedup_vs_fixed",
                            "draws_reaching_target", "time_speedup_vs_plain")),
    "pareto_vs_rule_seconds": ("pareto/vs_rule_{t}_seconds.json",
                               ("rival", "ratio", "verdict", "vs_each_rule")),
    "tuned_pairs_v1_vs_one_shot_cap256_seconds": (
        "tuned/pairs/pareto/v1_vs_one_shot_cap256_{t}_seconds.json",
        ("against", "rival", "rival_label", "ratio", "verdict", "against_in_range")),
    "tuned_pairs_v1_vs_any_rule_seconds": (
        "tuned/pairs/pareto/v1_vs_any_rule_{t}_seconds.json",
        ("against", "rival", "rival_label", "ratio", "verdict", "rules_compared",
         "rules_in_range", "vs_each_rule")),
    "caps_timed_v1_vs_one_shot_chosen_seconds": (
        "tuned/caps_timed/v1_vs_one_shot_chosen_{t}_seconds.json",
        ("against", "rival", "chosen_cap", "chosen_on", "status", "ratio", "verdict",
         "against_in_range", "choice_record")),
    "caps_timed_v1_vs_one_shot_best_seconds": (
        "tuned/caps_timed/v1_vs_one_shot_best_{t}_seconds.json",
        ("pair", "rival", "best_row", "best_cap", "best_status", "ratio", "verdict",
         "against_in_range", "best_record", "chosen_in")),
}
# Copied ratio maps whose entries get `evaluate.verdict`, the records' own verdict rule.
RATIO_MAPS = ("vs_each_rule", "time_speedup_vs_plain")
NOTE = ("copied from committed records (half B, every timed query of that run, on a quiet "
        "machine where the record says so); ratios are [estimate, low, high], a null low "
        "and high meaning no interval; `verdicts` apply evaluate.verdict (the records' own "
        "rule: tie when the interval holds 1, unknown without one) to each copied ratio")


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.check_output(["git", *args], cwd=repo, stderr=subprocess.DEVNULL,
                                      text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out or None


def copy_record(repo: Path, relative: Path, fields: tuple[str, ...]) -> dict:
    path = repo / relative
    if not path.exists():
        return {"path": "none"}
    record = json.loads(path.read_text())
    wanted = COMMON + fields
    out: dict[str, object] = {"path": str(relative)}
    out.update({key: record[key] for key in wanted if key in record})
    out["fields_absent"] = [key for key in fields if key not in record]
    for key in RATIO_MAPS:
        if isinstance(out.get(key), dict):
            out.setdefault("verdicts", {})[key] = {
                name: verdict(None if ratio is None else tuple(ratio))
                for name, ratio in out[key].items()}
    out["committed_in"] = _git(repo, "log", "-1", "--format=%h", "--", str(relative))
    out["uncommitted"] = bool(_git(repo, "status", "--porcelain", "--", str(relative)))
    return out


def recorded(repo: Path, experiment: str, target: float) -> dict:
    base = Path("results") / experiment
    return {name: copy_record(repo, base / pattern.format(t=target), fields)
            for name, (pattern, fields) in SOURCES.items()}
