"""Pareto's per-query timings, saved so the disk step can reuse them.

disk times the same policy ladders as pareto (pareto times the library
references in the same passes too), and on the large runs that takes hours.
So pareto saves the timed results of its policy ladders beside the caches
(`$BUDGET_BEAM_DATA/<experiment>/pareto_timings.npz`, never in git), and disk
reuses them only if all of these hold; otherwise it times its own:
- every pareto curve record of a policy names that file's run (`timings_id`);
- the records and the file come from the commit being run, on a clean tree,
  with the same resolved config, on the same chip;
- disk's own ladders and queries are the same as pareto's.
The disk records say which timings they used (`timings_from`). The tuned
steps do the same with their own file and folders (`step="tuned"`:
`tuned_timings.npz`, records in `results/<experiment>/tuned/pareto/`), and so
does `tuned_caps_timed` (`tuned_caps_timed_timings.npz`, `tuned/caps_timed/`),
which no other step reads.
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np

from .. import records
from ..config import data_dir

KEYS = ("recall", "pass_seconds", "pass_means", "seconds", "ndist", "nexp", "final_list",
        "stop_stage", "n_checks")


# step -> the records folder (under results/<experiment>/) whose curve records name the run
RECORDS = {"pareto": "pareto", "tuned": "tuned/pareto", "tuned_caps_timed": "tuned/caps_timed"}


def timings_path(cfg, step: str = "pareto") -> Path:
    return data_dir() / cfg.name / f"{step}_timings.npz"


def provenance(cfg) -> dict:
    """What must match for timings to be reused: code, config and chip."""
    state = records.code_state()
    return {"git_sha": state["git_sha"], "git_dirty": state["git_dirty"],
            "chip": records.machine()["chip"], "config": records.resolved(cfg)}


def save_timings(cfg, picked: np.ndarray, ladders: dict, timed: dict, names,
                 step: str = "pareto") -> str:
    """Writes the timed results of `names` and returns the new `timings_id`."""
    timings_id = uuid.uuid4().hex
    arrays = {"picked": np.asarray(picked)}
    for name in names:
        arrays[f"{name}.knobs"] = np.asarray(ladders[name], np.float64)
        for i, result in enumerate(timed[name]):
            arrays.update({f"{name}.{i}.{key}": np.asarray(result[key]) for key in KEYS
                           if result.get(key) is not None})
    meta = {"timings_id": timings_id, "names": list(names), **provenance(cfg)}
    path = timings_path(cfg, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(tmp, path)
    return timings_id


def _mismatch(meta: dict, now: dict, where: str) -> str | None:
    if meta.get("git_dirty") is not False or now["git_dirty"] is not False:
        return f"{where} or the current tree has uncommitted changes"
    for key in ("git_sha", "chip", "config"):
        if meta.get(key) != now[key]:
            return f"{where} has another {key.replace('git_sha', 'commit')}"
    return None


def load_timings(cfg, picked: np.ndarray, ladders: dict, names,
                 step: str = "pareto") -> tuple[dict | None, dict | str]:
    """Pareto's (or the tuned pareto step's) timed results for `names`
    ({name: per-point results}) and where they came from, or (None, why they
    cannot be reused)."""
    path = timings_path(cfg, step)
    if not path.exists():
        return None, f"no saved {step} timings at {path}"
    now = provenance(cfg)
    with np.load(path) as saved:
        meta = json.loads(str(saved["meta"]))
        problem = _mismatch(meta, now, f"the saved {step} timings")
        if problem:
            return None, problem
        for name in names:
            record_path = cfg.results_dir / RECORDS[step] / f"curve_{name}.json"
            if not record_path.exists():
                return None, f"no {step} record {record_path}"
            record = json.loads(record_path.read_text())
            if record.get("timings_id") != meta["timings_id"]:
                return None, f"{record_path} comes from another {step} run than {path}"
            problem = _mismatch(record, now, str(record_path))
            if problem:
                return None, problem
        if not np.array_equal(saved["picked"], picked):
            return None, f"{step} timed other queries"
        for name in names:
            if name not in meta["names"] or not np.array_equal(
                    saved[f"{name}.knobs"], np.asarray(ladders[name], np.float64)):
                return None, f"{step} timed another ladder for {name}"
        timed = {name: [_result(saved, f"{name}.{i}.") for i in range(len(ladders[name]))]
                 for name in names}
    return timed, {"timings_from": step, "timings_id": meta["timings_id"],
                   "timings_git_sha": meta["git_sha"]}


def _result(saved, prefix: str) -> dict:
    result = {key: saved[prefix + key] for key in KEYS if prefix + key in saved.files}
    result["svc_s"] = float(result["seconds"].mean())  # as timing._summarize computes it
    return result
