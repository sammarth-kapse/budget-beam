"""The committed quiet-run curves behind `at_target` in the groups file.

Three saved timings files (`saved_timings.py`) hold every timed ladder's per-query
results, each paired with its records folder by `timings_id`: pareto
(`pareto_timings.npz`, `results/<exp>/pareto/`), the tuned steps (`tuned_timings.npz`,
`tuned/pareto/`) and T2 / T2b (`tuned_caps_timed_timings.npz`, `tuned/caps_timed/`).
Each method's source is the record the export's published row copies
(`demo/recorded.py`): pareto for the default rules, fixed ef and the oracle;
caps_timed (else tuned/pareto) for one_shot_cap256; the caps_timed row the pair
records name for one_shot_chosen and one_shot_best. Nothing is timed here and nothing
is written: the files are read, checked against their records, and read off.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.evaluate import Resamples
from budget_beam.experiments.pareto import oracle_curve, timed_curve
from budget_beam.experiments.saved_timings import RECORDS, _result

from . import at_target as AT
from .recorded import PARETO, best_row, chosen_row
from .wording import MATCHED_NOTE, NOT_RUN_FOR_GRAPH

N_BOOT = 1000  # pareto_curves' draws
TIMED_STEPS = ("pareto", "tuned", "tuned_caps_timed")
CHECK_FIELDS = (("ndist", "dist_at_target", "dist_speedup_vs_fixed"),
                ("seconds", "ms_at_target", "time_speedup"))


class SourceError(RuntimeError):
    """A timings file does not belong to its committed records: no group time."""


class Source:
    """One saved timings file and its records folder."""

    def __init__(self, cfg, repo: Path, step: str, traces_for=None):
        self.step, self.repo = step, repo
        self.folder = Path("results") / cfg.name / RECORDS[step]
        self.path = data_dir() / cfg.name / f"{step}_timings.npz"
        if not self.path.exists():
            raise SourceError(f"no saved timings {self.path}")
        self.saved = np.load(self.path)
        self.meta = json.loads(str(self.saved["meta"]))
        self.picked = np.asarray(self.saved["picked"])
        self.position = {int(t): i for i, t in enumerate(self.picked)}
        self.targets, self.traces_for = list(cfg.curve_targets), traces_for
        self.curves: dict = {}
        self.rs: Resamples | None = None

    def record(self, name: str) -> dict | None:
        path = self.repo / self.folder / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None

    def rel(self, name: str) -> str:
        return str(self.folder / f"{name}.json")

    def curve(self, name: str):
        if name in self.curves:
            return self.curves[name]
        rec = self.record(f"curve_{name}")
        if rec is None:
            raise SourceError(f"no curve record {self.rel('curve_' + name)}")
        if name.startswith("oracle"):
            curve = self._oracle(name, rec)
        else:
            curve = self._timed(name, rec)
        self.curves[name] = curve
        if self.rs is None:
            self.rs = Resamples(len(self.picked), int(rec["n_passes"]) if
                                rec.get("n_passes") else 1, n_boot=N_BOOT)
        return curve

    def _timed(self, name: str, rec: dict):
        if name not in self.meta["names"]:
            raise SourceError(f"{self.path.name} holds no per-query timings for {name}")
        if rec.get("timings_id") != self.meta["timings_id"] or \
                rec.get("git_sha") != self.meta["git_sha"]:
            raise SourceError(f"{self.rel('curve_' + name)} comes from another run than "
                              f"{self.path.name}")
        knobs = self.saved[f"{name}.knobs"]
        results = [_result(self.saved, f"{name}.{i}.") for i in range(len(knobs))]
        points = rec["points"]
        recall = [float(r["recall"].mean()) for r in results]
        if len(points) != len(results) or rec.get("n_queries") != len(self.picked) or any(
                not AT.same(a, p["recall_mean"]) for a, p in zip(recall, points)):
            raise SourceError(f"{self.path.name}: {name}'s points are not its record's")
        return timed_curve(results)

    def _oracle(self, name: str, rec: dict):
        if self.step != "pareto" or self.traces_for is None:
            raise SourceError(f"{name}: rebuilt only from pareto's cached traces")
        unit = rec.get("priced_in", "ndist")
        curve, points, _ = oracle_curve(self.traces_for(self.picked), self.targets, unit,
                                        name)
        theirs = rec["points"]
        if curve is None or len(points) != len(theirs) or any(
                not (AT.same(p["knob"], q["knob"]) and AT.same(p["recall_mean"],
                                                               q["recall_mean"])
                     and AT.same(p["dist_mean"], q["dist_mean"]))
                for p, q in zip(points, theirs)):
            raise SourceError(f"{name}: rebuilt from the cached traces, its points are not "
                              f"{self.rel('curve_' + name)}'s")
        return curve

    def describe(self, t: float, name: str, rec: dict) -> dict:
        return {"step": self.step, "record": self.rel(f"{t}_{name}"),
                "curve_record": self.rel(f"curve_{name}"), "row": name,
                "timings": None if name.startswith("oracle") else
                f"$BUDGET_BEAM_DATA/{self.path.parent.name}/{self.path.name}",
                "timings_id": self.meta["timings_id"], "made_at": rec.get("git_sha"),
                "date": rec.get("date"), "chip": rec.get("chip"),
                "n_queries": rec.get("n_queries"), "n_passes": rec.get("n_passes"),
                "tuned": bool(rec.get("tuned", False)),
                "bracket_ok": rec.get("bracket_ok"),
                "bracket_knob_limit": rec.get("bracket_knob_limit"),
                "label": "quiet-machine record"}


def plan(repo: Path, experiment: str, t: float, method: str,
         source_of: str | None = None) -> dict:
    """{"step", "row"} of the method's published record at t, or {"status", "reason"}.
    source_of: an SSD experiment's source, whose committed choices it reads (K1-b)."""
    base = Path("results") / experiment
    if method == "fixed_matched":
        return {"status": "not_a_curve",
                "reason": "matched fixed ef is the counted comparison at one list size "
                          "(vs_fixed_matched); at exactly the target its place is taken by "
                          "fixed ef on its ladder, the denominator. " + MATCHED_NOTE}
    if method in PARETO:
        return {"step": "pareto", "row": method}
    if method == "one_shot_cap256":
        timed = repo / base / "tuned/caps_timed" / f"{t}_one_shot_cap256.json"
        return {"step": "tuned_caps_timed" if timed.exists() else "tuned",
                "row": "one_shot_cap256"}
    if method in ("one_shot_chosen", "one_shot_best"):
        row = (chosen_row(repo, base, t, Path("results") / source_of if source_of else None)
               if method == "one_shot_chosen" else best_row(repo, base, t, bool(source_of)))
        if row.get("timed_row"):
            return {"step": "tuned_caps_timed", "row": row["timed_row"]}
        status, reason = plain_status(row.get("status"))
        return {"status": status, "reason": reason, "record_status": str(row.get("status"))}
    return {"status": "no_record", "reason": f"no curve record names {method}"}


GRID = re.compile(r"not timed \(grid (\w+)\)")
PLAIN = {
    "not timed (T2b times 0.90 to 0.97 only)":
        ("not_timed", "not timed (the tuned rules were timed at 0.90 to 0.97 only)"),
    "not timed (no caps_timed record)": ("not_timed", "not timed (no timed record)"),
    "no rule (rival_choice reached nothing on half A)":
        ("unavailable", "no rule chosen at this target"),
    "no cap reaches the target on half A":
        ("unavailable", "no cap chosen at this target (none reaches it on the calibration "
                        "queries)"),
    "no tuned/best record": ("unavailable", "no tuned rule recorded at this target"),
    "no tuned_caps record": ("unavailable", "no tuned cap recorded at this target"),
}


def plain_status(raw) -> tuple[str, str]:
    """(status, screen reason) for a tuned row the quiet runs did not time; the record's
    own status string stays beside it as `record_status`."""
    raw = str(raw)
    if raw.startswith(NOT_RUN_FOR_GRAPH):
        return "not_run_for_this_graph", raw
    if raw in PLAIN:
        return PLAIN[raw]
    grid = GRID.fullmatch(raw)
    if grid:
        return "not_timed", f"not timed (rule on the {grid.group(1)} grid)"
    return ("not_timed" if raw.startswith("not timed") else "unavailable"), raw


class QuietRuns:
    """Every source an experiment's groups read, opened once; `block` per group."""

    def __init__(self, cfg, repo: Path, traces_for=None):
        self.cfg, self.repo, self.traces_for = cfg, repo, traces_for
        self.sources: dict = {}
        self.checked: list = []

    def source(self, step: str) -> Source:
        if step not in self.sources:
            try:
                self.sources[step] = Source(self.cfg, self.repo, step, self.traces_for)
            except SourceError as err:
                self.sources[step] = err
        got = self.sources[step]
        if isinstance(got, SourceError):
            raise got
        return got

    def block(self, t: float, method: str, members: list[int] | None) -> dict:
        """at_target of one method for one group (members: test indices; None = all)."""
        p = plan(self.repo, self.cfg.name, t, method,
                 self.cfg.graph_from if getattr(self.cfg, "storage", None) == "ssd" else None)
        if "status" in p:
            return p
        try:
            src = self.source(p["step"])
            name = f"{t}_{p['row']}"
            rec = src.record(name)
            if rec is None:
                return {"status": "no_record", "reason": f"no record {src.rel(name)}"}
            head = {"source": src.describe(t, p["row"], rec),
                    "denominator": {"method": "fixed", "row": "fixed",
                                    "record": src.rel(f"{t}_fixed"),
                                    "what": "fixed ef on its ladder in the same timed passes, "
                                            "at exactly the target mean recall over all "
                                            "test queries"}}
            if not rec.get("target_in_range"):
                return {**head, "status": "out_of_range",
                        "reason": "the record's knob range does not reach the target on all "
                                  f"test queries (recall range {rec.get('recall_range')})"}
            curve, base = src.curve(p["row"]), src.curve("fixed")
        except SourceError as err:
            return {"status": "unavailable", "reason": str(err)}
        if members is None:
            pos, n = AT.ALL, len(src.picked)
        else:
            pos, n = np.array([src.position[int(i)] for i in members], np.int64), len(members)
        out = {**head, "status": "available", "n": n}
        if p["row"] == "fixed":
            out["reference"] = "the denominator itself: ratio 1 by definition"
        out["dist"] = AT.measure(curve, base, "ndist", t, src.rs, pos, n)
        if not curve.timed:
            out["time"] = {"status": "unavailable", "reason": "the oracle sees the true "
                           "recall: a bound, counted only, never timed"}
        elif rec.get("baseline") != "fixed":
            out["time"] = {"status": "unavailable",
                           "reason": f"the record's time denominator is {rec.get('baseline')}"
                                     ", a library reference timed per whole pass: no "
                                     "per-query timings saved"}
        else:
            out["time"] = AT.measure(curve, base, "seconds", t, src.rs, pos, n)
        for key in ("mean", "denominator_mean"):
            if out["time"].get(key) is not None:
                out["time"][key] *= 1e3  # milliseconds, as the records
        out["time"]["unit"] = "ms per query (each query's fastest of the record's passes)"
        out["dist"]["unit"] = "distance computations per query"
        out["recall"] = {"time_point": out["time"].get("recall_mean"),
                         "dist_point": out["dist"].get("recall_mean"),
                         "note": "the group's mean tie-aware recall at the operating point "
                                 "placed on all test queries (the same weight); not the "
                                 "target unless the group is all test queries"}
        if members is None:
            self._check(src, t, p["row"], rec, out)
        return out

    def _check(self, src: Source, t: float, row: str, rec: dict, out: dict) -> None:
        """All test queries: every estimate and interval equals the committed record."""
        problems = []
        for cost, field, ratio in CHECK_FIELDS:
            got = out["dist" if cost == "ndist" else "time"]
            if got.get("status") != "available":
                continue
            pairs = [(field, got["mean"], rec.get(field))]  # both in the record's unit
            theirs = rec.get(ratio) or [None, None, None]
            pairs += [(f"{ratio}[{i}]", got[k], theirs[i])
                      for i, k in enumerate(("ratio", "low", "high"))]
            for name, ours, value in pairs:
                self.checked.append(src.rel(f"{t}_{row}"))
                if not AT.same(ours, value):
                    problems.append(f"{src.rel(f'{t}_{row}')} {name}: {ours} here, "
                                    f"{value} in the record")
        if problems:
            raise RuntimeError("group 'all' at exactly the target differs from the committed "
                               "record (no groups file written):\n  " + "\n  ".join(problems))

    def summary(self) -> dict:
        used = {step: (str(s) if isinstance(s, SourceError) else
                       {"timings": s.path.name, "timings_id": s.meta["timings_id"],
                        "made_at": s.meta["git_sha"], "records": str(s.folder)})
                for step, s in self.sources.items()}
        return {"status": "equal" if self.checked else "nothing to check (no committed "
                          "quiet-run curves read)", "values_checked": len(self.checked),
                "records_checked": len(set(self.checked)), "sources": used,
                "tolerance": f"relative {AT.TOL}"}
