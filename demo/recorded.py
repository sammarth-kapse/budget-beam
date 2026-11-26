"""The right half of the demo screen: numbers copied from committed records, never
computed.

Per curve target, one row per method with its time and distance speedup over plain
search at exactly the target, read from:
- results/<exp>/pareto/<t>_<policy>.json for the default rules and the oracle
  (distances only: the oracle sees the true recall and is not timed);
- tuned/caps_timed/<t>_one_shot_cap256.json (else tuned/pareto/) for one_shot_cap256;
- one_shot at its per-target cap and one_shot_best through the caps_timed pair records
  (v1_vs_one_shot_chosen_<t>_seconds, v1_vs_one_shot_best_<t>_seconds), which name the
  timed row; where it was not timed its status is kept, with the counted ratio of
  tuned/caps/ or tuned/best/ (Budget Beam over it, distances), labelled counted;
- the authors' code (results/<exp>/baselines/<method>_<t>.json, HNSW experiments that
  ran it): their methods over their own plain HNSW at the recall each reached;
- `vs_rule`: Budget Beam over the best other rule, paired, in time, from
  pareto/vs_rule_<t>_seconds.json, at every curve target (task K1.5; the Overview's
  `separate` rows carry the headline targets only).
A ratio is [estimate, low, high]; NaN in a record is written as null. Verdicts apply
`evaluate.verdict`, the records' own rule. Each source keeps its path, the commit it
was made at, the commit it was committed in, and whether git sees it changed.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

from budget_beam.evaluate import verdict

PARETO = ("budget_beam", "one_shot", "one_shot_staged", "recall_target", "patience", "fixed",
          "oracle")
AUTHORS = ("darth", "darth_plus", "laet", "darth_ef1024", "darth_plus_ef1024", "laet_ef1024")
AUTHOR_LABELS = {"darth": "DARTH", "darth_plus": "DARTH+", "laet": "LAET (DARTH authors' port)",
                 "darth_ef1024": "DARTH, efSearch 1024", "darth_plus_ef1024":
                 "DARTH+, efSearch 1024", "laet_ef1024": "LAET, efSearch 1024"}
NOT_AUTHORS_SETTING = "not the authors' setting"
SPEEDUP_FIELDS = ("time_speedup", "baseline", "time_speedup_vs_fixed", "time_speedup_vs_plain",
                  "dist_speedup_vs_fixed", "exp_speedup_vs_fixed", "target_in_range",
                  "draws_reaching_target", "bracket_ok", "bracket_knob_limit", "recall_range",
                  "dist_at_target", "ms_at_target", "label", "tuned", "change", "max_list")
SOURCE_FIELDS = ("kind", "n_queries", "n_passes", "git_sha", "git_dirty", "chip", "date")
AUTHOR_FIELDS = ("method", "target", "target_in_range", "recall_mean", "meets_target",
                 "dist_speedup_vs_plain", "time_speedup_vs_plain", "fastest_plain",
                 "plain_in_range", "bracket_ok", "bracket_knob_limit", "refused", "dist_mean",
                 "plain_dist_mean")
NOTE = ("copied from committed records (all 2,500 test queries, not used to train the "
        "model or choose its settings; timed on a quiet machine, five passes); NaN is written as null; verdicts "
        "apply evaluate.verdict (tie when the interval holds 1, unknown without an "
        "interval)")


def clean(value):
    """JSON-safe copy: NaN and infinities become null, nothing else changes."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def _git(repo: Path, *args: str) -> str | None:
    try:
        out = subprocess.check_output(["git", *args], cwd=repo, stderr=subprocess.DEVNULL,
                                      text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return out or None


def source(repo: Path, relative: Path) -> tuple[dict | None, dict]:
    """The record (or None) and its provenance."""
    path = repo / relative
    if not path.exists():
        return None, {"path": str(relative), "found": False}
    record = json.loads(path.read_text())
    prov = {"path": str(relative), "found": True,
            **{k: record[k] for k in SOURCE_FIELDS if k in record},
            "committed_in": _git(repo, "log", "-1", "--format=%h", "--", str(relative)),
            "uncommitted": bool(_git(repo, "status", "--porcelain", "--", str(relative)))}
    return record, prov


def _ratio(value) -> list | None:
    value = clean(value)
    return None if value is None or value[0] is None else value


def _measure(ratio, in_range, field: str) -> dict:
    ratio = _ratio(ratio)
    return {"ratio": ratio, "verdict": verdict(None if ratio is None else tuple(ratio)),
            "in_range": in_range, "field": field}


def speedup_row(repo: Path, relative: Path, method: str, distances_only: bool = False) -> dict:
    record, prov = source(repo, relative)
    row = {"method": method, "sources": [prov]}
    if record is None:
        return {**row, "status": "no record", "time": None, "dist": None}
    copied = {k: clean(record[k]) for k in SPEEDUP_FIELDS if k in record}
    in_range = record.get("target_in_range")
    row.update(status="recorded" if in_range else "out of range", copied=copied,
               tuned=bool(record.get("tuned", False)),
               dist=_measure(record.get("dist_speedup_vs_fixed"), in_range,
                             "dist_speedup_vs_fixed (counted, over fixed ef)"))
    if distances_only:
        row["time"] = None
        row["time_status"] = "distances only: a bound, not timed"
    else:
        row["time"] = dict(_measure(record.get("time_speedup"), in_range,
                                    "time_speedup (over the fastest plain search)"),
                           baseline=record.get("baseline"))
    return row


def _counted(repo: Path, relative: Path, what: str) -> dict:
    record, prov = source(repo, relative)
    if record is None:
        return {"found": False, "source": prov, "what": what}
    ratio = _ratio(record.get("ratio"))
    return {"found": True, "source": prov, "what": what, "cost": record.get("cost"),
            "ratio": ratio, "verdict": verdict(None if ratio is None else tuple(ratio))}


COUNTED_WHAT = ("counted: Budget Beam over it in distances on the test queries (rival's "
                "distances / Budget Beam's; above 1 Budget Beam needs fewer)")


def _not_timed(row: dict, status: str, counted: dict) -> dict:
    return {**row, "status": status, "time": None, "dist": None, "counted": counted}


def _not_on_graph(name: str) -> dict:
    from .ssd import section
    return {"found": False, **section(name), "what": COUNTED_WHAT}


def chosen_row(repo: Path, base: Path, t: float, choice_base: Path | None = None) -> dict:
    """one_shot at the cap tuned_caps chose for this target on half A. An SSD experiment
    (`choice_base`: its source's results) reads the source's choice, as its
    tuned_caps_timed did; its counted ratio is the source's, so it is not copied."""
    choice, choice_prov = source(repo, (choice_base or base) / "tuned/caps" /
                                 f"choice_{t}_one_shot.json")
    pair, pair_prov = source(repo, base / "tuned/caps_timed" /
                             f"v1_vs_one_shot_chosen_{t}_seconds.json")
    head = {"method": "one_shot_chosen", "tuned": True, "sources": [choice_prov, pair_prov],
            "chosen_cap": None if choice is None else choice.get("chosen_cap")}
    counted = (_not_on_graph("tuned_counted") if choice_base else
               _counted(repo, base / "tuned/caps" / f"v1_vs_one_shot_chosen_{t}_ndist.json",
                        COUNTED_WHAT))
    if choice is None:
        return _not_timed(head, "no tuned_caps record", counted)
    if choice.get("chosen_cap") is None:
        return _not_timed(head, "no cap reaches the target on half A", counted)
    if pair is None:
        return _not_timed(head, "not timed (no caps_timed record)", counted)
    if pair.get("status") != "timed" or not pair.get("rival"):
        return _not_timed(head, f"{pair.get('status')} (cap {choice.get('chosen_cap')})",
                          counted)
    row = speedup_row(repo, base / "tuned/caps_timed" / f"{t}_{pair['rival']}.json",
                      "one_shot_chosen")
    return {**row, **head, "sources": head["sources"] + row["sources"], "tuned": True,
            "timed_row": pair["rival"]}


def best_row(repo: Path, base: Path, t: float, ssd: bool = False) -> dict:
    """one_shot_best: the committed tuned/best rule, timed by T2b where it could be
    (never on an SSD experiment: not run for this graph)."""
    if ssd:
        from .ssd import section
        sec = section("one_shot_best")
        return {"method": "one_shot_best", "tuned": True, "sources": [],
                "status": f"{sec['status']} ({sec['reason']})", "time": None, "dist": None,
                "counted": _not_on_graph("tuned_counted")}
    choice, choice_prov = source(repo, base / "tuned/best" / f"choice_{t}_one_shot_best.json")
    pair, pair_prov = source(repo, base / "tuned/caps_timed" /
                             f"v1_vs_one_shot_best_{t}_seconds.json")
    head = {"method": "one_shot_best", "tuned": True, "sources": [choice_prov, pair_prov],
            "best_row": None if choice is None else choice.get("chosen_row"),
            "best_cap": None if choice is None else choice.get("chosen_cap"),
            "best_grid": None if choice is None else choice.get("grid")}
    counted = _counted(repo, base / "tuned/best" / f"v1_vs_one_shot_best_{t}_ndist.json",
                       COUNTED_WHAT)
    if choice is None:
        return _not_timed(head, "no tuned/best record", counted)
    if not choice.get("reached_on_a"):
        return _not_timed(head, "no rule (rival_choice reached nothing on half A)", counted)
    if pair is None:
        return _not_timed(head, "not timed (T2b times 0.90 to 0.97 only)", counted)
    if pair.get("best_status") != "timed" or not pair.get("rival"):
        return _not_timed(head, str(pair.get("best_status")), counted)
    row = speedup_row(repo, base / "tuned/caps_timed" / f"{t}_{pair['rival']}.json",
                      "one_shot_best")
    return {**row, **head, "sources": head["sources"] + row["sources"], "tuned": True,
            "timed_row": pair["rival"]}


PAIR_DIRECTION = ("ratio = the rival's cost / Budget Beam's, both from the same quiet-machine "
                  "passes (the v1_vs_<method> pair record of tuned/caps_timed); above 1 = "
                  "Budget Beam is cheaper (faster in time, fewer distances), below 1 = the "
                  "rival is cheaper; the verdict is the record's, from Budget Beam's side "
                  "(win, tie when the interval holds 1, loss, unknown without an interval)")
PAIR_STATUS = {"one_shot_best": "best_status", "one_shot_chosen": "status"}
PAIR_COSTS = (("time", "seconds"), ("dist", "ndist"))


def same_night_pair(repo: Path, base: Path, t: float, method: str) -> tuple[dict | None,
                                                                             str | None]:
    """The committed same-night pair of Budget Beam and a tuned one-shot at t, copied from
    tuned/caps_timed/v1_vs_<method>_<t>_{seconds,ndist}.json, or (None, the reason)."""
    from .quiet_runs import plain_status
    folder = base / "tuned/caps_timed"
    got = {cost: source(repo, folder / f"v1_vs_{method}_{t}_{suffix}.json")
           for cost, suffix in PAIR_COSTS}
    if any(rec is None for rec, _ in got.values()):
        return None, "no same-night pair with Budget Beam at this target (no timed pair record)"
    seconds = got["time"][0]
    status = seconds.get(PAIR_STATUS[method])
    if status != "timed" or not seconds.get("rival"):
        return None, f"no same-night pair with Budget Beam at this target: " \
                     f"{plain_status(status)[1]}"
    if any(rec.get("rival") != seconds["rival"] for rec, _ in got.values()):
        raise RuntimeError(f"{folder}: the {method} pair records at {t} name other rivals")
    if any(_ratio(rec.get("ratio")) is None for rec, _ in got.values()):
        why = ("the rival does not reach the target on the test queries (out of range)"
               if seconds.get("against_in_range") is False else
               "Budget Beam does not reach the target on the test queries (out of range)"
               if seconds.get("target_in_range") is False else "the record holds no ratio")
        return None, f"no same-night ratio at this target: {why}"
    out = {"direction": PAIR_DIRECTION, "rival_row": seconds["rival"],
           "n_queries": seconds.get("n_queries"), "label": "quiet-machine record, same night"}
    for cost, (rec, prov) in got.items():
        ratio = _ratio(rec.get("ratio"))
        out[cost] = {"ratio": ratio[0], "low": ratio[1], "high": ratio[2],
                     "verdict": rec.get("verdict"), "record": prov["path"],
                     "made_at": rec.get("git_sha"), "committed_in": prov["committed_in"],
                     "date": rec.get("date"), "uncommitted": prov["uncommitted"]}
    first = out["time"]
    out.update(record=first["record"], made_at=first["made_at"],
               committed_in=first["committed_in"], date=first["date"])
    return out, None


def cap256_row(repo: Path, base: Path, t: float) -> dict:
    timed = base / "tuned/caps_timed" / f"{t}_one_shot_cap256.json"
    relative = timed if (repo / timed).exists() else base / "tuned/pareto" / \
        f"{t}_one_shot_cap256.json"
    return {**speedup_row(repo, relative, "one_shot_cap256"), "tuned": True}


def authors(repo: Path, base: Path, t: float) -> dict | None:
    folder = base / "baselines"
    if not (repo / folder).is_dir():
        return None
    rows = []
    for method in AUTHORS:
        record, prov = source(repo, folder / f"{method}_{t}.json")
        row = {"method": method, "label": AUTHOR_LABELS[method], "sources": [prov],
               "setting": NOT_AUTHORS_SETTING if method.endswith("_ef1024")
               else "the authors' setting (efSearch 500)"}
        if record is None:
            rows.append({**row, "status": "no record"})
            continue
        copied = {k: clean(record[k]) for k in AUTHOR_FIELDS if k in record}
        status = ("refused" if record.get("refused") else
                  "recorded" if record.get("target_in_range") else "out of range")
        rows.append({**row, "status": status, "copied": copied,
                     "time": _measure(record.get("time_speedup_vs_plain"),
                                      record.get("target_in_range"),
                                      "time_speedup_vs_plain (their codebase)"),
                     "dist": _measure(record.get("dist_speedup_vs_plain"),
                                      record.get("target_in_range"),
                                      "dist_speedup_vs_plain (their codebase)")})
    return {"declared_target": t, "rows": rows,
            "what": "their method over their own plain HNSW at exactly the mean recall the "
                    "method reached (declared target t); ratios within their codebase only"}


VS_RULE_WHAT = ("Budget Beam over the best other rule at this target, paired, in time: copied "
               "from pareto/vs_rule_<t>_seconds.json (rival's time / Budget Beam's; above 1 "
               "Budget Beam is faster); the verdict is the record's")


def vs_rule(repo: Path, base: Path, t: float) -> dict:
    """The best-other-rule pair at t, copied from pareto/vs_rule_<t>_seconds.json, never
    computed. Where the record names no rival, the reason is copied from the pareto curve
    records' target_in_range (Budget Beam's, then the other rules')."""
    folder = base / "pareto"
    record, prov = source(repo, folder / f"vs_rule_{t}_seconds.json")
    head = {"what": VS_RULE_WHAT, "source": prov}
    if record is None:
        return {**head, "status": "no record", "rival": None, "ratio": None, "verdict": None,
                "reason": f"no record at {prov['path']}"}
    out = {**head, "rival": record.get("rival"), "ratio": _ratio(record.get("ratio")),
           "verdict": record.get("verdict")}
    if out["rival"] is not None:
        return {**out, "status": "recorded"}
    bb, _ = source(repo, folder / f"{t}_budget_beam.json")
    if bb is not None and bb.get("target_in_range") is False:
        why = (f"Budget Beam does not reach {t} on the test queries "
               f"({folder / f'{t}_budget_beam.json'}: target_in_range false)")
    else:
        rivals = sorted(record.get("vs_each_rule") or {})
        why = (f"no other rule reaches {t} on the test queries (vs_each_rule is null for "
               f"{', '.join(rivals)})")
    return {**out, "status": "out of range", "reason": why}


def recorded(repo: Path, experiment: str, target: float, source_of: str | None = None,
             embedding_sections: dict | None = None) -> dict:
    """source_of: the source experiment of an SSD experiment (task K1-b), whose committed
    choices it reads; its sections with no records are "not run for this graph".
    embedding_sections: another embedding's sections (task UI-EB, `embedding.sections`);
    the authors' block of one with no baselines records is "not run for this embedding"."""
    base = Path("results") / experiment
    choice_base = Path("results") / source_of if source_of else None
    rows = [speedup_row(repo, base / "pareto" / f"{target}_{m}.json", m,
                        distances_only=m == "oracle") for m in PARETO]
    rows += [cap256_row(repo, base, target), chosen_row(repo, base, target, choice_base),
             best_row(repo, base, target, ssd=bool(source_of))]
    out = {"rows": rows, "authors": authors(repo, base, target), "note": NOTE,
           "vs_rule": vs_rule(repo, base, target)}
    if source_of:
        from .ssd import section, sections
        from .wording import SSD_NOTE
        out.update(authors={**section("authors"), "rows": []}, sections=sections(),
                   storage_note=SSD_NOTE)
    if embedding_sections is not None:
        from .wording import EMBEDDING_NOTE
        out.update(sections=embedding_sections, embedding_note=EMBEDDING_NOTE)
        if out["authors"] is None:
            out["authors"] = {**embedding_sections["authors"], "rows": []}
    return out
