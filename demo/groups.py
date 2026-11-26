"""Query groups for the Results page: who is in each group and how every method did on
exactly those queries (the counted companion of the demo export).

    PYTHONPATH=python ./.venv/bin/python -m demo.groups --exp msmarco1m

Reads the experiment's caches (never builds them), replays every method at its half-A
knob on all test queries (half B) with the export's own code path (`export.target_runs`:
`rules.run_rule` checks every stop, work count and recall against the untimed live
search) and writes $BUDGET_BEAM_DATA/demo/groups/<exp>.json and nothing else. Nothing
is timed. Where $BUDGET_BEAM_DATA/demo/<exp>.json exists, every shared number is checked
against it (aggregates, matched fixed ef, pick pools and stored replays); a difference
stops the run.

Group rules (GROUPS below): Hard, later stop and "more work or lower recall" are the
export's pick pools (`picks.pools`), now listed in full. Easy and Typical savings are new
(schema bb.groups/1): Easy ranks queries by the work a plain search needs to reach its
own final recall, so the group does not depend on either compared method's stop;
Typical savings is the central half by matched fixed ef's distances minus Budget
Beam's. Both sort by (value, test index) and cut at q = floor(n / 4).

Every group compares methods on the same queries. Matched fixed ef is the one matched
on the whole population of test queries (`matched.py`), never re-matched per group, so
mean recall can differ by method inside a group; each method's mean recall is given
beside its distances. `vs_fixed_matched` is counted distances.

`at_target` (added within bb.groups/1) reads each group at exactly the target mean
recall from the quiet-run records (`quiet_runs.py`, `at_target.py`): each method at the
operating point its committed record uses over all test queries, the group's mean time
and distances there, the ratio over the record's fixed ef, and the record's own draws
restricted to the group for the interval. For all test queries every estimate and
interval equals the committed record (checked; a difference writes nothing).

Every method is listed at every target (`methods`), with a status and a plain reason
where it has no number. Group all carries, for the tuned one-shots, the committed
same-night pair with Budget Beam (`pair_vs_budget_beam`, copied from tuned/caps_timed).
A group's representative is always one of its members (`representative`).

`query_text` (MS MARCO only) is each test query's text from the verified text file
(`demo/text.py`).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

from .wording import MATCHED_NOTE, METHOD_NOTES

SCHEMA = "bb.groups/1"
INTERVAL_MIN_N = 20
BOOT = {"draws": 2000, "seed": 0, "procedure": "budget_beam.evaluate.paired_ratio_ci: "
        "resample whole queries of the group with replacement (paired), ratio of means "
        "per draw, 95% percentile interval"}
IN_RANGE = ("targets[t].in_range[method]: the method's half-A knob reaches the target inside "
            "its calibrated range (export knobs[...].in_range and reached); a method out of "
            "range still has counted numbers at its limit knob, shown only with that label")
RATIO = {"name": "distance ratio over matched fixed ef",
         "estimator": "mean(matched fixed ef distances over the group) / mean(method "
                      "distances over the same queries)",
         "direction": "above 1 = the method computes fewer distances than matched fixed ef "
                      "on these queries (the published chart's direction)",
         "reference": "fixed_matched", "note": MATCHED_NOTE,
         "unit": "distance computations per query (counted)",
         "interval": {**BOOT, "min_n": INTERVAL_MIN_N}}
TIME = {"status": "unavailable",
        "reason": "no committed quiet-run timings for this experiment's curves, so no group "
                  "time at exactly the target"}
TIME_AVAILABLE = {"status": "available", "field": "at_target",
                  "what": "quiet-machine records: each method at exactly the target mean "
                          "recall over all test queries, this group's mean time there "
                          "(at_target[method].time)"}
AT_TARGET = {
    "what": "each method at the operating point its committed record uses for exactly the "
            "target mean recall over all test queries (evaluate.at_target: the ladder's "
            "frontier, log cost interpolated between the two points around the target), "
            "kept as found on all queries; the group's mean time and distances there; the "
            "ratio over the record's own fixed ef in the same timed passes",
    "estimator": "exp((1 - w) log g_a + w log g_b): g = the group's mean cost at the two "
                 "ladder points a, b and weight w that the record uses on all test queries; "
                 "time is each query's fastest of the record's passes",
    "direction": "ratio = fixed ef's group mean / the method's group mean; above 1 = the "
                 "method costs less on these queries",
    "interval": "the record's own bootstrap draws (evaluate.Resamples, 1000 draws, seed 0, "
                "passes drawn too); in each draw the operating point is placed on all test "
                "queries as the record does, and the group's mean is taken over the drawn "
                "copies of its members; 95% percentile, unknown draws kept (evaluate.interval)",
    "min_n": 20,
    "membership": "unchanged (bb.groups/1): groups come from the counted replays at half-A "
                  "knobs; at_target reads the same queries in the quiet-run timings",
    "check": "for all test queries every estimate and interval equals the committed record "
             "to 1e-9 (meta.checks.at_target), else no file is written",
    "sources": "the record the export's published row copies: pareto for the default rules, "
               "fixed ef and the oracle; tuned/caps_timed (else tuned/pareto) for "
               "one_shot_cap256; the caps_timed row the pair records name for "
               "one_shot_chosen and one_shot_best. Ratios are within one source (one timed "
               "night); never compare milliseconds across sources",
    "status": "available | out_of_range | not_timed | not_a_curve | no_record | unavailable "
              "| not_run_for_this_graph (an SSD experiment's row with no SSD timing)",
    "methods": "targets[t].methods lists every method at every target, never dropping one: "
               "a tuned rule the quiet runs did not time is not_timed, one with no rule or "
               "no record unavailable, each with a plain reason (record_status keeps the "
               "record's own words); fixed ef (matched) without a match is unavailable "
               "with the match's reason",
    "pair_vs_budget_beam": "group all only, one_shot_best and one_shot_chosen: the committed "
                           "same-night pair with Budget Beam (tuned/caps_timed/v1_vs_<method>_"
                           "<t>_seconds.json and _ndist.json), copied: {direction, rival_row, "
                           "time: {ratio, low, high, verdict, record, made_at, committed_in, "
                           "date}, dist: {...}, record, made_at, committed_in, date}; ratio = "
                           "the rival's cost / Budget Beam's (above 1 = Budget Beam cheaper); "
                           "null with pair_vs_budget_beam_reason where there is no pair"}
REPRESENTATIVES = ("groups[g].representative is always a member of its group: the export's "
                   "pick where it is one, else the pick's own rule applied to the group's "
                   "members (applied_to: members, replaces: the export's pick), else null "
                   "with representative_reason")
SIGNS = {"extra_dist": "Budget Beam's distances minus matched fixed ef's (positive = Budget "
                       "Beam did more work)",
         "recall_change": "Budget Beam's tie-aware recall@k minus matched fixed ef's "
                          "(positive = Budget Beam found more true neighbours)",
         "saving": "matched fixed ef's distances minus Budget Beam's (= -extra_dist)"}
GROUPS = {
    "all": {"version": "all@1", "label": "All queries", "needs_match": False,
            "rule": ("every test query (not used to train the model or choose its "
                     "settings) of this experiment")},
    "hard": {"version": "hard@1", "label": "Hard", "needs_match": True,
             "rule": "Budget Beam stops at a larger list size than matched fixed ef and "
                     "reaches higher tie-aware recall (the export's hard pick pool)"},
    "later_stop": {"version": "later_stop@1", "label": "Later stop", "needs_match": True,
                   "rule": "Budget Beam stops at a larger list size than matched fixed ef, "
                           "whatever its recall (the export's hard_median pick pool)"},
    "more_work_or_lower_recall": {
        "version": "more_work_or_lower_recall@1", "label": "More work or lower recall",
        "needs_match": True,
        "rule": "Budget Beam computes more distances than matched fixed ef, or reaches lower "
                "tie-aware recall, or both; each query counted once (the export's loss "
                "pick pool and fixed_matched.losses)"},
    "easy": {"version": "easy@1", "label": "Easy", "needs_match": False,
             "rule": "the floor(n/4) queries a plain search finishes with the least work: "
                     "sorted by (need_dist, test index), ranks [0, q). need_dist = distances "
                     "of the plain search at need_list, the smallest list size whose recall "
                     "equals the largest recall of any list size k..last grid size (from the "
                     "cached list curves). Independent of Budget Beam's and fixed ef's stops"},
    "typical_savings": {
        "version": "typical_savings@1", "label": "Typical savings", "needs_match": True,
        "rule": "the central half by saving (matched fixed ef's distances minus Budget "
                "Beam's): sorted by (saving, test index), ranks [q, n - q) with q = "
                "floor(n/4)"},
}
REPLAY_STORE = {"endpoint": "/data/replays/{exp}/<test_index>.json",
                "index": "/data/replays/{exp}/index.json",
                "what": "every test query's path, stops, decisions and warm-cache probe "
                        "(demo/replays.py; warm cache, this laptop, not a recorded result)",
                "generate": "PYTHONPATH=python ./.venv/bin/python -m demo.replays --exp {exp}"}
REPRESENTATIVE = {"hard": "hard", "later_stop": "hard_median",
                  "more_work_or_lower_recall": "loss", "easy": "easy",
                  "typical_savings": "typical"}
NOTE = ("Counted replays at half-A knobs on all test queries (not used to train the "
        "model or choose its settings). Group means and ratios "
        "are descriptive: Hard, later stop, more work or lower recall and Typical savings "
        "are chosen by the outcomes they compare, so a ratio inside them is not an "
        "estimate for a kind of query. Matched fixed ef is matched on the whole "
        "population, not per group: recall can differ by method inside a group. "
        f"{MATCHED_NOTE} "
        "at_target is read from the quiet-machine records at exactly the target mean "
        "recall over all test queries (a group's own recall there is given beside it); "
        "for all test queries it equals the published comparison (export "
        "targets[t].recorded).")


# ---------------------------------------------------------------- pure parts (no core)

def need_work(list_recall: np.ndarray, list_work: np.ndarray, k: int) -> tuple[np.ndarray,
                                                                                np.ndarray]:
    """(need_list, need_dist) per query from the list curves (columns are list sizes,
    NaN below k): the smallest list size whose hits equal the most hits at any size."""
    hits = np.rint(np.nan_to_num(list_recall[:, k:], nan=0.0) * k).astype(np.int64)
    first = (hits == hits.max(1, keepdims=True)).argmax(1)
    rows = np.arange(len(hits))
    need_list = (first + k).astype(np.int64)
    return need_list, list_work[rows, need_list, 0].astype(np.int64)


def ranked(values: np.ndarray, test_index: np.ndarray) -> np.ndarray:
    """Positions sorted by (value, test index)."""
    return np.lexsort((test_index, values))


def memberships(test_index: np.ndarray, bb: dict, fm: dict | None,
                need_dist: np.ndarray) -> dict[str, np.ndarray | None]:
    """{group: sorted positions, or None where the group needs a match and has none}."""
    n = len(test_index)
    q = n // 4
    every = np.arange(n)
    easy = np.sort(ranked(need_dist, test_index)[:q])
    out: dict = {"all": every, "easy": easy}
    if fm is None:
        out.update({g: None for g in ("hard", "later_stop", "more_work_or_lower_recall",
                                      "typical_savings")})
        return out
    later = bb["stop"] > fm["stop"]
    gained = bb["recall"] > fm["recall"]
    flagged = (bb["ndist"] > fm["ndist"]) | (bb["recall"] < fm["recall"])
    saving = (fm["ndist"] - bb["ndist"]).astype(np.int64)
    out.update({"hard": np.flatnonzero(later & gained), "later_stop": np.flatnonzero(later),
                "more_work_or_lower_recall": np.flatnonzero(flagged),
                "typical_savings": np.sort(ranked(saving, test_index)[q:n - q])})
    return out


def means(run: dict, members: np.ndarray) -> dict:
    n = len(members)
    if not n:
        return {"n": 0, "recall_mean": None, "dist_mean": None, "exp_mean": None,
                "calls_mean": None}
    pick = lambda key: float(np.asarray(run[key], np.float64)[members].mean())  # noqa: E731
    return {"n": int(n), "recall_mean": pick("recall"), "dist_mean": pick("ndist"),
            "exp_mean": pick("nexp"),
            "calls_mean": pick("calls") if "calls" in run else 0.0}


def ratio_vs(ref: dict, run: dict, members: np.ndarray, paired_ratio_ci) -> dict:
    n = len(members)
    if not n:
        return {"status": "empty", "n": 0, "estimate": None, "low": None, "high": None}
    a = np.asarray(ref["ndist"], np.float64)[members]
    b = np.asarray(run["ndist"], np.float64)[members]
    out = {"status": "available", "n": int(n), "estimate": float(a.mean() / b.mean()),
           "low": None, "high": None, "reference_dist_mean": float(a.mean()),
           "method_dist_mean": float(b.mean()),
           "reference_recall_mean": float(np.asarray(ref["recall"])[members].mean()),
           "method_recall_mean": float(np.asarray(run["recall"])[members].mean())}
    if n >= INTERVAL_MIN_N:
        got = paired_ratio_ci(a, b, BOOT["draws"], BOOT["seed"])
        if got is not None:
            est, lo, hi = got
            if abs(est - out["estimate"]) > 1e-12:
                raise RuntimeError("paired_ratio_ci's estimate is not the ratio of means")
            out.update(low=lo, high=hi)
    else:
        out["interval_note"] = f"no interval below {INTERVAL_MIN_N} queries"
    return out


def matched_status(block: dict) -> tuple[str, str | None]:
    if not block.get("budget_beam_in_range"):
        return "budget_beam_out_of_range", ("Budget Beam's half-A knob does not reach this "
                                            "target inside its calibrated range, so there is "
                                            "nothing to match")
    if block.get("list_size") is None:
        return "no_matched_list_size", ("no fixed-ef list size up to the last grid size "
                                        "reaches Budget Beam's mean recall")
    return "available", None


def group_block(name: str, members: np.ndarray | None, runs: dict, order: list[str],
                test_index: np.ndarray, replay: np.ndarray, matched: str,
                matched_reason: str | None, paired_ratio_ci, picks: dict | None) -> dict:
    spec = GROUPS[name]
    out = {"id": name, "label": spec["label"], "version": spec["version"],
           "rule": spec["rule"], "needs_match": spec["needs_match"],
           "eligible": int(len(test_index))}
    if members is None:
        out.update(status="unavailable", reason=matched_reason, count=None, members=None,
                   replay_members=None, means=None, vs_fixed_matched=None, time=TIME)
    else:
        out.update(status="available" if len(members) else "empty", reason=None,
                   count=int(len(members)),
                   members=[int(i) for i in test_index[members]],
                   replay_members=[int(i) for i in test_index[members][replay[members]]],
                   means={m: means(runs[m], members) for m in order if m in runs},
                   time=TIME)
        if matched == "available":
            ref = runs["fixed_matched"]
            out["vs_fixed_matched"] = {
                m: ({"status": "reference", "n": int(len(members)), "estimate": 1.0}
                    if m == "fixed_matched" else
                    {**ratio_vs(ref, runs[m], members, paired_ratio_ci),
                     **({"bound": True} if m == "oracle" else {})})
                for m in order if m in runs}
        else:
            out["vs_fixed_matched"] = {"status": "unavailable", "reason": matched_reason}
    rep = REPRESENTATIVE.get(name)
    if rep is not None and picks is not None:
        out["representative"], why = representative(rep, picks.get(rep), members, runs,
                                                    test_index)
        if why is not None:
            out["representative_reason"] = why
    return out


def representative(rep: str, p: dict | None, members: np.ndarray | None, runs: dict,
                   test_index: np.ndarray) -> tuple[dict | None, str | None]:
    """The group's representative, always one of its members: the export's pick where it
    is a member, else the pick's own rule applied to the members (`picks.py`), else None
    and the reason."""
    if members is None:
        return None, "the group is unavailable at this target"
    if not len(members):
        return None, "the group has no members at this target"
    if p is not None and bool(np.isin(p["test_index"], test_index[members])):
        return {"pick": rep, "test_index": p["test_index"], "rule": p["rule"],
                "in_group": True}, None
    from .picks import RULE_TEXT, lower_median, smallest
    bb, fm = runs["budget_beam"], runs.get("fixed_matched")
    if rep == "easy":
        position = smallest(np.asarray(bb["ndist"], np.float64), test_index, members)
    elif fm is None:
        return None, "the group's representative rule compares with fixed ef (matched), " \
                     "which is unavailable at this target"
    else:
        extra = (np.asarray(bb["ndist"]) - np.asarray(fm["ndist"])).astype(np.int64)
        position = lower_median(-extra if rep == "typical" else extra, test_index, members)
    chosen = {"pick": rep, "test_index": int(test_index[position]),
              "rule": f"{RULE_TEXT[rep]}; applied to this group's members",
              "in_group": True, "applied_to": "members"}
    if p is not None:
        chosen["replaces"] = {"test_index": p["test_index"],
                              "why": "the export's pick over all test queries is not a "
                                     "member of this group"}
    return chosen, None


def target_block(test_index: np.ndarray, runs: dict, order: list[str], matched_block: dict,
                 need_dist: np.ndarray, replay: np.ndarray, paired_ratio_ci,
                 picks: dict | None = None, in_range: dict | None = None,
                 not_run: dict | None = None) -> dict:
    """The groups of one target from per-query runs ({method: stop, ndist, nexp, recall,
    calls}); runs holds fixed_matched exactly when the match is available. `order` lists
    every method shown; one without a run has no means or counted ratio, and
    `not_run[method]` says why."""
    status, reason = matched_status(matched_block)
    fm = runs.get("fixed_matched") if status == "available" else None
    if (fm is None) != (status != "available"):
        raise RuntimeError("fixed_matched is run exactly when the match is available")
    bb = runs["budget_beam"]
    member = memberships(test_index, bb, fm, need_dist)
    rows = {"bb_stop": bb["stop"], "bb_dist": bb["ndist"], "bb_recall": bb["recall"]}
    if fm is not None:
        extra = (bb["ndist"] - fm["ndist"]).astype(np.int64)
        rows.update(fm_stop=fm["stop"], fm_dist=fm["ndist"], fm_recall=fm["recall"],
                    extra_dist=extra, recall_change=bb["recall"] - fm["recall"],
                    more_work=bb["ndist"] > fm["ndist"], lower_recall=bb["recall"] < fm["recall"])
    rows = {key: [(bool(v) if isinstance(v, np.bool_) else
                   float(v) if isinstance(v, np.floating) else int(v)) for v in np.asarray(col)]
            for key, col in rows.items()}
    for key in ("bb_recall", "fm_recall", "recall_change"):
        if key in rows:
            rows[key] = [round(float(v), 12) for v in rows[key]]
    out = {"matched": {"status": status, "reason": reason,
                       "list_size": matched_block.get("list_size"),
                       "budget_beam_in_range": bool(matched_block.get("budget_beam_in_range")),
                       "note": MATCHED_NOTE,
                       "rule": "export targets[t].fixed_matched (matched.py): matched once on "
                               "all test queries, never per group"},
           "methods": order,
           "in_range": in_range or {},
           "not_run": {m: (not_run or {}).get(m) or (reason if m == "fixed_matched" else
                                                     "no counted replay at this target")
                       for m in order if m not in runs},
           "rows": rows,
           "groups": {g: group_block(g, member[g], runs, order, test_index, replay, status,
                                     reason, paired_ratio_ci, picks) for g in GROUPS}}
    if fm is not None:
        more = rows["more_work"]
        lower = rows["lower_recall"]
        out["flag_counts"] = {"more_work": int(sum(more)), "lower_recall": int(sum(lower)),
                              "both": int(sum(a and b for a, b in zip(more, lower))),
                              "either": len(member["more_work_or_lower_recall"])}
        hard = set(member["hard"].tolist())
        out["overlap"] = {"hard_and_more_work_or_lower_recall":
                          len(hard & set(member["more_work_or_lower_recall"].tolist())),
                          "hard_and_later_stop": len(hard & set(member["later_stop"].tolist()))}
    return out


def legacy_group_count(export: dict, target: str, group: str) -> dict:
    """What an export without a groups file says about a group's size (`docs/
    CLAUDE_TO_CODEX_UI_HANDOFF.md`, legacy rules). Returns {status, count, why}."""
    meta, t = export.get("meta", {}), export.get("targets", {}).get(target)
    if t is None:
        return {"status": "unknown", "count": None, "why": "no such target in the export"}
    if group == "all":
        n = meta.get("n")
        return ({"status": "known", "count": n, "why": "meta.n"} if isinstance(n, int)
                else {"status": "unknown", "count": None, "why": "no meta.n"})
    if group not in ("hard", "more_work_or_lower_recall", "later_stop"):
        return {"status": "unknown", "count": None,
                "why": "exports before bb.groups/1 hold no count for this group"}
    if "picks" not in meta:  # D1 / D2: hard and loss compared with half-A fixed ef
        return {"status": "unknown", "count": None,
                "why": "pre-D3 export (no meta.picks): its hard / loss picks compare with "
                       "half-A fixed ef, not matched fixed ef"}
    fm = t.get("fixed_matched") or {}
    if not (fm.get("budget_beam_in_range") and fm.get("list_size") is not None):
        return {"status": "unavailable", "count": None, "why": "no matched comparison"}
    key = {"hard": "hard", "later_stop": "hard_median",
           "more_work_or_lower_recall": "loss"}[group]
    p = t.get("picks", {}).get(key, "missing")
    if isinstance(p, dict) and isinstance(p.get("pool"), int):
        return {"status": "known", "count": p["pool"], "why": f"picks.{key}.pool"}
    if group == "more_work_or_lower_recall" and isinstance(fm.get("losses"), int):
        return {"status": "known", "count": fm["losses"], "why": "fixed_matched.losses"}
    if p is None:
        return {"status": "known", "count": 0,
                "why": f"D3+ export (meta.picks present), match available and picks.{key} "
                       "is null: pick() writes null only for an empty pool there"}
    return {"status": "unknown", "count": None, "why": f"picks.{key} missing"}


# ------------------------------------------------------------------- the export run

def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def check_against_export(doc: dict, export: dict) -> dict:
    """Every number the groups file shares with the demo export must be equal."""
    if export is None:
        return {"status": "no export to compare"}
    problems, checked = [], 0
    stored = {q["test_index"]: q for q in export.get("queries", [])}
    for key, t in doc["targets"].items():
        e = export["targets"].get(key)
        if e is None:
            problems.append(f"{key}: target missing from the export")
            continue
        ours = t["groups"]["all"]["means"]
        for m, agg in e["aggregates"].items():
            if m not in ours:
                problems.append(f"{key}: {m} in the export, not here")
                continue
            for field_ours, field_theirs in (("recall_mean", "recall_mean"),
                                             ("dist_mean", "dist_mean")):
                a, b = ours[m][field_ours], agg[field_theirs]
                checked += 1
                if not np.isclose(a, b, rtol=0, atol=1e-6 * max(1.0, abs(b))):
                    problems.append(f"{key} {m} {field_ours}: {a} here, {b} in the export")
        if t["matched"]["list_size"] != e["fixed_matched"]["list_size"]:
            problems.append(f"{key}: matched list size differs")
        g, picks = t["groups"], e["picks"]
        for name, pick in (("hard", "hard"), ("later_stop", "hard_median"),
                           ("more_work_or_lower_recall", "loss")):
            p = picks.get(pick)
            count = g[name]["count"]
            checked += 1
            if p is not None and p.get("pool") != count:
                problems.append(f"{key} {name}: {count} here, pool {p.get('pool')} there")
            if p is None and count not in (None, 0):
                problems.append(f"{key} {name}: null pick there, {count} here")
            if p is not None and p["test_index"] not in g[name]["members"]:
                problems.append(f"{key} {name}: pick {p['test_index']} not a member")
        if g["more_work_or_lower_recall"]["count"] is not None and \
                e["fixed_matched"].get("losses") != g["more_work_or_lower_recall"]["count"]:
            problems.append(f"{key}: fixed_matched.losses differs from the union count")
        rows = t["rows"]
        pos = {i: p for p, i in enumerate(doc["test_index"])}
        for i, q in stored.items():
            r = q["rules"][key]
            for m, pre in (("budget_beam", "bb"), ("fixed_matched", "fm")):
                if r.get(m) is None or f"{pre}_stop" not in rows:
                    continue
                p = pos[i]
                checked += 1
                if (rows[f"{pre}_stop"][p], rows[f"{pre}_dist"][p]) != (r[m]["stop"],
                                                                          r[m]["dist"]) or \
                        abs(rows[f"{pre}_recall"][p] - r[m]["recall"]) > 1e-9:
                    problems.append(f"{key} {m} query {i}: stored replay differs")
    if problems:
        raise RuntimeError("the groups file disagrees with the demo export:\n  "
                           + "\n  ".join(problems[:20]))
    return {"status": "equal", "values_checked": checked,
            "export": {"path": f"demo/{export['meta']['experiment']}.json",
                       "git_sha": export["meta"].get("git_sha"),
                       "git_dirty": export["meta"].get("git_dirty"),
                       "date": export["meta"].get("date"),
                       "config_digest": export["meta"].get("config_digest")}}


def replay_rule(ws, spec, knob, rows, traces) -> dict:
    """`rules.run_rule` without the live search: the cached traces' replay alone (the
    numbers run_rule checks the live search against). Used only with --replay-only, on a
    machine whose compiled core is not the one that made the traces; recorded in meta."""
    stop = spec.stop_lists(traces, knob)
    outcome = spec.outcome(traces, knob)
    return {"stop": stop.astype(np.int64), "ndist": np.asarray(outcome.ndist, np.int64),
            "nexp": np.asarray(outcome.nexp, np.int64),
            # whole hits / k in float64, as tie_aware_recall gives the live search's recall
            "recall": np.rint(np.asarray(outcome.recall, np.float64) * ws.config.k)
            / ws.config.k,
            "calls": spec.model_calls(traces, knob).astype(np.int64)}


def build(cfg, progress=print, replay_only: bool = False) -> dict:
    if replay_only:
        from . import export as _export, matched as _matched
        saved = (_export.run_rule, _matched.run_rule)
        _export.run_rule = _matched.run_rule = replay_rule
        try:
            doc = _build(cfg, progress)
        finally:
            _export.run_rule, _matched.run_rule = saved
        doc["meta"]["generated"]["mode"] = ("replay only: cached traces replayed by the C++ "
                                            "policies; the live-search re-check was skipped")
        doc["meta"]["generated"]["command"] += " --replay-only"
        return doc
    doc = _build(cfg, progress)
    doc["meta"]["generated"]["mode"] = ("every stop, work count and recall checked against "
                                        "the untimed live search (rules.run_rule)")
    return doc


def _build(cfg, progress=print) -> dict:
    from budget_beam.config import data_dir
    from budget_beam.evaluate import paired_ratio_ci
    from budget_beam.records import code_state

    from .export import _meta, target_runs
    from .load import REPO, open_read_only, split_check
    from .quiet_runs import QuietRuns
    from .methods import METHODS, MethodTable
    from .picks import pick

    if cfg.budget_beam:
        raise ValueError("budget_beam overrides: the groups use the default configuration")
    ws, files = open_read_only(cfg)
    rows = np.sort(np.asarray(ws.half_b))
    split = split_check(ws, rows)
    traces = ws.test.subset(rows)
    table = MethodTable(ws, progress)
    k = cfg.k
    need_list, need_dist = need_work(traces.list_recall, traces.list_work, k)
    export_path = data_dir() / "demo" / f"{cfg.name}.json"
    export = json.loads(export_path.read_text()) if export_path.exists() else None
    replay_ids = {q["test_index"] for q in export["queries"]} if export else set()
    replay = np.isin(rows, sorted(replay_ids))
    targets = {}
    for t in cfg.curve_targets:
        progress(f"groups at {t}: replaying every method on {len(rows)} test queries")
        got = target_runs(ws, table, t, rows, traces)
        runs = got["runs"]
        order = list(METHODS)  # every method, run or not (never dropped)
        picks = pick(runs.get("fixed_matched"), runs["budget_beam"], rows)
        in_range = {m: e.in_range for m, e in table.runnable(t).items()}
        in_range["fixed_matched"] = "fixed_matched" in runs
        in_range["oracle"] = bool(table.oracle[t]["reached_half_a"])
        not_run = {m: f"no counted replay at this target: {e.status}"
                   for m, e in table.entries[t].items() if e.curve is None}
        targets[f"{t}"] = target_block(rows, runs, order, got["matched"], need_dist, replay,
                                       paired_ratio_ci, picks, in_range, not_run)
    progress("reading every group at exactly the target from the quiet-run records")
    quiet = QuietRuns(cfg, REPO, lambda picked: ws.test.subset(np.asarray(picked)))
    for key, block in targets.items():
        add_at_target(quiet, float(key), block)
        add_pairs(REPO, cfg.name, float(key), block)
    check_representatives(targets)
    from . import embedding as EB
    texts, text_status = (EB.query_texts if EB.is_embedding(cfg) else query_texts)(ws, rows)
    meta = _meta(ws, cfg, len(rows), split, files, table)
    keep = ("experiment", "dataset", "graph", "n_base", "dim", "k", "grid", "targets",
            "method_labels", "git_sha", "git_dirty", "git_dirty_paths", "chip",
            "config_digest", "queries_from", "n", "half_sizes", "split_check", "caches")
    doc = {"schema": SCHEMA,
           "meta": {**{key: meta[key] for key in keep if key in meta},
                    "generated": {"date": date.today().isoformat(), **code_state(),
                                  "command": f"PYTHONPATH=python ./.venv/bin/python -m "
                                             f"demo.groups --exp {cfg.name}"},
                    "method_notes": METHOD_NOTES, "groups": GROUPS, "ratio": RATIO,
                    "time": {"status": "per group: targets[t].groups[g].time",
                             "available": TIME_AVAILABLE, "unavailable": TIME},
                    "at_target": AT_TARGET, "signs": SIGNS, "in_range": IN_RANGE,
                    "representative": REPRESENTATIVES,
                    "note": NOTE, "query_text": text_status,
                    "replay_store": {k: v.format(exp=cfg.name) for k, v in REPLAY_STORE.items()},
                    "units": {"dist": "distance computations per query (counted)",
                              "recall": f"tie-aware recall@{k} (metrics.py)",
                              "need_dist": "plain-search distances to reach its final recall"},
                    "replay_source": "queries[] of the demo export (saved paths)"},
           "test_index": [int(i) for i in rows],
           "need_list": [int(v) for v in need_list], "need_dist": [int(v) for v in need_dist],
           "replay": [bool(v) for v in replay],
           "targets": targets}
    if texts is not None:
        doc["query_text"] = texts
    doc = _clean(doc)
    import platform
    doc["meta"]["generated"]["platform"] = f"{platform.system()} {platform.machine()}"
    doc["meta"]["checks"] = check_against_export(doc, export)
    doc["meta"]["checks"]["at_target"] = quiet.summary()
    if cfg.storage == "ssd":  # task K1-b: counted fields equal the source's, time is its own
        from .ssd import check_groups, sections, storage_block
        from .wording import SSD_NOTE, SSD_TIME_LABEL
        doc["meta"].update(storage=storage_block(ws), note=SSD_NOTE, rules_from=cfg.graph_from,
                           sections=sections(),
                           time_label="at_target time: this experiment's own quiet-machine "
                                      "records (every node read from the SSD, uncached)")
        source = data_dir() / "demo" / "groups" / f"{cfg.graph_from}.json"
        doc["meta"]["checks"]["source"] = check_groups(
            doc, json.loads(source.read_text()) if source.exists() else None)
    if EB.is_embedding(cfg):  # task UI-EB: another embedding, never borrowed from bge-small
        EB.add_meta(doc["meta"], ws, REPO)
    return doc


def add_at_target(quiet, t: float, block: dict) -> None:
    """targets[t].groups[g].at_target per method, and the group's time status."""
    for name, g in block["groups"].items():
        if g["members"] is None or not g["count"]:
            g["at_target"] = None
            g["time"] = {**TIME, "reason": "the group is unavailable here" if
                         g["members"] is None else "the group is empty"}
            continue
        members = None if name == "all" else g["members"]
        g["at_target"] = {m: (unmatched(block) if m == "fixed_matched" and
                              block["matched"]["status"] != "available" else
                              quiet.block(t, m, members)) for m in block["methods"]}
        timed = any((b.get("time") or {}).get("status") == "available"
                    for b in g["at_target"].values())
        g["time"] = TIME_AVAILABLE if timed else TIME


def unmatched(block: dict) -> dict:
    return {"status": "unavailable", "reason": block["matched"]["reason"]}


PAIRED = ("one_shot_best", "one_shot_chosen")


def add_pairs(repo: Path, experiment: str, t: float, block: dict) -> None:
    """Group all: the committed same-night pair of Budget Beam and each tuned one-shot
    (`recorded.same_night_pair`, copied, never recomputed), or None and the reason."""
    from .recorded import same_night_pair
    at = block["groups"]["all"].get("at_target") or {}
    for m in PAIRED:
        if m not in at:
            continue
        pair, why = same_night_pair(repo, Path("results") / experiment, t, m)
        row = (at[m].get("source") or {}).get("row")
        if pair is not None and at[m]["status"] == "available" and row != pair["rival_row"]:
            raise RuntimeError(f"{experiment} {t} {m}: at_target reads {row}, the pair "
                               f"record names {pair['rival_row']}")
        at[m]["pair_vs_budget_beam"] = pair
        if pair is None:
            if at[m]["status"] in ("not_timed", "unavailable", "not_run_for_this_graph") \
                    and at[m].get("reason"):
                why = f"no same-night pair with Budget Beam at this target: {at[m]['reason']}"
            at[m]["pair_vs_budget_beam_reason"] = why


def check_representatives(targets: dict) -> None:
    """Every representative is a member of its group (else no file is written)."""
    bad = [(key, name, g["representative"]["test_index"])
           for key, t in targets.items() for name, g in t["groups"].items()
           if g.get("representative") and (g["members"] is None or
                                           g["representative"]["test_index"]
                                           not in g["members"])]
    if bad:
        raise RuntimeError(f"representatives outside their groups: {bad}")


def query_texts(ws, rows) -> tuple[dict | None, dict]:
    """{test_index: text} from the verified text file, or None and the reason."""
    from .text import TextStore
    meta, bundle = ws.bundle.meta or {}, ws.bundle.name
    if not meta.get("query_prefix"):
        return None, {"status": "unavailable",
                      "reason": "this corpus has no source text (GIST1M vectors are image "
                                "descriptors)"}
    try:
        store = TextStore.open(bundle)
    except Exception as err:  # an unverified file gives no text, never wrong text
        return None, {"status": "unavailable", "reason": f"text file refused: {err}"}
    if store is None:
        return None, {"status": "unavailable",
                      "reason": f"no text file; build it once with `PYTHONPATH=python "
                                f"./.venv/bin/python -m demo.text --bundle {bundle}`"}
    got = store.queries(rows)
    missing = [int(i) for i in rows if int(i) not in got]
    if missing:
        raise RuntimeError(f"the text file has no text for test queries {missing[:10]}")
    return ({str(int(i)): got[int(i)]["text"] for i in rows},
            {"status": "available", "field": "query_text", "namespace": "msmarco query",
             "keys": "test_index (as a string)", **store.verification()})


def write(doc: dict, name: str, folder: Path | None = None) -> Path:
    from budget_beam.config import data_dir
    folder = folder or data_dir() / "demo" / "groups"
    folder.mkdir(parents=True, exist_ok=True)
    path, tmp = folder / f"{name}.json", folder / f".{name}.json.tmp"
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, path)
    return path


def summary(doc: dict) -> str:
    lines = [f"{doc['meta']['experiment']}: {len(doc['test_index'])} test queries; "
             f"checks: {doc['meta']['checks']['status']}"]
    for key, t in doc["targets"].items():
        g = t["groups"]
        counts = ", ".join(f"{name} {g[name]['count']}" for name in GROUPS)
        r = (g["all"]["vs_fixed_matched"] or {}).get("budget_beam") \
            if isinstance(g["all"]["vs_fixed_matched"], dict) else None
        ratio = (f"; Budget Beam all {r['estimate']:.3f}x [{r['low']:.3f}, {r['high']:.3f}]"
                 if r and r.get("status") == "available" else "")
        lines.append(f"  {key}: matched {t['matched']['status']} "
                     f"(L = {t['matched']['list_size']}); {counts}{ratio}")
        at = (g["all"].get("at_target") or {}).get("budget_beam") or {}
        parts = []
        for cost in ("time", "dist"):
            c = at.get(cost) or {}
            if c.get("status") == "available" and c.get("ratio") is not None:
                band = "" if c.get("low") is None else f" [{c['low']:.3f}, {c['high']:.3f}]"
                parts.append(f"{cost} {c['ratio']:.3f}x{band}")
        if parts:
            lines.append(f"      at exactly {key}, all test queries (quiet-run records): "
                         f"Budget Beam {', '.join(parts)}")
    checks = doc["meta"]["checks"].get("at_target", {})
    lines.append(f"  at_target check against the records: {checks.get('status')} "
                 f"({checks.get('values_checked')} values, {checks.get('records_checked')} "
                 "records)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    from budget_beam.experiments.setup import load_config

    from .load import REPO
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--replay-only", action="store_true",
                        help="skip the live-search re-check (only where the compiled core "
                             "is not the one that made the traces); recorded in meta")
    args = parser.parse_args(argv)
    config = args.config.resolve() if args.config else REPO / "configs" / f"{args.exp}.yaml"
    os.chdir(REPO)
    cfg = load_config(config)
    if cfg.name != args.exp:
        raise SystemExit(f"the config names experiment {cfg.name!r}, not {args.exp!r}")
    start = time.perf_counter()
    doc = build(cfg, replay_only=args.replay_only)
    path = write(doc, cfg.name)
    print(summary(doc))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB) in "
          f"{time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
