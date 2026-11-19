"""Task T2b: R1's strongest one-shot (one_shot_best, T1d) timed beside T2's rows.

T1d read one_shot_best once on half B, counted, and v1 tied it in distances at
0.90 and 0.92 on MS MARCO HNSW and NSG. Time margins have sat below distance
margins, so `tuned_caps_timed --best` also times, in the same passes, one row per
distinct (row, cap) that the committed tuned/best choice records name at
BEST_TARGETS where the rule reached the target on half A. The rule is read from
those records, never chosen again, and each row is fitted by T1d's own code
(`tuned_best.read_rules`, `fit_rules`: R1's build_row and its 1e-9 half-A check).
A rule on another grid than the default one (at32, at48) is not timed; its
target is reported "not timed (grid <name>)", never dropped (DECISIONS 62).

Records (in tuned/caps_timed/ with the step's others):
- curve_<row>, <target>_<row> for each one_shot_best_<row>_cap<L> row;
- v1_vs_one_shot_best_<target>_<cost> and
  one_shot_best_vs_one_shot_chosen_<target>_<cost> (ratio = the rival's cost /
  ours), each with `counted`: tuned/best's ratio for the same pair and target
  (distances for seconds), copied and never recomputed.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import records as rec
from ..evaluate import speedup_at, verdict
from ..views import latency_ratio
from . import ablate_rows as R
from . import tuned_best as TB
from .ablate_choice import _spec
from .pareto import VS_RULE_COSTS
from .tuned import _reach
from .tuned_pairs import uncommitted

BEST_TARGETS = (0.90, 0.92, 0.95, 0.97)
PREFIX = f"{TB.RIVAL}_"  # one_shot_best_<row>_cap<L>
PAIRS = (f"v1_vs_{TB.RIVAL}", f"{TB.RIVAL}_vs_one_shot_chosen")
LABEL = dict(chosen_on="half_a", chosen_in="R1 of Nov 17")


def best_row(row: str, cap) -> str:
    return f"{PREFIX}{row}_cap{cap}"


def _clean_record(path: Path, config, refuse) -> dict:
    if not path.exists():
        raise refuse(f"no tuned_best record {path}; run tuned_best and commit it")
    record = json.loads(path.read_text())
    if record.get("git_dirty") is not False:
        raise refuse(f"{path} was made on a dirty tree")
    if record.get("config") != config:
        raise refuse(f"{path} was made with another config")
    return record


def read_best(ws, choices: dict, refuse, targets=None, verb: str = "timed") -> dict:
    """{target: the committed tuned/best rule}: row, cap, grid, the timed row's name
    (None when not timed) and its status, at the curve targets among `targets`
    (BEST_TARGETS when None; `verb` names what happens to a default-grid rule:
    "timed" here, "read" in the holdout step). Refuses unless tuned/best is
    committed, clean, of this config, and ran exactly once with its records
    written."""
    cfg = ws.config
    folder = cfg.results_dir / TB.FOLDER
    if not folder.is_dir():
        raise refuse(f"no tuned_best records in {folder}; run tuned_best and commit them")
    changed = uncommitted([folder])
    if changed:
        raise refuse(f"uncommitted changes in {folder}: {changed[:5]}")
    config = rec.resolved(cfg)
    runs = _clean_record(folder / f"{TB.RUNS}.json", config, refuse)
    if runs.get("n_runs") != 1 or len(runs.get("runs", [])) != 1 or \
            runs["runs"][0].get("records_written") is not True:
        raise refuse(f"{folder / TB.RUNS}.json does not show exactly one run with records "
                     f"written ({runs.get('runs')})")
    grids = {a.name: a.grid for a in R.ablations() if a.kind == "one_shot"}
    best = {}
    targets = BEST_TARGETS if targets is None else targets
    for t in [t for t in cfg.curve_targets if t in targets]:
        path = folder / f"choice_{t}_{TB.RIVAL}.json"
        r = _clean_record(path, config, refuse)
        if r.get("run") != 1 or r.get("one_shot_chosen_cap") != choices[t]["chosen_cap"]:
            raise refuse(f"{path} is not run 1 or was paired with another tuned_caps choice")
        rule: dict = dict(reached=r.get("reached_on_a") is True, row=r.get("chosen_row"),
                    cap=r.get("chosen_cap"), grid=r.get("grid"), record=str(path),
                    git_sha=r.get("git_sha"), committed_in=TB.committed_in(path),
                    source_record=r.get("source_record"), name=None)
        if not rule["reached"]:
            rule["status"] = "no rule (rival_choice reached nothing on half A)"
        elif grids.get(rule["row"]) != rule["grid"]:
            raise refuse(f"{path} names row {rule['row']} on grid {rule['grid']}, R1's row "
                         f"is on {grids.get(rule['row'])}")
        elif rule["grid"] != "default":
            rule["status"] = f"not {verb} (grid {rule['grid']})"
        else:
            rule.update(status=verb, name=best_row(rule["row"], rule["cap"]))
        best[t] = rule
    return best


def best_rows(ws, choices: dict, refuse, targets=None,
              verb: str = "timed") -> tuple[dict, dict, dict]:
    """The timed one_shot_best rows {name: (spec, test traces)}, their facts, and the
    rule at each best target. The rival_choice records must name the same rules."""
    best = read_best(ws, choices, refuse, targets, verb)
    try:
        rules = TB.read_rules(ws, choices)
        for t, b in best.items():
            r = rules[t]
            if (r["reached"], r["row"], r["cap"]) != (b["reached"], b["row"], b["cap"]):
                raise refuse(f"{b['record']} names ({b['row']}, {b['cap']}), {r['record']} "
                             f"({r['row']}, {r['cap']})")
        timed = {t: rules[t] for t, b in best.items() if b["name"]}
        sweep, facts, _ = TB.fit_rules(ws, timed)
    except TB.BestRefused as err:
        raise refuse(f"T1d's reader: {err}") from err
    rows, row_facts = {}, {}
    for t, b in best.items():
        if not b["name"]:
            continue
        name = b["name"]
        if name not in rows:
            spec = _spec(sweep.rows[b["row"]][0], TB._cap(b["cap"]))
            assert spec is not None, f"{name}: cap below the row's first list size"
            rows[name] = (spec, ws.test)
            row_facts[name] = dict(
                LABEL, grid=list(spec.config.grid), max_list=spec.max_list, row=b["row"],
                cap=b["cap"], chosen_at_targets=[], source_records=[], choice_records=[],
                row_facts=facts[b["row"]])
        f = row_facts[name]
        f["chosen_at_targets"].append(t)
        f["choice_records"].append(b["record"])
        f["source_records"].append(b["source_record"])
        f["choice_git_sha"] = _one(f, "choice_git_sha", b["git_sha"])
        f["choice_committed_in"] = _one(f, "choice_committed_in", b["committed_in"])
    return rows, row_facts, best


def _one(facts: dict, key: str, value):
    """One value, or the sorted distinct values when targets disagree."""
    old = facts.get(key)
    values = sorted({v for v in (old if isinstance(old, list) else [old]) + [value]
                     if v is not None})
    return values[0] if len(values) == 1 else values


def _counted(ws, pair: str, t: float, cost: str) -> dict:
    """tuned/best's counted ratio for this pair and target, copied."""
    counted_cost = cost if cost in TB.COSTS else "ndist"
    path = ws.config.results_dir / TB.FOLDER / f"{pair}_{t}_{counted_cost}.json"
    if not path.exists():
        return {"record": str(path), "found": False, "cost": counted_cost}
    r = json.loads(path.read_text())
    return {"record": str(path), "found": True, "cost": counted_cost, "ratio": r.get("ratio"),
            "verdict": r.get("verdict"), "git_sha": r.get("git_sha"),
            "committed_in": TB.committed_in(path)}


def best_pair_records(ws, plan, folder, curves: dict, rs, best: dict, choices: dict,
                      chosen_rival, kind: str, bracket_max: float) -> list[dict]:
    """v1 against one_shot_best, and one_shot_best against one_shot at its tuned cap,
    at every best target (no ratio where a side was not timed)."""
    cfg, reach, out = ws.config, _reach(plan, bracket_max), []
    for t, b in best.items():
        ours = b["name"]
        chosen, chosen_status = chosen_rival(choices[t]["chosen_cap"])
        sides = {PAIRS[0]: ("budget_beam", ours), PAIRS[1]: (ours, chosen)}
        for pair, (mine, rival) in sides.items():
            both = mine is not None and rival is not None
            for cost in VS_RULE_COSTS:
                ratio = speedup_at(curves[rival], curves[mine], t, cost, rs) if both else None
                record: dict = dict(
                    experiment=cfg.name, kind=kind, target=t, pair=pair, cost=cost,
                    n_queries=len(plan.picked), label="tuned", tuned=True, **LABEL,
                    policy=mine, rival=rival, best_row=b["row"], best_cap=b["cap"],
                    best_status=b["status"], best_record=b["record"],
                    best_git_sha=b["git_sha"], one_shot_chosen_cap=choices[t]["chosen_cap"],
                    one_shot_chosen_status=chosen_status if pair == PAIRS[1] else None,
                    ratio=ratio, verdict=verdict(ratio),
                    target_in_range=mine is not None and reach(mine, t),
                    against_in_range=rival is not None and reach(rival, t),
                    rival_p99_over_ours=latency_ratio(curves[mine], curves[rival], 99.0, t, rs)
                    if both else None,
                    counted=_counted(ws, pair, t, cost))
                ws.record(folder, f"{pair}_{t}_{cost}", **record)
                c = record["counted"]
                out.append(dict(record, counted_ratio=c.get("ratio"),
                                counted_cost=c["cost"], counted_source=c["record"]
                                if c["found"] else f"missing: {c['record']}"))
    return out
