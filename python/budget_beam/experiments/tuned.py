"""Task V3: the tuned rows of `tuned_rows.py` through the pareto and disk views.

`tuned_pareto` times, in the same rotated passes, every row the pareto step times
(fixed ef, the other rules, Budget Beam v1, the library references) and the four
tuned rows (grid10, one_shot_grid10, cap256, one_shot_cap256), with pareto's
ladders (coarse knobs from half A, near-target points placed on half B, one point
past each end target), bracket rule and intervals, and reads every curve at
exactly the six curve targets on half B. The default rows are re-timed here so that
every comparison stays paired over the same passes; their records stay in this
folder and never replace the pareto step's. `tuned_disk` reads the same timings
through the disk model, as disk does with pareto's (`saved_timings.py`, step
"tuned"), and times its own only when they cannot be reused.

Records, under results/<experiment>/tuned/pareto/ and results/<experiment>/tuned/disk/:
- curve_<row>, <target>_<row>: as pareto's (disk's), with `label` ("tuned" or
  "default"); rows timed per query add p99_vs_fixed and p999_vs_fixed (disk:
  disk_p99_vs_fixed, disk_p999_vs_fixed, of modelled latency): the row's latency
  percentile over fixed ef's, both at exactly the target, with an interval over
  passes and queries. grid10's rows also give the share of the oracle's saving on
  their own grid (`*_own_grid`, against the rows oracle_grid10 and
  oracle_expansions_grid10);
- vs_rule_<target>_<cost>: v1 against the best other default rule, as pareto's;
- vs_<v1|one_shot>_<target>_<row>_<cost>: each tuned row against the default row it
  changes, paired (above 1: the tuned row costs less);
- vs_rule_<target>_<row>_<cost>: grid10 and cap256 against the cheapest other stopping
  rule, every one_shot variant included;
- v1_vs_<one_shot_cap256|one_shot_grid10>_<target>_<cost>: v1 against each tuned one-shot
  rival, and v1_vs_any_rule_<target>_<cost>: v1 against the cheapest of every stopping
  rule (the default rules and both tuned one-shots), every rival's ratio kept;
- tail_<target>_<metric>_<row> (pareto only): as pareto's.
"""
from __future__ import annotations

from ..evaluate import BRACKET_MAX, speedup_at, verdict
from ..policies import ORACLES
from ..views import best_rule, latency_at, latency_ratio, oracle_share
from .disk import VS_RULE_COSTS as DISK_COSTS
from .disk import disk_curves, disk_model, disk_record
from .estimate import plan_summary, print_plan
from .ladders import bracket_fields, check_brackets, plan_ladders, time_ladders
from .pareto import (VS_RULE_COSTS, oracle_shares, pareto_curves, tail_records, target_record,
                     vs_rule_records)
from .saved_timings import load_timings, save_timings
from .setup import Workspace
from .tuned_rows import BUDGET_BEAM_ROWS, GRID10_ORACLES, TUNED, label, tuned_rows

V1_RIVALS = ("one_shot_cap256", "one_shot_grid10")  # the tuned one-shot rivals of v1

STEP = "tuned"
ALL_ORACLES = tuple(ORACLES) + tuple(name + GRID10_ORACLES for name in ORACLES)
TAIL_QUANTILES = {"p99": 99.0, "p999": 99.9}


def _setup(ws: Workspace, with_references: bool, bracket_max: float):
    rows, facts = tuned_rows(ws)
    plan = plan_ladders(ws, with_references, bracket_max, rows)
    oracle_sets = {"": plan.traces_b, GRID10_ORACLES: plan.traces["grid10"]}
    extra = lambda name: {**label(name), **facts.get(name, {})}  # noqa: E731
    return plan, oracle_sets, extra


def _own_grid(name: str) -> bool:
    return name in TUNED and TUNED[name][1] == "grid10"


def _tail_latency(curves: dict, name: str, target: float, rs, cost: str = "seconds",
                  prefix: str = "") -> dict:
    """Each latency percentile over fixed ef's, both at exactly the target. For
    the disk model also the modelled percentile itself (the pareto records
    already hold svc_ms_p99_at_target and svc_ms_p999_at_target)."""
    curve = curves[name]
    if curve.pass_seconds is None:  # not timed, or timed per whole pass
        return {}
    out = {}
    for key, q in TAIL_QUANTILES.items():
        if cost == "disk":
            value = latency_at(curve, q, target, cost)
            out[f"disk_ms_{key}_at_target"] = None if value is None else value * 1e3
        out[f"{prefix}{key}_vs_fixed"] = latency_ratio(curves["fixed"], curve, q, target, rs,
                                                       cost)
    return out


def run_tuned_pareto(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg, targets = ws.config, ws.config.curve_targets
    folder = cfg.results_dir / STEP / "pareto"
    plan, oracle_sets, extra = _setup(ws, True, bracket_max)
    print_plan(ws, "tuned_pareto", plan)
    timed = time_ladders(ws, plan)
    # tuned_disk reuses these timings when it runs on the same code and config.
    timings_id = save_timings(cfg, plan.picked, plan.ladders, timed, list(plan.specs), STEP)
    curves, points, matches, rs = pareto_curves(ws, plan, timed, folder, timings_id,
                                                "tuned_pareto_curve", oracle_sets, extra)
    records = []
    for target in targets:
        for name in curves:
            record = target_record(ws, plan, curves, points, matches, name, target, rs,
                                   bracket_max, kind="tuned_pareto")
            record.update(extra(name), **_tail_latency(curves, name, target, rs))
            if _own_grid(name):
                record.update(oracle_shares(curves, curves[name], target, rs, GRID10_ORACLES,
                                            "_own_grid"))
            ws.record(folder, f"{target}_{name}", **record)
            records.append(record)
    check_brackets(records, bracket_max)
    n = len(plan.picked)
    return (records +
            vs_rule_records(ws, folder, curves, targets, rs, n, VS_RULE_COSTS,
                            "tuned_pareto_vs_rule") +
            pairing_records(ws, plan, folder, curves, rs, VS_RULE_COSTS, "tuned_pareto_vs",
                            bracket_max) +
            v1_pair_records(ws, plan, folder, curves, rs, VS_RULE_COSTS,
                            "tuned_pareto_v1_vs", bracket_max) +
            tail_records(ws, folder, curves, targets, rs, n, "tuned_pareto_tail",
                         ALL_ORACLES))


def run_tuned_disk(ws: Workspace, bracket_max: float = BRACKET_MAX) -> list[dict]:
    cfg, targets = ws.config, ws.config.curve_targets
    folder = cfg.results_dir / STEP / "disk"
    model = disk_model(ws)
    plan, oracle_sets, extra = _setup(ws, False, bracket_max)
    timed, source = load_timings(cfg, plan.picked, plan.ladders, list(plan.specs), STEP)
    if timed is None:
        print(f"tuned_disk: timing its own ladders ({source})")
        print_plan(ws, "tuned_disk", plan)
        timed, source = time_ladders(ws, plan), {"timings_from": "tuned_disk"}
    else:
        print(plan_summary("tuned_disk", plan, cfg.timing["reps"], None)
              + f"; reusing tuned_pareto's timings (run {source['timings_id'][:8]}), "
              "nothing timed")
    curves, matches, rs = disk_curves(ws, plan, timed, model, folder, oracle_sets)
    records = []
    for target in targets:
        for name in curves:
            record = disk_record(ws, plan, curves, matches, name, target, rs, bracket_max,
                                 model, source, kind="tuned_disk")
            record.update(extra(name), **_tail_latency(curves, name, target, rs, "disk",
                                                       "disk_"))
            if _own_grid(name):
                record["oracle_share_reads_own_grid"] = oracle_share(
                    curves["fixed"], curves[name], curves["oracle_expansions" + GRID10_ORACLES],
                    target, "reads", rs)
            ws.record(folder, f"{target}_{name}", **record)
            records.append(record)
    check_brackets(records, bracket_max)
    return (records +
            vs_rule_records(ws, folder, curves, targets, rs, len(plan.picked), DISK_COSTS,
                            "tuned_disk_vs_rule") +
            pairing_records(ws, plan, folder, curves, rs, DISK_COSTS, "tuned_disk_vs",
                            bracket_max) +
            v1_pair_records(ws, plan, folder, curves, rs, DISK_COSTS, "tuned_disk_v1_vs",
                            bracket_max))


def pairing_records(ws: Workspace, plan, folder, curves: dict, rs, costs, kind: str,
                    bracket_max: float = BRACKET_MAX) -> list[dict]:
    """Each tuned row against the default row it changes, and grid10 and cap256
    against the best other stopping rule (any rule but fixed ef and Budget Beam's
    rows: the default rules and both one_shot variants). With folder None the
    records are only computed (tuned_pairs checks the committed ones)."""
    rules, reach = _rules(plan), _reach(plan, bracket_max)
    records = []
    for target in ws.config.curve_targets:
        for name, (default, _) in TUNED.items():
            against = "v1" if default == "budget_beam" else default
            for cost in costs:
                base = dict(experiment=ws.config.name, kind=kind, target=target, policy=name,
                            cost=cost, n_queries=len(plan.picked),
                            target_in_range=reach(name, target), **label(name))
                ratio = speedup_at(curves[default], curves[name], target, cost, rs)
                record = dict(base, against=against, against_row=default, rival=default,
                              ratio=ratio, verdict=verdict(ratio),
                              against_in_range=reach(default, target))
                _write(ws, folder, f"vs_{against}_{target}_{name}_{cost}", record)
                records.append(record)
                if name not in BUDGET_BEAM_ROWS:
                    continue
                best = best_rule(curves, rules, target, cost, rs, ours=name)
                record = dict(base, against="best_rule", against_row=best["rival"],
                              against_in_range=best["rival"] is not None,
                              rules_compared=rules, **best)
                _write(ws, folder, f"vs_rule_{target}_{name}_{cost}", record)
                records.append(record)
    return records


def v1_pair_records(ws: Workspace, plan, folder, curves: dict, rs, costs, kind: str,
                    bracket_max: float = BRACKET_MAX, extra: dict | None = None,
                    rivals=V1_RIVALS, any_rule: bool = True) -> list[dict]:
    """Budget Beam v1 against each rival row (by default the tuned one-shots), and,
    with `any_rule`, against the cheapest of every stopping rule but fixed ef, the
    library references, the oracles and Budget Beam's rows (the default rules and
    both tuned one-shots). Ratio: the rival's cost / v1's. `extra` adds fields to
    every record (tuned_pairs: where the timings came from)."""
    rules, reach = _rules(plan), _reach(plan, bracket_max)
    records = []
    for target in ws.config.curve_targets:
        for cost in costs:
            base = dict(experiment=ws.config.name, kind=kind, target=target,
                        policy="budget_beam", cost=cost, n_queries=len(plan.picked),
                        target_in_range=reach("budget_beam", target), **label("budget_beam"),
                        **(extra or {}))
            for rival in rivals:
                ratio = speedup_at(curves[rival], curves["budget_beam"], target, cost, rs)
                record = dict(base, against=rival, rival=rival,
                              rival_label=label(rival)["label"], ratio=ratio,
                              verdict=verdict(ratio), against_in_range=reach(rival, target))
                _write(ws, folder, f"v1_vs_{rival}_{target}_{cost}", record)
                records.append(record)
            if not any_rule:
                continue
            best = best_rule(curves, rules, target, cost, rs)
            rival = best["rival"]
            record = dict(base, against="any_rule", against_in_range=rival is not None,
                          rival_label=None if rival is None else label(rival)["label"],
                          rules_compared=rules,
                          rules_in_range={name: reach(name, target) for name in rules}, **best)
            _write(ws, folder, f"v1_vs_any_rule_{target}_{cost}", record)
            records.append(record)
    return records


def _rules(plan) -> list[str]:
    """Every stopping rule of the plan but fixed ef and Budget Beam's rows (the
    references and oracles are not in `plan.specs`)."""
    return [name for name in plan.specs if name != "fixed" and name not in BUDGET_BEAM_ROWS]


def _reach(plan, bracket_max: float):
    return lambda name, t: bracket_fields(plan.candidates.get(name), t,
                                          bracket_max)["target_in_range"]


def _write(ws: Workspace, folder, name: str, record: dict) -> None:
    if folder is not None:
        ws.record(folder, name, **record)
