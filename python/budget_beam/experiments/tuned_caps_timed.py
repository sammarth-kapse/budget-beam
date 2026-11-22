"""Task T2: one_shot timed at the caps that tuned_caps chose on half A.

tuned_caps (T1b, T1c) picks one_shot's cap per curve target on half A, in counted
work. Here the caps it chose (`--caps`, e.g. 48 64 128) are timed beside fixed ef,
Budget Beam v1, one_shot and one_shot_cap256, in the same rotated passes, with
tuned_pareto's ladders, bracket rule and intervals. No library references (time
speedups are against fixed ef), no grid10 rows, no oracles and no capped Budget
Beam rows: where one_shot chose these caps, Budget Beam's own chosen caps are
within 0.01 of v1 in distances (docs/DECISIONS.md row 57).

A cap is timed only if it is one of tuned_caps' CAPS other than 256 and none and
is one_shot's chosen cap in a committed choice record
(results/<exp>/tuned/caps/choice_<target>_one_shot.json) at some curve target.
Those records must be clean, made with the config being run and today's
candidate list. Otherwise the step refuses and writes nothing. Caps are read from
the records and never chosen again here.

Records go to results/<exp>/tuned/caps_timed/ only, and timings to
tuned_caps_timed_timings.npz: quiet run 5's tuned records and tuned_timings.npz,
which tuned_pairs depends on, are never written.
- curve_<row>, <target>_<row>: as tuned_pareto's. one_shot_cap<L> is labelled
  tuned, variant_of one_shot, change cap<L>, chosen_on half_a, with the targets
  and choice records that chose L. budget_beam, one_shot and one_shot_cap256 also
  hold `committed`: their time speedup in the committed pareto record
  (tuned/pareto for one_shot_cap256), copied and never recomputed;
- v1_vs_<rival>_<target>_<cost>: tuned.v1_pair_records over this step's rivals
  (ratio = the rival's cost / v1's), with `rival_p99_over_v1`; the
  one_shot_cap256 ones hold `committed`, the tuned/pairs/pareto record's ratio;
- v1_vs_one_shot_chosen_<target>_<cost>: v1 against one_shot at the cap the
  committed choice record names for that target.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import records as rec
from ..evaluate import BRACKET_MAX
from ..views import latency_ratio
from .estimate import print_plan
from .ladders import check_brackets, plan_ladders, time_ladders
from .pareto import VS_RULE_COSTS, pareto_curves, target_record
from .saved_timings import save_timings
from .setup import Workspace
from .tuned import _tail_latency, v1_pair_records
from .tuned_caps import CAPS, cap_name
from .tuned_caps import STEP as CAPS_FOLDER
from .tuned_pairs import uncommitted
from .tuned_rows import CAP, CAP_ROW, default_rows, label, one_shot_cap_row

STEP = "tuned_caps_timed"  # also names the saved timings: tuned_caps_timed_timings.npz
FOLDER = "tuned/caps_timed"
DEFAULT_ROWS = ("fixed", "budget_beam", "one_shot")
TIMED_ANYWAY = (CAP, None)  # as one_shot_cap256 and one_shot
# row -> the folder (under results/<exp>/) of the committed record of its time speedup
COMMITTED_ROWS = {"budget_beam": "pareto", "one_shot": "pareto", "one_shot_cap256": "tuned/pareto"}
COMMITTED_PAIRS = "tuned/pairs/pareto"  # v1_vs_one_shot_cap256_<target>_<cost>


class CapsRefused(RuntimeError):
    """The caps cannot be timed; nothing was written."""

    def __init__(self, detail: str):
        super().__init__(f"tuned_caps_timed refused: {detail}. Nothing written")


def cap_row(cap: int) -> str:
    return f"{CAP_ROW}{cap}"


def committed_in(path: Path) -> str | None:
    """The last commit that changed `path` (None when git cannot say)."""
    out = rec._git("log", "-1", "--format=%h", "--", str(Path(path).resolve()))
    return (out.strip() or None) if out else None


# Config fields in which a graph_from experiment may differ from its source and
# still read the source's choice records (task K1-a): its name and source, how its
# timed searches read the graph, and which curve targets it reads. Anything else
# (k, grid, models, policies) changes what tuned_caps would choose.
SOURCE_FREE = ("name", "graph_from", "storage", "curve_targets")


def choices_folder(cfg) -> Path:
    """The tuned_caps records to read: the experiment's own, or, when it has none and
    searches another experiment's graph (graph_from), the source experiment's."""
    own = cfg.results_dir / CAPS_FOLDER
    if cfg.graph_from and not any(own.glob("choice_*_one_shot.json")):
        return Path("results") / cfg.graph_from / CAPS_FOLDER
    return own


def same_choice_config(record_config: dict | None, cfg) -> bool:
    """The record was made with this config, or with its source's (SOURCE_FREE aside)."""
    mine = rec.resolved(cfg)
    if record_config == mine:
        return True
    if not cfg.graph_from or not isinstance(record_config, dict):
        return False
    strip = lambda c: {k: v for k, v in c.items() if k not in SOURCE_FREE}  # noqa: E731
    return record_config.get("name") == cfg.graph_from and strip(record_config) == strip(mine)


def read_choices(ws: Workspace, refuse=CapsRefused) -> dict:
    """{target: one_shot's choice in the committed tuned_caps record}: the cap (an
    int, "none", or None when no cap reaches the target on half A) and the record.
    `refuse(detail)` makes the exception raised when a record cannot be used. An
    experiment with graph_from and no records of its own reads its source's
    (`choices_folder`; the record path names the source)."""
    cfg = ws.config
    folder = choices_folder(cfg)
    changed = uncommitted([folder])
    if changed:
        raise refuse(f"uncommitted changes in {folder}: {changed[:5]}")
    caps = [cap_name(c) for c in CAPS]
    choices = {}
    for t in cfg.curve_targets:
        path = folder / f"choice_{t}_one_shot.json"
        if not path.exists():
            raise refuse(f"no choice record {path}; run tuned_caps and commit it")
        record = json.loads(path.read_text())
        if record.get("git_dirty") is not False:
            raise refuse(f"{path} was made on a dirty tree")
        if not same_choice_config(record.get("config"), cfg):
            raise refuse(f"{path} was made with another config")
        if record.get("caps") != caps:
            raise refuse(f"{path} chose among other caps ({record.get('caps')})")
        choices[t] = dict(chosen_cap=record.get("chosen_cap"), record=str(path),
                          git_sha=record.get("git_sha"), committed_in=committed_in(path))
    return choices


def check_caps(caps, choices: dict) -> dict:
    """{cap: the curve targets at which tuned_caps chose it for one_shot}."""
    allowed = [c for c in CAPS if c not in TIMED_ANYWAY]
    if not caps:
        raise CapsRefused(f"--caps names no cap (any of {allowed})")
    if len(set(caps)) != len(caps):
        raise CapsRefused(f"--caps repeats a cap: {list(caps)}")
    chosen = {t: c["chosen_cap"] for t, c in choices.items()}
    at = {}
    for cap in sorted(caps):
        if cap not in allowed:
            raise CapsRefused(f"cap {cap} is not one of tuned_caps' caps other than "
                              f"{CAP} and none ({allowed})")
        at[cap] = [t for t, c in chosen.items() if c == cap]
        if not at[cap]:
            raise CapsRefused(f"tuned_caps chose cap {cap} for one_shot at no curve target "
                              f"(its choices: {chosen})")
    return at


def chosen_rival(cap, timed_caps) -> tuple[str | None, str]:
    """The row that is one_shot at the chosen cap, and whether it was timed."""
    if cap is None:
        return None, "no cap reaches the target on half A"
    if cap == "none":
        return "one_shot", "timed"
    if cap == CAP or cap in timed_caps:
        return cap_row(cap), "timed"
    return None, "not timed"


def _one_or_all(values: list):
    unique = sorted({v for v in values if v is not None})
    return unique[0] if len(unique) == 1 else unique


def cap_rows(ws: Workspace, at: dict, choices: dict) -> tuple[dict, dict]:
    """{name: (spec, test traces)} of the timed rows, and the cap rows' facts."""
    defaults = default_rows(ws)
    missing = [name for name in DEFAULT_ROWS if name not in defaults]
    if missing:
        raise CapsRefused(f"the config runs no {missing}")
    rows = {name: defaults[name] for name in defaults if name in DEFAULT_ROWS}
    facts = {}
    for cap in (CAP,) + tuple(at):
        rows[cap_row(cap)], facts[cap_row(cap)] = one_shot_cap_row(ws, cap)
    for cap, targets in at.items():
        mine = [choices[t] for t in targets]
        facts[cap_row(cap)].update(
            chosen_on="half_a", chosen_at_targets=targets,
            choice_records=[c["record"] for c in mine],
            choice_git_sha=_one_or_all([c["git_sha"] for c in mine]),
            choice_committed_in=_one_or_all([c["committed_in"] for c in mine]))
    return rows, facts


def _committed(path: Path, keys) -> dict:
    """Fields of a committed record, copied (found False when it is missing)."""
    if not path.exists():
        return {"record": str(path), "found": False}
    record = json.loads(path.read_text())
    return {"record": str(path), "found": True, "git_sha": record.get("git_sha"),
            "committed_in": committed_in(path), **{key: record.get(key) for key in keys}}


def run_tuned_caps_timed(ws: Workspace, caps=None, bracket_max: float = BRACKET_MAX,
                         best: bool = False, plan_only: bool = False) -> list:
    """`best` (T2b) also times one_shot_best's rows (tuned_caps_best); `plan_only`
    prints the ladder plan and its estimate, then stops, timing and writing nothing."""
    cfg, targets = ws.config, ws.config.curve_targets
    choices = read_choices(ws)
    at = check_caps(list(caps or []), choices)
    rows, facts = cap_rows(ws, at, choices)
    rules = {}
    if best:
        from . import tuned_caps_best as B  # here: tuned_best imports this module
        best_rows, best_facts, rules = B.best_rows(ws, choices, CapsRefused)
        rows.update(best_rows)
        facts.update(best_facts)  # every refusal happens before this line
    folder = cfg.results_dir / FOLDER
    print(f"{STEP}: one_shot at caps " + ", ".join(f"{cap} (chosen at {t})"
                                                   for cap, t in at.items()) +
          f", from the choice records in {choices_folder(cfg)} (made at "
          f"{_one_or_all([c['git_sha'] for c in choices.values()])})")
    if rules:
        print(f"{STEP} --best: " + "; ".join(f"{t}: {r['row']} cap {r['cap']} ({r['status']})"
                                             for t, r in rules.items()))
    plan = plan_ladders(ws, False, bracket_max, rows)
    print_plan(ws, STEP, plan)
    if plan_only:
        return []
    timed = time_ladders(ws, plan)
    timings_id = save_timings(cfg, plan.picked, plan.ladders, timed, list(plan.specs), STEP)
    extra = lambda name: {**label(name), **facts.get(name, {})}  # noqa: E731
    curves, points, matches, rs = pareto_curves(ws, plan, timed, folder, timings_id,
                                                f"{STEP}_curve", {}, extra)
    out = []
    for target in targets:
        for name in curves:
            record = target_record(ws, plan, curves, points, matches, name, target, rs,
                                   bracket_max, kind=STEP)
            record.update(extra(name), **_tail_latency(curves, name, target, rs))
            if name in COMMITTED_ROWS:
                record["committed"] = _committed(
                    cfg.results_dir / COMMITTED_ROWS[name] / f"{target}_{name}.json",
                    ("time_speedup", "baseline", "time_speedup_vs_fixed"))
            ws.record(folder, f"{target}_{name}", **record)
            out.append(record)
    check_brackets(out, bracket_max)
    pairs = pair_records(ws, plan, folder, curves, rs, choices, tuple(at), bracket_max)
    if best:
        pairs += B.best_pair_records(ws, plan, folder, curves, rs, rules, choices,
                                     lambda cap: chosen_rival(cap, tuple(at)), f"{STEP}_best",
                                     bracket_max)
    return out + pairs + night_to_night(out, pairs) + row_facts(out)


def pair_records(ws: Workspace, plan, folder, curves: dict, rs, choices: dict, caps,
                 bracket_max: float) -> list[dict]:
    """v1 against each timed one-shot, and against one_shot at each target's chosen cap."""
    cfg = ws.config
    rivals = ("one_shot", cap_row(CAP)) + tuple(cap_row(c) for c in caps)
    pairs = v1_pair_records(ws, plan, None, curves, rs, VS_RULE_COSTS, f"{STEP}_v1_vs",
                            bracket_max, rivals=rivals, any_rule=False)
    p99 = {(rival, t): latency_ratio(curves["budget_beam"], curves[rival], 99.0, t, rs)
           for rival in rivals for t in cfg.curve_targets}
    by_key = {}
    for record in pairs:
        t, cost, rival = record["target"], record["cost"], record["rival"]
        record["rival_p99_over_v1"] = p99[rival, t]
        if rival == cap_row(CAP):
            record["committed"] = _committed(
                cfg.results_dir / COMMITTED_PAIRS / f"v1_vs_{rival}_{t}_{cost}.json",
                ("ratio", "verdict", "timings_git_sha"))
        ws.record(folder, f"v1_vs_{rival}_{t}_{cost}", **record)
        by_key[rival, t, cost] = record
    chosen = []
    for t in cfg.curve_targets:
        choice = choices[t]
        rival, status = chosen_rival(choice["chosen_cap"], caps)
        for cost in VS_RULE_COSTS:
            paired = by_key.get((rival, t, cost), {})
            record = dict(
                experiment=cfg.name, kind=f"{STEP}_chosen", target=t, policy="budget_beam",
                cost=cost, n_queries=len(plan.picked), **label("budget_beam"),
                against="one_shot_chosen", chosen_cap=choice["chosen_cap"],
                chosen_on="half_a", status=status, rival=rival,
                choice_record=choice["record"], choice_git_sha=choice["git_sha"],
                choice_committed_in=choice["committed_in"],
                target_in_range=by_key[rivals[0], t, cost]["target_in_range"],
                against_in_range=paired.get("against_in_range"), ratio=paired.get("ratio"),
                verdict=paired.get("verdict"),
                rival_p99_over_v1=paired.get("rival_p99_over_v1"))
            ws.record(folder, f"v1_vs_one_shot_chosen_{t}_{cost}", **record)
            chosen.append(record)
    return pairs + chosen


def night_to_night(at_target: list[dict], pairs: list[dict]) -> list[dict]:
    """Table rows only: each re-timed value beside the committed one it repeats
    (both are in this step's records)."""
    rows = []
    for r in at_target:
        if "committed" in r:
            c = r["committed"]
            rows.append(dict(kind=f"{STEP}_committed", target=r["target"], row=r["policy"],
                             cost="seconds", value="time_speedup",
                             retimed=r.get("time_speedup"), baseline=r.get("baseline"),
                             committed=c.get("time_speedup"),
                             committed_baseline=c.get("baseline"),
                             committed_git_sha=c.get("git_sha"), committed_source=c["record"]
                             if c["found"] else f"missing: {c['record']}",
                             target_in_range=r["target_in_range"]))
    for r in pairs:
        if "committed" in r:
            c = r["committed"]
            rows.append(dict(kind=f"{STEP}_committed", target=r["target"],
                             row=f"v1_vs_{r['rival']}", cost=r["cost"], value="ratio",
                             retimed=r["ratio"], committed=c.get("ratio"),
                             committed_git_sha=c.get("git_sha"), committed_source=c["record"]
                             if c["found"] else f"missing: {c['record']}",
                             target_in_range=r["target_in_range"],
                             against_in_range=r["against_in_range"],
                             against=r["against"]))
    return rows


def row_facts(at_target: list[dict]) -> list[dict]:
    """Table rows only: what each timed row is (from its first at-target record)."""
    first = {}
    for r in at_target:
        first.setdefault(r["policy"], r)
    text = lambda v: ", ".join(map(str, v)) if isinstance(v, list) else v  # noqa: E731
    return [dict({key: text(r.get(key)) for key in (
        "policy", "label", "variant_of", "change", "max_list", "chosen_on",
        "chosen_at_targets", "choice_git_sha", "choice_committed_in",
        "live_matches_replay")}, kind=f"{STEP}_row") for r in first.values()]
