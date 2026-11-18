"""Task T1d: the strongest one-shot found on half A (R1 of Nov 17), read once on half B.

R1's rival_choice picked, per curve target on half A, the (row, cap) with the
fewest distances among 16 one-shot rows at every tuned_caps cap. Its rule says
that rival becomes a labelled row, one_shot_best, read once on half B. Here the
rule is read from the committed record and never chosen again; the row is
fitted by R1's own code (`ablate_rows.build_row`, `ablate_choice.CapSweep`), and
its half-A distances at exactly the target must equal the record's to 1e-9
before half B is read. Rows on another grid (at32, at48) are traced on half B
into $BUDGET_BEAM_DATA/<exp>/tuned_best/. Counted work only, nothing timed.

Records, under results/<experiment>/tuned/best/ only (all labelled tuned):
- choice_<target>_one_shot_best: the rule, its source record, its half-A and
  half-B distances at the target, in-range flags and bracket;
- <pair>_<target>_<cost>: paired intervals over half-B queries (ratio = the
  rival's cost / ours, above 1: ours is cheaper): v1_vs_one_shot_best and
  one_shot_best_vs_one_shot_chosen (one_shot at its committed tuned_caps cap);
- runs: how many times the step has run here (a second run needs `again`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import records as rec
from ..config import data_dir
from ..evaluate import Curve, Resamples, bracket, in_range, speedup_at, verdict
from . import ablate_choice as C
from . import ablate_rows as R
from .ablate_grids import grid_search, traced, with_plain_lists
from .setup import Workspace
from .tuned_caps import CAPS, N_BOOT, _summary, cap_name, cap_spec, counted_curve
from .tuned_caps_timed import committed_in, read_choices
from .tuned_pairs import uncommitted

STEP = "tuned_best"
FOLDER = "tuned/best"
RIVAL = "one_shot_best"
RUNS = "runs"
COSTS = ("ndist", "nexp")
# Folders this step reads and never writes (a test checks them byte for byte).
PROTECTED = ("tuned/caps", "tuned/pairs", "tuned/pareto", "tuned/disk", "tuned/caps_timed",
             "ablate")
LABEL = dict(label="tuned", tuned=True, variant_of="one_shot", chosen_on="half_a",
             chosen_in="R1 of Nov 17 (ablate rival_choice, DECISIONS 59)", read_on="half_b",
             reading="counted, read once")


class BestRefused(RuntimeError):
    """The rule cannot be read on half B; nothing was written."""

    def __init__(self, detail: str):
        super().__init__(f"{STEP} refused: {detail}. Nothing written")


def _cap(name):
    """A record's cap (an int or "none") as a policy's max_list."""
    return None if name == "none" else int(name)


def _num(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def _or_nan(x) -> float:
    return np.nan if x is None else float(x)


def previous_runs(folder: Path) -> list[dict]:
    path = folder / f"{RUNS}.json"
    return json.loads(path.read_text())["runs"] if path.exists() else []


def read_rules(ws: Workspace, choices: dict) -> dict:
    """{target: the rule in the committed rival_choice record} (clean, committed, the
    config being run, today's caps, and the tuned_caps choice it was paired with)."""
    cfg = ws.config
    folder = cfg.results_dir / "ablate" / C.FOLDER
    changed = uncommitted([folder])
    if changed:
        raise BestRefused(f"uncommitted changes in {folder}: {changed[:5]}")
    one_shots = {a.name: a for a in R.ablations() if a.kind == "one_shot"}
    config, caps = rec.resolved(cfg), [cap_name(c) for c in CAPS]
    rules = {}
    for t in cfg.curve_targets:
        path = folder / f"{C.CHOICE}_{t}.json"
        if not path.exists():
            raise BestRefused(f"no rival_choice record {path}; run R1 and commit it")
        r = json.loads(path.read_text())
        problem = ("it was made on a dirty tree" if r.get("git_dirty") is not False else
                   "it was made with another config" if r.get("config") != config else
                   f"it chose among other caps ({r.get('caps')})" if r.get("caps") != caps else
                   "it was paired with another tuned_caps record"
                   if r.get("tuned_caps_record") != choices[t]["record"] or
                   r.get("one_shot_tuned_cap") != choices[t]["chosen_cap"] else
                   f"it names an unknown one-shot row {r.get('chosen_row')}"
                   if r.get("reached") and (r.get("chosen_row") not in one_shots or
                                            r.get("chosen_row") not in r.get("rows", [])) else
                   None)
        if problem:
            raise BestRefused(f"{path}: {problem}")
        rules[t] = dict(reached=bool(r.get("reached")), row=r.get("chosen_row"),
                        cap=r.get("chosen_cap"), dist_a=r.get("chosen_dist_a"),
                        record=str(path), git_sha=r.get("git_sha"),
                        committed_in=committed_in(path))
    return rules


def fit_rules(ws: Workspace, rules: dict):
    """Each named row fitted as R1 fits it, every rule's half-A distances checked."""
    ctx = R.Context(ws, ws.test.subset(ws.half_a))
    rows, facts, grids = {}, {}, {}
    for name in sorted({r["row"] for r in rules.values() if r["reached"]}):
        a = next(a for a in R.ablations() if a.name == name)
        print(f"{STEP}: fitting {name} as R1 does: {a.changed}")
        row = R.build_row(ctx, a)
        rows[name], facts[name], grids[name] = (row.spec, ctx.on_grid(a.grid)[1]), row.facts, \
            a.grid
    sweep = C.CapSweep(rows, ws.config.curve_targets)
    for t, r in rules.items():
        if not r["reached"]:
            continue
        ours = sweep.dist_a(r["row"], _cap(r["cap"]), t)
        if ours is None or r["dist_a"] is None or \
                not np.isclose(ours, r["dist_a"], rtol=C.MATCH_RTOL, atol=0):
            raise BestRefused(f"{r['row']} at cap {r['cap']} has {ours} distances at {t} on "
                              f"half A, {r['record']} {r['dist_a']}")
    return sweep, facts, grids


def half_b_traces(ws: Workspace, grid: str, picked, plain_b):
    """Half-B traces on a row's grid: the default test traces, or traced once on that
    grid into this step's cache."""
    if grid == "default":
        return plain_b, "default test traces"
    search = grid_search(ws, grid)
    path = data_dir() / ws.config.name / STEP / f"traces_{grid}_half_b.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{STEP}: half-B traces on the {grid} grid ({path})")
    traces = traced(ws, search, path, ws.bundle.test[picked], ws.bundle.kth_test[picked])
    return with_plain_lists(traces, plain_b, search, path), str(path)


def write_runs(ws: Workspace, folder: Path, runs: list[dict]) -> None:
    ws.record(folder, RUNS, kind=f"{STEP}_runs", experiment=ws.config.name, n_runs=len(runs),
              runs=runs)


def run_tuned_best(ws: Workspace, again: bool = False) -> list[dict]:
    cfg, targets = ws.config, tuple(ws.config.curve_targets)
    folder = cfg.results_dir / FOLDER
    runs = previous_runs(folder)
    if runs and not again:
        raise BestRefused(f"it has run {len(runs)} time(s) on {cfg.name} ({folder / RUNS}"
                          ".json); half B is read once, pass --again to read it again")
    choices = read_choices(ws, BestRefused)
    rules = read_rules(ws, choices)
    sweep, facts, grids = fit_rules(ws, rules)  # every refusal happens before half B
    state = rec.code_state()
    runs = runs + [dict(run=len(runs) + 1, again=bool(again), git_sha=state["git_sha"],
                        git_dirty=state["git_dirty"], records_written=False)]
    write_runs(ws, folder, runs)

    picked = ws.half_b[: cfg.timing["max_queries"]]
    plain_b = ws.test.subset(picked)
    curves: dict[tuple, Curve] = {("v1", None): counted_curve(cap_spec(ws, "budget_beam", None), plain_b)}
    for t, choice in choices.items():
        if choice["chosen_cap"] is not None:
            cap = _cap(choice["chosen_cap"])
            curves.setdefault(("one_shot", cap), counted_curve(cap_spec(ws, "one_shot", cap),
                                                               plain_b))
    on_b = {}
    for name, grid in grids.items():
        on_b[name] = half_b_traces(ws, grid, picked, plain_b)
    for r in rules.values():
        if r["reached"]:
            key = (r["row"], _cap(r["cap"]))
            if key not in curves:
                spec = C._spec(sweep.rows[r["row"]][0], key[1])
                curves[key] = counted_curve(spec, on_b[r["row"]][0])
    summary = {key: _summary(curve, targets) for key, curve in curves.items()}
    rs = Resamples(len(picked), 1, N_BOOT)
    common = dict(experiment=cfg.name, **LABEL, run=len(runs), n_queries_a=len(ws.half_a),
                  n_queries=len(picked), caps=[cap_name(c) for c in CAPS])

    def at_b(key, t, cost="ndist"):
        return _num(summary[key]["at"][t][cost]) if key in summary else None

    def reaches_b(key, t):
        return key in summary and in_range(summary[key]["span"], t)

    def chosen_key(t):
        cap = choices[t]["chosen_cap"]
        return None if cap is None else ("one_shot", _cap(cap))

    for t in targets:  # one_shot at its tuned cap must read on B as tuned_caps read it
        committed_b = _num(json.loads(Path(choices[t]["record"]).read_text()).get(
            "dist_b_at_target"))
        ours = at_b(chosen_key(t), t) if chosen_key(t) else None
        if chosen_key(t) and not np.isclose(_or_nan(ours), _or_nan(committed_b),
                                            rtol=C.MATCH_RTOL, atol=0, equal_nan=True):
            raise ValueError(f"{STEP} at {t}: one_shot at cap {choices[t]['chosen_cap']} has "
                             f"{ours} distances on half B, {choices[t]['record']} "
                             f"{committed_b}; no record written")
    out = []
    for t in targets:
        r, choice = rules[t], choices[t]
        best = (r["row"], _cap(r["cap"])) if r["reached"] else None
        chosen = chosen_key(t)
        s_a = sweep.summary.get(best, {})
        s_b = summary.get(best, {})
        record = dict(
            common, kind=STEP, target=t, policy=RIVAL, rule=RIVAL, reached_on_a=r["reached"],
            chosen_row=r["row"], chosen_cap=r["cap"],
            grid=grids.get(r["row"]), predicts_at_list=(facts.get(r["row"]) or {}).get(
                "predicts_at_list", int(cfg.grid[0])) if r["reached"] else None,
            source_record=r["record"], source_git_sha=r["git_sha"],
            source_committed_in=r["committed_in"], source_chosen_dist_a=r["dist_a"],
            dist_a_at_target=sweep.dist_a(*best, t) if best else None,
            matches_source_record=True if best else None, target_in_range_a=r["reached"],
            recall_range_a=list(s_a["span"]) if s_a else None,
            dist_b_at_target=at_b(best, t), exp_b_at_target=at_b(best, t, "nexp"),
            target_in_range=reaches_b(best, t),
            recall_range_b=list(s_b["span"]) if s_b else None,
            bracket=bracket(s_b["recall"], t) if s_b else None,
            half_b_traces=on_b[r["row"]][1] if best else None,
            v1_dist_b_at_target=at_b(("v1", None), t),
            one_shot_chosen_cap=choice["chosen_cap"], one_shot_chosen_record=choice["record"],
            one_shot_chosen_git_sha=choice["git_sha"],
            one_shot_chosen_dist_b_at_target=at_b(chosen, t),
            one_shot_chosen_matches_tuned_caps=True if chosen else None,
            row_facts=facts.get(r["row"]) if best else None)
        ws.record(folder, f"choice_{t}_{RIVAL}", **record)
        out.append(record)
        pairs = {f"v1_vs_{RIVAL}": (("budget_beam", ("v1", None)), (RIVAL, best)),
                 f"{RIVAL}_vs_one_shot_chosen": ((RIVAL, best), ("one_shot", chosen))}
        for pair, ((ours, our_key), (rival, rival_key)) in pairs.items():
            for cost in COSTS:
                ratio = speedup_at(curves[rival_key], curves[our_key], t, cost, rs) \
                    if our_key and rival_key else None
                record = dict(
                    common, kind=f"{STEP}_vs", target=t, pair=pair, cost=cost, policy=ours,
                    row=our_key[0] if our_key else None,
                    cap=cap_name(our_key[1]) if our_key else None, rival=rival,
                    rival_row=rival_key[0] if rival_key else None,
                    rival_cap=cap_name(rival_key[1]) if rival_key else None,
                    ratio=ratio, verdict=verdict(ratio),
                    target_in_range=bool(our_key) and reaches_b(our_key, t),
                    against_in_range=bool(rival_key) and reaches_b(rival_key, t))
                ws.record(folder, f"{pair}_{t}_{cost}", **record)
                out.append(record)
    runs[-1]["records_written"] = True
    write_runs(ws, folder, runs)
    return out + [dict(kind=f"{STEP}_runs", experiment=cfg.name, n_runs=len(runs))]
