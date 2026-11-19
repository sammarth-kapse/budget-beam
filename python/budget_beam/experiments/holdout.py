"""Task F: the `holdout` step. Frozen graph, models and half-A knobs, read once
on a holdout query file (fresh MS MARCO queries; task O: GIST1M's official ones).

Nothing is built, trained or chosen here. The graph, traces and models are the
experiment's cached ones; every knob is the half-A calibration (`calibrate`, on
half A only, never on the holdout queries), checked against the committed offline
records; the rivals' caps and rules come from the committed tuned_caps and
tuned/best records (T2's and T1d's readers; one_shot_best refitted by T1d's code,
default-grid rules only, others "not read (grid <name>)"). The holdout queries are
traced once on the frozen graph, with list curves, and cached under
$BUDGET_BEAM_DATA/<exp>/holdout/. Counted work only, nothing timed.

Rows: every configured policy, one_shot_cap256, one_shot_chosen (one_shot at the
cap the committed tuned_caps record chose for that target) and one_shot_best.
Records, under results/<exp>/holdout/<holdout name>/ (labelled "holdout"):
- check: the holdout file, its digest, the content and ground-truth checks, the
  near-train shares, the offline knob check and the frozen files' digests;
- knob_<target>_<row>: (a) recall and distances on the holdout queries at the
  half-A knob for that target, beside half A's own at that knob;
- <target>_<row>: (b) distances and expansions at exactly the target on the
  holdout queries, read off the row's whole candidate ladder (so a bracket wider
  than 0.3 points is a knob limit, never a placement choice);
- budget_beam_vs_<rival>_<target>_<cost>_<subset>: Budget Beam against fixed,
  one_shot, one_shot_cap256, one_shot_chosen and one_shot_best (ratio = the
  rival's cost / Budget Beam's, paired over the queries): subset "all" (b), and
  "far" (c), without the queries whose nearest training query has cosine >= 0.98;
- runs: how many times the step has run on this holdout file (`again` for more).
"""
from __future__ import annotations

import json

import numpy as np

from .. import records as rec
from ..calibrate import calibrate
from ..data.holdout import NEAR_COS
from ..evaluate import (BRACKET_MAX, Curve, Resamples, at_target, bracket, bracket_ok,
                        in_range, reach_share, speedup_at, summarize, verdict)
from . import holdout_inputs as HI
from .holdout_inputs import STEP, HoldoutRefused
from .ladders import span
from .setup import Workspace
from .tuned_caps import cap_spec, counted_curve

COSTS = ("ndist", "nexp")
N_BOOT = 1000
OURS = "budget_beam"
RIVALS = ("fixed", "one_shot", "one_shot_cap256", "one_shot_chosen", "one_shot_best")
SUBSETS = {"all": "every holdout query",
           "far": f"the holdout queries whose nearest training query has cosine < {NEAR_COS}"}
LABEL = dict(label="holdout", reading="counted, read once", timed=False,
             knobs_from="half_a", recalibrated=False)
# pair rival -> the committed half-B record of the same comparison (copied, information)
COMMITTED = {"fixed": ("pareto/{t}_budget_beam", {"ndist": "dist_speedup_vs_fixed",
                                                  "nexp": "exp_speedup_vs_fixed"}),
             "one_shot_chosen": ("tuned/caps/v1_vs_one_shot_chosen_{t}_{cost}",
                                 {c: "ratio" for c in COSTS}),
             "one_shot_best": ("tuned/best/v1_vs_one_shot_best_{t}_{cost}",
                               {c: "ratio" for c in COSTS})}


def _one_shot_id(cap) -> str:
    return "one_shot" if cap in (None, "none") else f"one_shot_cap{int(cap)}"


def row_table(ws: Workspace, rivals: dict) -> tuple[dict, dict]:
    """{curve id: spec}, and {target: {row: (curve id or None, facts)}}."""
    specs = dict(ws.specs())
    if OURS not in specs:
        raise HoldoutRefused(f"the config's policies have no {OURS}")
    specs.setdefault("one_shot", cap_spec(ws, "one_shot", None))
    specs["one_shot_cap256"] = cap_spec(ws, "one_shot", 256)
    rows = {}
    for t in ws.config.curve_targets:
        rows[t] = {name: (name, {}) for name in ws.config.policies}
        rows[t]["one_shot_cap256"] = ("one_shot_cap256", {"cap": 256})
        choice = rivals["choices"][t]
        cap = choice["chosen_cap"]
        facts = {"cap": cap, "choice_record": choice["record"],
                 "read_status": "no cap reaches the target on half A" if cap is None
                 else "read"}
        if cap is not None:
            specs.setdefault(_one_shot_id(cap), cap_spec(ws, "one_shot", None if cap == "none"
                                                         else int(cap)))
        rows[t]["one_shot_chosen"] = (None if cap is None else _one_shot_id(cap), facts)
        b = rivals["best"][t]
        facts = {"row": b["row"], "cap": b["cap"], "grid": b["grid"], "read_status": b["status"],
                 "choice_record": b["record"], "source_record": b["source_record"]}
        if b["name"]:
            specs[b["name"]] = rivals["best_specs"][b["name"]]
        rows[t]["one_shot_best"] = (b["name"], facts)
    return specs, rows


def _sub(curve: Curve, keep: np.ndarray) -> Curve:
    return Curve(curve.recall[:, keep], {c: v[:, keep] for c, v in curve.counts.items()})


def _num(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def _committed(ws: Workspace, rival: str, t: float, cost: str) -> dict | None:
    if rival not in COMMITTED:
        return None
    stem, key = COMMITTED[rival]
    path = ws.config.results_dir / f"{stem.format(t=t, cost=cost)}.json"
    if not path.exists():
        return {"record": str(path), "found": False}
    r = json.loads(path.read_text())
    return {"record": str(path), "found": True, "ratio": r.get(key[cost]),
            "git_sha": r.get("git_sha"), "reading": "half B, copied (not the holdout)"}


def run_holdout(ws: Workspace, again: bool = False) -> list[dict]:
    cfg, targets = ws.config, tuple(ws.config.curve_targets)
    h, check = HI.load_checked(ws)
    folder = HI.results_folder(cfg)
    runs = HI.previous_runs(folder)
    if runs and not again:
        raise HoldoutRefused(f"it has run {len(runs)} time(s) on {h.name} ({folder / HI.RUNS}"
                             ".json); the holdout is read once, pass --again to read it again")
    path, stamp, cached = HI.traces_path(ws, h)
    traces_a = ws.test.subset(ws.half_a)
    rivals = HI.read_rivals(ws, traces_a)
    specs, rows = row_table(ws, rivals)
    knobs = {(i, t): calibrate(specs[i], traces_a, t)
             for t in targets for i, _ in rows[t].values() if i is not None}
    check["offline_knobs"] = HI.offline_check(
        ws, lambda name, t: specs[name].describe(knobs[name, t].knob))
    check["frozen_files"] = HI.frozen_files(ws)
    state = rec.code_state()  # every refusal is above: from here the holdout is read
    runs = runs + [dict(run=len(runs) + 1, again=bool(again), holdout_digest=h.digest(),
                        git_sha=state["git_sha"], git_dirty=state["git_dirty"],
                        records_written=False)]
    HI.write_runs(ws, folder, runs)

    traces = HI.holdout_traces(ws, h, path, stamp)
    keep = {"all": np.arange(len(traces)),
            "far": np.flatnonzero(h.nearest_train_cos < NEAR_COS)}
    common = dict(experiment=cfg.name, **LABEL, holdout=h.name, holdout_digest=h.digest(),
                  run=len(runs), n_queries=len(traces), n_far=int(len(keep["far"])),
                  near_cos=NEAR_COS, n_queries_a=len(ws.half_a))
    out = [dict(common, kind=f"{STEP}_check", traces=str(path), traces_cached=cached, **check)]
    ws.record(folder, "check", **out[0])
    sets = {s: traces.subset(idx) for s, idx in keep.items() if len(idx)}
    for t in targets:  # (a) at the half-A knob
        for row, (i, facts) in rows[t].items():
            record: dict = dict(common, kind=f"{STEP}_knob", target=t, policy=row, curve=i,
                                **facts)
            if i is not None:
                spec, cal = specs[i], knobs[i, t]
                on = {s: spec.outcome(q, cal.knob) for s, q in sets.items()}
                far = on.get("far")
                own = spec.outcome(traces_a, cal.knob)
                record.update(knob=spec.describe(cal.knob), margin=cal.margin,
                              target_reachable=cal.reachable, **summarize(on["all"], t),
                              recall_gap_vs_target=float(on["all"].recall.mean() - t),
                              model_calls_mean=float(spec.model_calls(traces, cal.knob).mean()),
                              far={"recall_mean": _num(far.recall.mean()) if far else None,
                                   "dist_mean": _num(far.ndist.mean()) if far else None},
                              half_a={"recall_mean": float(own.recall.mean()),
                                      "dist_mean": float(own.ndist.mean())})
            ws.record(folder, f"knob_{t}_{row}", **record)
            out.append(record)

    rs = {s: Resamples(len(idx), 1, N_BOOT) if len(idx) > 1 else None
          for s, idx in keep.items()}
    order = [OURS] + sorted({i for t in targets for i, _ in rows[t].values()
                             if i is not None} - {OURS})
    ours = None
    for i in order:  # (b) and (c), one curve in memory beside Budget Beam's
        full = counted_curve(specs[i], traces)
        curve = {s: full if s == "all" else _sub(full, idx) for s, idx in keep.items()}
        if i == OURS:
            ours = curve
        for t in targets:
            for row in [r for r, (j, _) in rows[t].items() if j == i]:
                out.append(_target_record(ws, folder, common, curve, rs, row, rows[t][row], t))
            for rival in [r for r in RIVALS if rows[t][r][0] == i]:
                out += _pairs(ws, folder, common, ours, curve, rs, rival, rows[t][rival], t)
    for t in targets:  # rows and pairs with nothing to read at this target
        for row, (i, facts) in rows[t].items():
            if i is None:
                out.append(_target_record(ws, folder, common, None, rs, row, (i, facts), t))
                if row in RIVALS:
                    out += _pairs(ws, folder, common, ours, None, rs, row, (i, facts), t)
    runs[-1]["records_written"] = True
    HI.write_runs(ws, folder, runs)
    return out + [dict(kind=f"{STEP}_runs", experiment=cfg.name, holdout=h.name,
                       n_runs=len(runs))]


def _target_record(ws, folder, common, curve, rs, row, entry, t) -> dict:
    i, facts = entry
    record: dict = dict(common, kind=STEP, target=t, policy=row, curve=i, **facts)
    if curve is not None:
        recall = curve["all"].recall.mean(1).astype(np.float64)
        b = bracket(recall, t)
        reach = in_range(span(recall), t)
        record.update(
            dist_at_target=_num(at_target(curve["all"], t, "ndist")),
            exp_at_target=_num(at_target(curve["all"], t, "nexp")),
            target_in_range=reach, recall_range=list(span(recall)), bracket=b,
            bracket_ok=bracket_ok(b, BRACKET_MAX), knob_limit=reach and not bracket_ok(b),
            n_ladder_points=int(len(recall)),
            draws_reaching_target=reach_share(curve["all"], t, rs["all"]),
            dist_at_target_far=_num(at_target(curve["far"], t, "ndist"))
            if rs["far"] else None,
            target_in_range_far=in_range(span(curve["far"].recall.mean(1)), t)
            if rs["far"] else False)
    ws.record(folder, f"{t}_{row}", **record)
    return record


def _reaches(curve, subset, rs, t) -> bool:
    return curve is not None and rs[subset] is not None and \
        in_range(span(curve[subset].recall.mean(1)), t)


def _pairs(ws, folder, common, ours, curve, rs, rival, entry, t) -> list[dict]:
    i, facts = entry
    out = []
    for subset, about in SUBSETS.items():
        for cost in COSTS:
            ratio = speedup_at(curve[subset], ours[subset], t, cost, rs[subset]) \
                if curve is not None and rs[subset] is not None else None
            record = dict(common, kind=f"{STEP}_vs", target=t, pair=f"{OURS}_vs_{rival}",
                          policy=OURS, rival=rival, rival_curve=i, cost=cost, subset=subset,
                          subset_rule=about, ratio=ratio, verdict=verdict(ratio),
                          target_in_range=_reaches(ours, subset, rs, t),
                          against=rival, against_in_range=_reaches(curve, subset, rs, t),
                          rival_status=facts.get("read_status", "read"),
                          half_b_committed=_committed(ws, rival, t, cost)
                          if subset == "all" else None, **{f"rival_{k}": v for k, v in
                                                           facts.items() if k != "read_status"})
            ws.record(folder, f"{OURS}_vs_{rival}_{t}_{cost}_{subset}", **record)
            out.append(record)
    return out
