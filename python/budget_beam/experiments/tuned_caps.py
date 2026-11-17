"""Task T1 part B: one-shot (and Budget Beam) with the cap chosen per target on half A.

cap256 caps every search at one list size picked by eye (DECISIONS 14). Here the
cap is a knob of its own, picked per rule and per curve target on half A only:
among the list sizes CAPS (and no cap), the one with the fewest distances at
exactly the target on half A, among the caps that reach it. Half B then reads
the rule at that cap at exactly the target, in distances and expansions.
Counted work only, nothing timed, no new search: one_shot is scored from the
list curves (DECISIONS 32), Budget Beam from the default traces with its stop
moved to the cap at the latest (as cap256).

Records, under results/<experiment>/tuned/caps/ (all labelled tuned):
- choice_<target>_<rule>: the chosen cap, its distances on both halves and
  expansions on B, every candidate cap's half-A and half-B costs, and
  `no_smaller_cap_reaches` (no smaller candidate reaches the target on half A, so
  the choice sits at the floor of the reachable caps; None when no cap reaches);
- <pair>_<target>_<cost>: paired intervals over half-B queries (ratio = the
  rival's cost / ours, above 1: ours is cheaper):
    one_shot_chosen_vs_one_shot_cap256, one_shot_chosen_vs_one_shot (uncapped),
    v1_vs_one_shot_chosen (v1 has no cap), budget_beam_chosen_vs_one_shot_chosen.
A chosen cap that does not reach the target on half B is "out of range" there.
"""
from __future__ import annotations

import numpy as np

from ..evaluate import Curve, Resamples, bracket, cost_at, in_range, speedup_at, verdict
from ..policies import BudgetBeam, OneShot
from ..traces import Traces
from .ladders import span
from .setup import Workspace

# None: no cap. Every cap is a checkpoint of the default grid (Budget Beam stops
# there); 24 to 48 were added in T1c (DECISIONS 56), where 64 was chosen.
CAPS = (24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512, 768, None)
RULES = ("one_shot", "budget_beam")
COSTS = ("ndist", "nexp")
N_BOOT = 1000
STEP = "tuned/caps"
# pair -> ((our rule, our cap), (rival rule, rival cap)); "chosen": the rule's cap on A
PAIRS = {"one_shot_chosen_vs_one_shot_cap256": (("one_shot", "chosen"), ("one_shot", 256)),
         "one_shot_chosen_vs_one_shot": (("one_shot", "chosen"), ("one_shot", None)),
         "v1_vs_one_shot_chosen": (("budget_beam", None), ("one_shot", "chosen")),
         "budget_beam_chosen_vs_one_shot_chosen": (("budget_beam", "chosen"),
                                                   ("one_shot", "chosen"))}


def cap_name(cap) -> int | str:
    return "none" if cap is None else int(cap)


def cap_spec(ws: Workspace, rule: str, cap):
    s = ws.config.search
    if rule == "one_shot":
        return OneShot(s, ws.models, max_list=cap)
    return BudgetBeam(s, ws.models, **{**ws.config.budget_beam, "max_list": cap})


def counted_curve(spec, traces: Traces) -> Curve:
    """Recall, distances and expansions of every ladder knob (offline replay)."""
    outs = [spec.outcome(traces, knob) for knob in spec.ladder_knobs()]
    return Curve(np.stack([o.recall for o in outs]),
                 {"ndist": np.stack([o.ndist for o in outs]),
                  "nexp": np.stack([o.nexp for o in outs])})


def _summary(curve: Curve, targets) -> dict:
    """{target: {cost: value at exactly the target (NaN off the curve)}} and the span."""
    recall = curve.recall.mean(1).astype(np.float64)
    at = {t: {c: cost_at(recall, curve.point(c), t) for c in COSTS} for t in targets}
    return {"at": at, "span": span(recall), "recall": recall}


def choose(summaries_a: dict, target: float):
    """The cap with the fewest distances at exactly `target` on half A among the
    caps that reach it (the first in CAPS on a tie), or "unreached"."""
    reached = {cap: s["at"][target]["ndist"] for cap, s in summaries_a.items()
               if np.isfinite(s["at"][target]["ndist"])}
    return min(reached, key=lambda cap: (reached[cap], CAPS.index(cap))) if reached else \
        "unreached"


def no_smaller_reaches(summaries_a: dict, target: float, cap) -> bool | None:
    """True when no candidate below `cap` reaches `target` on half A: the choice is
    then bounded by reach, not by an interior minimum of the distances."""
    if cap == "unreached":
        return None
    smaller = CAPS[:CAPS.index(cap)]
    return not any(np.isfinite(summaries_a[c]["at"][target]["ndist"]) for c in smaller)


def cap_choices(ws: Workspace, traces_a: Traces, targets) -> tuple[dict, dict]:
    """{rule: {target: chosen cap}} from half A alone, and every cap's half-A summary."""
    summaries = {rule: {cap: _summary(counted_curve(cap_spec(ws, rule, cap), traces_a), targets)
                        for cap in CAPS} for rule in RULES}
    return {rule: {t: choose(summaries[rule], t) for t in targets} for rule in RULES}, summaries


def _num(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def run_tuned_caps(ws: Workspace) -> list[dict]:
    cfg, targets = ws.config, ws.config.curve_targets
    folder = cfg.results_dir / STEP
    chosen, summary_a = cap_choices(ws, ws.test.subset(ws.half_a), targets)
    picked = ws.half_b[: cfg.timing["max_queries"]]
    traces_b = ws.test.subset(picked)
    # Per-query curves on B are kept only where a pair reads them (memory).
    needed = {(rule, chosen[rule][t] if cap == "chosen" else cap)
              for t in targets for sides in PAIRS.values() for rule, cap in sides}
    curves_b, summary_b = {}, {}
    for rule in RULES:
        for cap in CAPS:
            curve = counted_curve(cap_spec(ws, rule, cap), traces_b)
            summary_b[rule, cap] = _summary(curve, targets)
            if (rule, cap) in needed:
                curves_b[rule, cap] = curve
    rs = Resamples(len(picked), 1, N_BOOT)
    common = dict(experiment=cfg.name, label="tuned", tuned=True, change="cap_per_target",
                  caps=[cap_name(c) for c in CAPS], n_queries_a=len(ws.half_a),
                  n_queries=len(picked), chosen_on="half_a", reported_on="half_b")
    records = []

    def reaches_b(rule, cap, t):
        return cap != "unreached" and in_range(summary_b[rule, cap]["span"], t)

    for t in targets:
        for rule in RULES:
            cap = chosen[rule][t]
            candidates = [dict(cap=cap_name(c),
                               dist_a=_num(summary_a[rule][c]["at"][t]["ndist"]),
                               exp_a=_num(summary_a[rule][c]["at"][t]["nexp"]),
                               reaches_a=bool(np.isfinite(summary_a[rule][c]["at"][t]["ndist"])),
                               recall_range_a=list(summary_a[rule][c]["span"]),
                               dist_b=_num(summary_b[rule, c]["at"][t]["ndist"]),
                               exp_b=_num(summary_b[rule, c]["at"][t]["nexp"]),
                               reaches_b=reaches_b(rule, c, t),
                               recall_range_b=list(summary_b[rule, c]["span"]))
                          for c in CAPS]
            found = cap != "unreached"
            at_b = summary_b[rule, cap]["at"][t] if found else {}
            record = dict(common, kind="tuned_caps", target=t, policy=rule,
                          rule=rule, chosen_cap=cap_name(cap) if found else None,
                          reached_on_a=found, target_in_range=reaches_b(rule, cap, t),
                          no_smaller_cap_reaches=no_smaller_reaches(summary_a[rule], t, cap),
                          dist_a_at_target=_num(summary_a[rule][cap]["at"][t]["ndist"])
                          if found else None,
                          dist_b_at_target=_num(at_b.get("ndist")),
                          exp_b_at_target=_num(at_b.get("nexp")),
                          bracket=bracket(summary_b[rule, cap]["recall"], t) if found else None,
                          candidates=candidates)
            ws.record(folder, f"choice_{t}_{rule}", **record)
            records.append(record)
            # table rows only: these values are the choice record's `candidates`
            records += [dict(kind="tuned_caps_candidate", target=t, rule=rule, **c)
                        for c in candidates]
        for pair, sides in PAIRS.items():
            (ours, our_cap), (rival, rival_cap) = [
                (rule, chosen[rule][t] if cap == "chosen" else cap) for rule, cap in sides]
            for cost in COSTS:
                ok = our_cap != "unreached" and rival_cap != "unreached"
                ratio = speedup_at(curves_b[rival, rival_cap], curves_b[ours, our_cap], t,
                                   cost, rs) if ok else None
                record = dict(common, kind="tuned_caps_vs", target=t, pair=pair, cost=cost,
                              policy=ours, cap=None if our_cap == "unreached" else
                              cap_name(our_cap), rival=rival,
                              rival_cap=None if rival_cap == "unreached" else
                              cap_name(rival_cap), ratio=ratio, verdict=verdict(ratio),
                              target_in_range=reaches_b(ours, our_cap, t),
                              against_in_range=reaches_b(rival, rival_cap, t))
                ws.record(folder, f"{pair}_{t}_{cost}", **record)
                records.append(record)
    return records
