"""Task IMP-A: the `depth` family of the `ablate` step (records, not policy rows).

Half-A queries are grouped by the oracle's stop at a target (the oracle at the
highest price whose mean recall reaches it, as `diagnose`'s by_oracle_stop):
checkpoints 0, 1-3, 4-8, 9 to the last. Each rule (fixed ef, the oracle, v1,
one_shot, one_shot_cap256) is read at exactly the target over all of half A, as
every record reads it: between the two ladder points that bracket the target on
the cost frontier. Its value in a group mixes those two points' group means,
distances with the weight that makes the all-queries mean the log-linear cost at
the target (`dist_at_target`) and recall with the weight that makes it the
target. The groups' weighted means must give back each rule's whole.
"""
from __future__ import annotations

import numpy as np

from .. import diagnosis as dg
from ..evaluate import Curve, at_target

TARGETS = (0.95, 0.97)
RECALL_TOL = 1e-7  # float32 resolution of a mean recall; distances are checked to 1e-9
EDGES = (0, 1, 4, 9)        # group starts; the last group runs to the last checkpoint
RULES = ("fixed", "oracle", "v1", "one_shot", "one_shot_cap256")
CAPTURING = ("v1", "one_shot", "one_shot_cap256")


def knob_mix(curve: Curve, target: float) -> dict | None:
    """The two ladder points `cost_at` reads the target between, and the mixing
    weights of distances (mean = the cost at the target) and recall (mean = the
    target). None when the curve does not span the target."""
    r = curve.recall.mean(1).astype(np.float64)
    c = np.asarray(curve.point("ndist"), np.float64)
    order = np.argsort(r, kind="stable")
    rs, cs = r[order], c[order]
    best, b = np.empty(len(rs), np.int64), len(rs) - 1
    for p in range(len(rs) - 1, -1, -1):  # the cheapest point at or above each recall
        if cs[p] <= cs[b]:
            b = p
        best[p] = b
    kept = np.flatnonzero(np.r_[True, np.diff(rs) > 0])
    fr, fc = rs[kept], cs[best[kept]]
    if len(fr) < 2 or not fr[0] <= target <= fr[-1]:
        return None
    p = min(int(np.searchsorted(fr, target, side="right")) - 1, len(fr) - 2)
    lo, hi = int(order[best[kept[p]]]), int(order[best[kept[p + 1]]])
    cost = float(np.exp(np.interp(target, fr, np.log(fc))))
    # The weights use float64 means of the two knobs, so the mixes give back the cost
    # and the target to float64 precision (the frontier above is cost_at's own).
    c64 = [curve.counts["ndist"][k].astype(np.float64).mean() for k in (lo, hi)]
    r64 = [curve.recall[k].astype(np.float64).mean() for k in (lo, hi)]
    w_dist = (cost - c64[0]) / (c64[1] - c64[0]) if c64[1] != c64[0] else 0.0
    # A dominated lower point is priced by a cheaper knob above the target; then no
    # mix of the two knobs has exactly the target's mean recall (recall_exact False).
    # Judged on the recalls cost_at reads (float32 means): in float64 a point can sit
    # a few 1e-9 below a target its float32 mean reaches, and the clipped weight then
    # misses the target by that much (RECALL_TOL).
    exact = bool(r[lo] <= target <= r[hi])
    w_recall = (target - r64[0]) / (r64[1] - r64[0]) if r64[1] != r64[0] else 0.0
    return dict(knobs=[lo, hi], weight_dist=float(w_dist),
                weight_recall=float(min(max(w_recall, 0.0), 1.0)), recall_exact=bool(exact),
                dist_at_target=cost)


def _mixed(values: np.ndarray, mix: dict, pick: np.ndarray, weight: str) -> float:
    lo, hi = mix["knobs"]
    w = mix[weight]
    return float((1 - w) * values[lo, pick].astype(np.float64).mean() +
                 w * values[hi, pick].astype(np.float64).mean())


def _share(fixed: float, rule: float, oracle: float) -> float | None:
    gap = fixed - oracle
    return float((fixed - rule) / gap) if abs(gap) > 1e-9 * max(abs(fixed), 1.0) else None


def groups_of(n_stages: int) -> list[tuple[int, int]]:
    starts = [e for e in EDGES if e < n_stages]
    return list(zip(starts, [*starts[1:], n_stages]))


def depth_record(curves: dict, oracle: dg.Sweep, target: float, n_stages: int) -> dict:
    """The record of one target; `curves` holds every rule's half-A curve."""
    i = oracle.first_reaching(target)
    if i is None:
        return dict(target=target, reachable=False, groups=[])
    o_stop = oracle.stop[i]
    n = o_stop.shape[0]
    mixes = {name: knob_mix(curves[name], target) for name in RULES}
    rules = {}
    for name, mix in mixes.items():
        w = at_target(curves[name], target, "ndist")  # as every record reads it
        rules[name] = dict({k: v for k, v in (mix or {}).items() if k != "dist_at_target"},
                           dist_at_target=float(w) if np.isfinite(w) else None,
                           in_range=mix is not None)
        if mix is not None and not np.isclose(mix["dist_at_target"], w, rtol=1e-12):
            raise ValueError(f"depth at {target}: {name}'s knobs do not give its cost")
    every = np.ones(n, bool)
    groups = []
    for lo, hi in groups_of(n_stages):
        pick = (o_stop >= lo) & (o_stop < hi)
        groups.append(_group(curves, mixes, pick, [lo, hi - 1]))
    whole = _group(curves, mixes, every, [0, n_stages - 1])
    worst = 0.0
    for name, mix in mixes.items():
        if mix is None or rules[name]["dist_at_target"] is None:
            continue
        for field, total in (("dist_mean", rules[name]["dist_at_target"]),
                             ("recall_mean", target if mix["recall_exact"] else None)):
            if total is None:
                continue
            summed = sum(g["share_of_queries"] * g["rules"][name][field] for g in groups
                         if g["n_queries"])
            err = abs(summed - total) / max(abs(total), 1e-12)
            if err > (1e-9 if field == "dist_mean" else RECALL_TOL):
                raise ValueError(f"depth at {target}: the groups' {field} of {name} give "
                                 f"{summed}, not {total}")
            worst = max(worst, err)
    return dict(target=target, reachable=True, oracle_price=float(oracle.prices[i]),
                oracle_recall=float(oracle.recall[i]), stage_edges=list(EDGES),
                rules=rules, groups=groups, whole=whole,
                weighted_means_reproduce=True, weighted_means_max_rel_error=worst)


def _group(curves: dict, mixes: dict, pick: np.ndarray, stages: list) -> dict:
    rules: dict[str, dict] = {}
    out = dict(oracle_stages=stages, n_queries=int(pick.sum()),
               share_of_queries=float(pick.mean()), rules=rules)
    for name, mix in mixes.items():
        if mix is None or not pick.any():
            rules[name] = dict(dist_mean=None, recall_mean=None)
            continue
        curve = curves[name]
        rules[name] = dict(dist_mean=_mixed(curve.counts["ndist"], mix, pick, "weight_dist"),
                           recall_mean=_mixed(curve.recall, mix, pick, "weight_recall"))
    fixed, oracle = rules["fixed"]["dist_mean"], rules["oracle"]["dist_mean"]
    for name in CAPTURING:
        rule = rules[name]["dist_mean"]
        ok = None not in (fixed, oracle, rule)
        rules[name]["captured_share"] = _share(fixed, rule, oracle) if ok else None
        rules[name]["saving_per_query"] = (float(pick.mean() * (fixed - rule)) if ok
                                           else None)
    if None not in (fixed, oracle):
        rules["oracle"]["saving_per_query"] = float(pick.mean() * (fixed - oracle))
    # Where the oracle spends more than fixed ef (deep queries), captured_share is a
    # ratio of two costs, not a share of a saving.
    out["oracle_saves"] = None if None in (fixed, oracle) else bool(fixed > oracle)
    return out


def table_rows(record: dict) -> list[dict]:
    """One printable row per (target, group, rule) of a depth record."""
    out = []
    for g in [*record.get("groups", []), *([record["whole"]] if "whole" in record else [])]:
        stages = g["oracle_stages"]
        label = "all" if g is record.get("whole") else f"{stages[0]}-{stages[1]}"
        for name in RULES:
            r = g["rules"].get(name, {})
            out.append(dict(kind="ablation_depth_group", target=record["target"],
                            oracle_stages=label, share_of_queries=g["share_of_queries"],
                            oracle_saves=g.get("oracle_saves"), rule=name, dist_mean=r.get("dist_mean"),
                            recall_mean=r.get("recall_mean"),
                            captured_share=r.get("captured_share"),
                            saving_per_query=r.get("saving_per_query")))
    return out
