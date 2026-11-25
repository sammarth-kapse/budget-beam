"""Task E8: ablations of Budget Beam v1, offline, on half A only (DECISIONS row 53).

The `variants` step's rules (row 47): nothing is timed, costs are counted
distances, half B is never read or traced, and no default cache or record is
written. Every row (`ablate_rows.py`) is read at exactly each of the six curve
targets on half A, against fixed ef (every integer list size), the oracle (on
the row's own grid for the grid rows) and v1, with paired bootstrap intervals
over half-A queries. v1 and one_shot must reproduce the variants step's
records where those exist. Records: `results/<exp>/ablate/<row>/<target>.json`,
`seed_spread/<target>.json`, `depth/<target>.json`, `rival/` (task R1,
`ablate_choice.py`) and `checks/`; traces of the grid rows:
`$BUDGET_BEAM_DATA/<exp>/ablate/`. With a row filter (`only`) the
other records stay as they are and v1 must equal its committed records
(`ablate_filter.py`).
"""
from __future__ import annotations

import json

import numpy as np

from ..evaluate import Curve, Resamples, at_target, bracket, interval, reach_share, value_at
from . import ablate_choice as C
from . import ablate_depth as D
from . import ablate_filter as AF
from . import ablate_rival as RV
from . import ablate_rows as R
from . import ablate_signal as SG
from . import ablate_zero as Z
from .pareto import BELOW
from .setup import Workspace
from . import variants as V
from .variants import _calls_at, _num

# Fields of a variants record that the same row here must reproduce.
SHARED = ("reachable", "dist_at_target", "dist_speedup_vs_fixed", "oracle_share_dist", "vs_v1",
          "model_calls_mean_at_target", "bracket", "draws_reaching_target", "recall_range",
          "fixed_dist_at_target", "oracle_dist_at_target", "oracle_speedup_vs_fixed")
# Committed pareto policy of the rows whose half-B number the table prints beside.
PARETO_POLICY = {"v1": "budget_beam", "one_shot": "one_shot"}
DEPTH = "depth"  # the depth records (not a policy row); a name the filter accepts


def summarize_row(row, target: float, rs: Resamples) -> dict:
    """What a record needs from a row's curve at one target (the curve can then go)."""
    curve: Curve = row.curve
    means = curve.recall.mean(1)
    w, w_d = at_target(curve, target, "ndist"), at_target(curve, target, "ndist", rs)
    reachable = bool(np.isfinite(w))
    return dict(w=w, w_d=w_d, reachable=reachable,
                calls=_calls_at(row, target) if reachable else None,
                bracket=bracket(means, target), draws=reach_share(curve, target, rs),
                recall_range=[float(means.min()), float(means.max())],
                below_80=value_at(means, (curve.recall < BELOW).mean(1), target),
                recall_p5=value_at(means, np.percentile(curve.recall, 5, axis=1), target))


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and \
            not isinstance(a, bool) and not isinstance(b, bool):
        return bool(np.isclose(a, b, rtol=1e-9, atol=1e-12))
    return a == b


def variants_check(ws: Workspace, records: dict) -> dict:
    """v1 and one_shot against the variants step's records on disk, at the targets
    both steps read. A difference stops the step."""
    folder = ws.config.results_dir / "variants"
    compared, missing = [], []
    for (name, target), rec in records.items():
        path = folder / name / f"{target}.json"
        if not path.exists():
            missing.append(f"{name}/{target}")
            continue
        theirs = json.loads(path.read_text())
        diff = [f for f in SHARED if f in theirs and not _same(rec.get(f), theirs[f])]
        if diff:
            raise ValueError(f"ablate {name} at {target} differs from {path} in {diff}")
        compared.append({"row": name, "target": target, "variants_commit": theirs.get("git_sha"),
                         "fields": [f for f in SHARED if f in theirs]})
    return {"compared": compared, "missing": missing, "equal": True,
            "n_compared": len(compared), "missing_rows": ", ".join(missing) or "none"}


def pareto_half_b(ws: Workspace, name: str, target: float) -> dict:
    """The committed pareto record's half-B distance speedup, read, never recomputed."""
    path = ws.config.results_dir / "pareto" / f"{target}_{PARETO_POLICY[name]}.json"
    if not path.exists():
        return {"pareto_half_b_dist_speedup": None, "pareto_half_b_record": None}
    rec = json.loads(path.read_text())
    return {"pareto_half_b_dist_speedup": rec.get("dist_speedup_vs_fixed"),
            "pareto_half_b_record": str(path), "pareto_half_b_commit": rec.get("git_sha")}


def _paired(num_w, num_d, s: dict):
    return interval(num_w / s["w"], num_d / s["w_d"])


def _record(ws, a, s, target, fixed, oracle, v1, facts) -> dict:
    (wf, wf_d), (wo, wo_d) = fixed, oracle
    share = interval((wf - s["w"]) / (wf - wo), (wf_d - s["w_d"]) / (wf_d - wo_d))
    return dict(
        experiment=ws.config.name, kind="ablation", query_set="half_a",
        n_queries=len(ws.half_a), target=target, row=a.name, family=a.family,
        changed=a.changed, reachable=s["reachable"], target_in_range=s["reachable"],
        dist_at_target=_num(s["w"]), dist_speedup_vs_fixed=interval(wf / s["w"], wf_d / s["w_d"]),
        oracle_share_dist=share, oracle_grid=a.grid, vs_v1=_paired(v1["w"], v1["w_d"], s),
        model_calls_mean_at_target=s["calls"], below_80_at_target=s["below_80"],
        recall_p5_at_target=s["recall_p5"], bracket=s["bracket"],
        draws_reaching_target=s["draws"], recall_range=s["recall_range"],
        fixed_dist_at_target=_num(wf), oracle_dist_at_target=_num(wo),
        oracle_speedup_vs_fixed=_num(wf / wo), **facts)


def seed_spread(ws, sums: dict, target: float) -> dict:
    """Over the five seeds (seed 0 = v1, one_shot, one_shot_cap256), one-shot's
    distances over v1's at the target, the same seed on both sides."""
    out = dict(experiment=ws.config.name, kind="ablation_seed_spread", query_set="half_a",
               n_queries=len(ws.half_a), target=target, seeds=[0, *R.SEEDS])
    for rival in ("one_shot", "one_shot_cap256"):
        ratios = []
        for seed in out["seeds"]:
            v1 = "v1" if seed == 0 else f"seed{seed}"
            other = rival if seed == 0 else f"{rival}_seed{seed}"
            ratios.append(float(sums[other][target]["w"] / sums[v1][target]["w"]))
        finite = np.isfinite(ratios)
        ok = bool(finite.all())
        out[f"{rival}_over_v1_per_seed"] = [r if np.isfinite(r) else None for r in ratios]
        out[f"{rival}_in_range"] = ok
        for stat, fn in (("min", np.min), ("max", np.max), ("mean", np.mean)):
            out[f"{rival}_over_v1_{stat}"] = float(fn(ratios)) if ok else None
    return out


def filter_names() -> list[str]:
    """What `--ablate-rows` accepts: every row (v1, which is always read, only alone and
    where it has no records: DECISIONS 73), depth, and R1's rival_choice and boot_spread
    records."""
    return [a.name for a in R.ablations()] + [DEPTH, C.CHOICE, C.SPREAD]


def run_ablate(ws: Workspace, names=None, only=None) -> list[dict]:
    """The whole step, or (`names`, for tests) a subset of it that holds v1 and
    one_shot. `only` (the CLI's --ablate-rows) writes just those rows and depth;
    v1 is read as their baseline and must equal its committed records."""
    cfg = ws.config
    first_v1 = False
    if only is not None:
        unknown = sorted(set(only) - set(filter_names()))
        if unknown:
            raise ValueError(f"ablate: no such rows {unknown}")
        first_v1 = AF.v1_first(ws, only)  # refuses before anything is built
        names = ["v1", *[n for n in only if n != AF.V1]]
    want_depth = names is None or DEPTH in names
    want_rival = {n for n in (C.CHOICE, C.SPREAD) if names is None or n in names}
    rows = [a for a in R.ablations() if names is None or a.name in names]
    R.feature_groups()  # fails at once if bb/features.h has a feature in no group
    ctx = R.Context(ws, ws.test.subset(ws.half_a))
    rs = Resamples(len(ws.half_a), 1, V.N_BOOT)  # the variants step's draws
    targets = tuple(cfg.curve_targets)
    fixed_curve = V.build_rows(ws, ())[2]
    fixed = {t: (at_target(fixed_curve, t, "ndist"), at_target(fixed_curve, t, "ndist", rs))
             for t in targets}
    oracles, sums, facts, kept, one_shots = {}, {}, {}, {}, {}

    def records_of(a) -> list[dict]:
        out = []
        for t in targets:
            s = sums[a.name][t]
            rec = _record(ws, a, s, t, fixed[t], oracles[a.grid][t], sums["v1"][t],
                          facts[a.name])
            if a.grid != "default":
                (wf, wf_d), (wo, wo_d) = fixed[t], oracles["default"][t]
                rec["oracle_share_default_grid"] = interval(
                    (wf - s["w"]) / (wf - wo), (wf_d - s["w_d"]) / (wf_d - wo_d))
            if a.family == "training_size" and a.kind == "budget_beam":
                rival = sums[f"one_shot_n{a.train_n}"][t]
                rec["vs_one_shot_same_n"] = _paired(rival["w"], rival["w_d"], s)
            if a.name in PARETO_POLICY:
                rec.update(pareto_half_b(ws, a.name, t))
            if a.family == SG.FAMILY:  # IMP-B: against the zero-column row (= no_change)
                base = sums[SG.ZERO][t]
                rec["vs_no_change"] = _paired(base["w"], base["w_d"], s)
            out.append(rec)
        return out

    check, zero = None, None
    for a in rows:
        if a.family == SG.FAMILY and zero is None:
            zero = zero_row(ws, ctx, rs, targets, sums, facts, records_of, rows)
        print(f"ablate: {a.name}: {a.changed}")
        row = R.build_row(ctx, a)
        for grid in {"default", a.grid} - oracles.keys():
            oc = ctx.oracle(grid)
            oracles[grid] = {t: (at_target(oc, t, "ndist"), at_target(oc, t, "ndist", rs))
                             for t in targets}
        sums[a.name] = {t: summarize_row(row, t, rs) for t in targets}
        facts[a.name] = row.facts
        if (want_depth and a.name in D.CAPTURING) or (want_rival and a.name == "v1"):
            kept[a.name] = row.curve
        if want_rival and a.kind == "one_shot":
            one_shots[a.name] = (row.spec, ctx.on_grid(a.grid)[1])
        if a.name == "v1" and first_v1:
            # v1's own records: checked against the variants records, as the whole step does
            check = dict(check=AF.V1_FIRST, rows_run=list(only), **variants_check(
                ws, {(a.name, r["target"]): r for r in records_of(a)}))
        elif a.name == "v1" and only is not None:
            # every row is paired with v1: it must be the committed v1, or nothing is written
            check = dict(check="filter_v1_match", rows_run=list(only),
                         **AF.v1_matches_committed(ws, records_of(a), _same))
        elif check is None and only is None and PARETO_POLICY.keys() <= sums.keys():
            # v1 and one_shot come first: a difference stops the step before the long fits
            check = dict(check="variants_match", **variants_check(
                ws, {(r["row"], r["target"]): r for a0 in rows
                     if a0.name in PARETO_POLICY for r in records_of(a0)}))
    if check is None:
        raise ValueError("the ablate step needs its v1 and one_shot rows")
    folder = cfg.results_dir / "ablate"
    # before anything is written: a committed tuned_caps record they cannot use stops the step
    rival = rival_records(ws, ctx, rs, sums, one_shots, kept["v1"], want_rival) \
        if want_rival else []
    records = [rec for a in rows if not (only is not None and a.name == "v1" and not first_v1)
               for rec in records_of(a)]
    for rec in records:
        ws.record(folder / rec["row"], f"{rec['target']}", **rec)
    if want_depth:
        records += depth_records(ws, ctx, kept, fixed_curve, folder)
    for name, rec in rival:
        ws.record(folder / C.FOLDER, f"{name}_{rec['target']}", **rec)
        records.append(rec)
    seed_rows = {f"{p}{s}" for s in R.SEEDS for p in ("seed", "one_shot_seed",
                                                      "one_shot_cap256_seed")}
    if seed_rows | {"one_shot_cap256"} <= sums.keys():
        for t in targets:
            spread = seed_spread(ws, sums, t)
            ws.record(folder / "seed_spread", f"{t}", **spread)
            records.append(spread)
    common = dict(experiment=cfg.name, kind="ablation_check")
    for c in (check, zero):
        if c is not None:
            ws.record(folder / "checks", c["check"], **common, **c)
            records.append(dict(common, **c))
    return AF.records_on_disk(folder) if only is not None else AF.printable(records)


def zero_row(ws, ctx, rs, targets, sums, facts, records_of, rows) -> dict:
    """Builds the zero-column signal row (every signal row's pair) and checks it
    equals no_change: this run's records if it has the row, else the committed ones."""
    a = R.signal_zero()
    print(f"ablate: {a.name} (checked against no_change, not written): {a.changed}")
    row = R.build_row(ctx, a)
    sums[a.name] = {t: summarize_row(row, t, rs) for t in targets}
    facts[a.name] = row.facts
    theirs = None
    if Z.BASE in sums:  # the run has no_change: compare with it, before anything is written
        base = next(b for b in rows if b.name == Z.BASE)
        theirs = {r["target"]: r for r in records_of(base)}
    return Z.zero_check(ws, records_of(a), theirs, _same)


def rival_records(ws: Workspace, ctx, rs, sums: dict, one_shots: dict, v1_curve,
                  want: set) -> list[tuple[str, dict]]:
    """R1's rival_choice and boot_spread records, (name, record), unwritten. A row they
    read that this run did not include is built for them only and not written."""
    targets = tuple(ws.config.curve_targets)
    needed = set(C.candidates_of()) if C.CHOICE in want else set()
    if C.SPREAD in want:
        needed |= {f(i) for i in RV.BOOTS for f in (RV.boot_name, RV.one_shot_boot_name)}
    for a in R.ablations():
        if a.name in needed and a.name not in sums and a.name not in one_shots:
            print(f"ablate: {a.name} (for {sorted(want)}, not written): {a.changed}")
            row = R.build_row(ctx, a)
            if a.kind == "one_shot":
                one_shots[a.name] = (row.spec, ctx.on_grid(a.grid)[1])
            else:
                sums[a.name] = {t: {"w": at_target(row.curve, t, "ndist")} for t in targets}
    return C.rival_records(ws, one_shots, sums, v1_curve, rs, want)


def depth_records(ws: Workspace, ctx, kept: dict, fixed_curve: Curve, folder) -> list[dict]:
    """The depth family: half A grouped by the oracle's stop at 0.95 and 0.97."""
    curves = {"fixed": fixed_curve, "oracle": ctx.oracle("default")}
    for name in D.CAPTURING:
        if name not in kept:  # v1 is always built; the one-shots only when not run
            a = next(a for a in R.ablations() if a.name == name)
            kept[name] = R.build_row(ctx, a).curve
        curves[name] = kept[name]
    n_stages = ctx.traces_a.recall.shape[1]
    out = []
    for t in D.TARGETS:
        rec = dict(experiment=ws.config.name, kind="ablation_depth", query_set="half_a",
                   n_queries=len(ws.half_a), family=DEPTH,
                   **D.depth_record(curves, ctx.oracle_sweep("default"), t, n_stages))
        ws.record(folder / DEPTH, f"{t}", **rec)
        out.append(rec)
    return out
