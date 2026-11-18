"""Task R1: the records built from the rival rows of the `ablate` step (half A only).

rival_choice_<target>: every one-shot rival row and the default one_shot, each at
every cap of tuned_caps.CAPS, read at exactly the target on half A by
tuned_caps' own rule (`tuned_caps.choose`'s reading: fewest distances among the
candidates that reach it, the earlier candidate on a tie); the chosen (row, cap),
every candidate's distances, and the default one_shot at the cap the committed
tuned_caps choice record names over the chosen candidate, paired over half-A
queries. The default one_shot's half-A distances at that cap must equal the
committed record's, or the step stops.

boot_spread_<target>: for each bootstrap resample i, one_shot_boot<i> at cap 256
and at the committed tuned_caps cap over boot<i> (v1 refitted on the same
resample), point estimates, as the seed spread reads them.

Records: results/<exp>/ablate/rival/. Half B is never read.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..evaluate import Resamples, at_target, speedup_at, verdict
from ..policies import OneShot
from . import ablate_rival as RV
from .tuned_caps import CAPS, _summary, cap_name, counted_curve
from .tuned_caps_timed import read_choices

CHOICE, SPREAD = "rival_choice", "boot_spread"   # names the row filter accepts
FOLDER = "rival"
BASE = "one_shot"
SPREAD_CAP = 256
MATCH_RTOL = 1e-9


def candidates_of() -> list[str]:
    return [BASE, *RV.one_shot_rows()]


def _refused(detail: str) -> ValueError:
    return ValueError(f"ablate {CHOICE} / {SPREAD}: {detail}. Nothing written")


def tuned_caps(ws) -> dict:
    """{target: (cap, choice)} from the committed tuned_caps choice records (clean,
    committed, the config being run: T2's reader): cap an int, None (no cap) or
    "unreached"."""
    out = {}
    for t, choice in read_choices(ws, _refused).items():
        cap = choice["chosen_cap"]
        out[t] = ("unreached" if cap is None else None if cap == "none" else int(cap), choice)
    return out


def _spec(spec: OneShot, cap) -> OneShot | None:
    if cap is not None and cap < spec.config.grid[0]:
        return None  # below the row's first list size: no such capped rule
    return OneShot(spec.config, spec.models, max_list=cap)


class CapSweep:
    """Every candidate row at every cap, summarized on half A (curves recomputed
    only where a record pairs them)."""

    def __init__(self, rows: dict, targets):
        self.rows, self.targets = rows, tuple(targets)  # name -> (OneShot spec, traces)
        self.summary, self.dist = {}, {}
        for name, (spec, traces) in rows.items():
            for cap in CAPS:
                capped = _spec(spec, cap)
                if capped is None:
                    continue
                curve = counted_curve(capped, traces)
                self.summary[name, cap] = _summary(curve, self.targets)
                self.dist[name, cap] = {t: at_target(curve, t, "ndist") for t in self.targets}

    def curve(self, name: str, cap):
        spec, traces = self.rows[name]
        return counted_curve(_spec(spec, cap), traces)

    def dist_a(self, name: str, cap, t: float) -> float | None:
        s = self.summary.get((name, cap))
        value = s["at"][t]["ndist"] if s is not None else np.nan
        return float(value) if np.isfinite(value) else None

    def choose(self, t: float):
        """(row, cap) with the fewest half-A distances at exactly t, or None."""
        best = None
        for name in self.rows:
            for cap in CAPS:
                d = self.dist_a(name, cap, t)
                if d is not None and (best is None or d < best[0]):
                    best = (d, name, cap)
        return None if best is None else best[1:]


def _num(x) -> float | None:
    return float(x) if x is not None and np.isfinite(x) else None


def check_tuned(sweep: CapSweep, t: float, cap0, choice: dict) -> float | None:
    """The default one_shot's half-A distances at its tuned_caps cap; they must be the
    committed record's (and no cap may reach where that record found none)."""
    if cap0 == "unreached":
        reached = [cap_name(c) for c in CAPS if sweep.dist_a(BASE, c, t) is not None]
        if reached:
            raise ValueError(f"ablate {CHOICE} at {t}: {choice['record']} has no cap reach "
                             f"the target on half A, here caps {reached} do")
        return None
    ours, theirs = sweep.dist_a(BASE, cap0, t), _committed_dist(choice)
    if ours is None or theirs is None or not np.isclose(ours, theirs, rtol=MATCH_RTOL, atol=0):
        raise ValueError(f"ablate {CHOICE} at {t}: one_shot at cap {cap_name(cap0)} has {ours} "
                         f"distances on half A, {choice['record']} {theirs}")
    return ours


def choice_record(ws, sweep: CapSweep, t: float, tuned: tuple, v1_curve, rs: Resamples) -> dict:
    cap0, choice = tuned
    candidates = []
    for name in sweep.rows:
        for cap in CAPS:
            s = sweep.summary.get((name, cap))
            candidates.append(dict(row=name, cap=cap_name(cap), available=s is not None,
                                   dist_a=sweep.dist_a(name, cap, t),
                                   reaches_a=sweep.dist_a(name, cap, t) is not None,
                                   recall_range_a=list(s["span"]) if s else None))
    picked = sweep.choose(t)
    default_dist = check_tuned(sweep, t, cap0, choice)
    ratio = vs_v1 = None
    if picked is not None:
        chosen_curve = sweep.curve(*picked)
        if cap0 != "unreached":
            ratio = speedup_at(sweep.curve(BASE, cap0), chosen_curve, t, "ndist", rs)
        vs_v1 = speedup_at(v1_curve, chosen_curve, t, "ndist", rs)
    return dict(
        experiment=ws.config.name, kind="ablation_rival_choice", family=RV.FAMILY,
        query_set="half_a", n_queries=len(ws.half_a), target=t, caps=[cap_name(c) for c in CAPS],
        rows=list(sweep.rows), n_candidates=len(candidates),
        n_available=sum(c["available"] for c in candidates),
        n_reaching=sum(c["reaches_a"] for c in candidates), reached=picked is not None,
        chosen_row=picked[0] if picked else None,
        chosen_cap=cap_name(picked[1]) if picked else None,
        chosen_dist_a=sweep.dist_a(*picked, t) if picked else None,
        one_shot_tuned_cap=None if cap0 == "unreached" else cap_name(cap0),
        one_shot_tuned_cap_reached=cap0 != "unreached", one_shot_tuned_dist_a=default_dist,
        tuned_caps_record=choice["record"], tuned_caps_git_sha=choice["git_sha"],
        tuned_caps_committed_in=choice["committed_in"], matches_tuned_caps_record=True,
        one_shot_tuned_over_chosen=ratio, verdict=verdict(ratio),
        vs_v1=vs_v1, vs_v1_verdict=verdict(vs_v1), candidates=candidates,
        chosen_on="half_a", read_on="half_a")


def _committed_dist(choice: dict) -> float | None:
    return _num(json.loads(Path(choice["record"]).read_text()).get("dist_a_at_target"))


def spread_record(ws, sweep: CapSweep, sums: dict, t: float, tuned: tuple) -> dict:
    cap0 = tuned[0]
    out = dict(experiment=ws.config.name, kind="ablation_boot_spread", family=RV.FAMILY,
               query_set="half_a", n_queries=len(ws.half_a), target=t, boots=list(RV.BOOTS),
               boot_draws=RV.BOOT_DRAWS,
               one_shot_tuned_cap=None if cap0 == "unreached" else cap_name(cap0))
    for key, cap in (("cap256", SPREAD_CAP), ("tuned_cap", cap0)):
        ratios = []
        for i in RV.BOOTS:
            v1 = sums[RV.boot_name(i)][t]["w"]
            rival = np.nan if cap == "unreached" else \
                sweep.dist[RV.one_shot_boot_name(i), cap][t]
            ratios.append(float(rival / v1))
        ok = bool(np.isfinite(ratios).all())
        out[f"one_shot_{key}_over_v1_per_boot"] = [_num(r) for r in ratios]
        out[f"one_shot_{key}_in_range"] = ok
        out[f"one_shot_{key}_over_v1_min"] = float(np.min(ratios)) if ok else None
        out[f"one_shot_{key}_over_v1_max"] = float(np.max(ratios)) if ok else None
    return out


def rival_records(ws, rows: dict, sums: dict, v1_curve, rs: Resamples, want: set) -> list[dict]:
    """The rival_choice and boot_spread records named in `want`, at every curve target.
    `rows`: candidate name -> (OneShot spec, half-A traces of its grid)."""
    targets = tuple(ws.config.curve_targets)
    tuned = tuned_caps(ws)
    names = candidates_of() if CHOICE in want else \
        [RV.one_shot_boot_name(i) for i in RV.BOOTS]
    sweep = CapSweep({n: rows[n] for n in names}, targets)
    out = []
    for t in targets:
        if CHOICE in want:
            out.append((CHOICE, choice_record(ws, sweep, t, tuned[t], v1_curve, rs)))
        if SPREAD in want:
            out.append((SPREAD, spread_record(ws, sweep, sums, t, tuned[t])))
    return out
