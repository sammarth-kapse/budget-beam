"""Task IMP-O: where Budget Beam's extra time per distance goes.

v1 needs fewer distances than the best one-shot but has tied it in time, so its
time per distance is higher. Here each query of half B is run, in the same
rotated passes, by arms that all end where v1 ends it, at list size L_i (its
stop at v1's committed knob from the `timed` step, read from the record and
never retuned). By the order property they count the same distances and return
the same top-k (checked; the step fails otherwise):
  plain       one plain stage to L_i: fixed ef's path, no pile;
  resume      v1's checkpoints up to L_i, no features, no policy: the cost of
              pausing and resuming (pile, widening, stage restarts);
  features    as resume, plus FeatureExtractor at every checkpoint (a policy
              that always continues and calls no model, `ContinuePolicy`);
  v1          Budget Beam at its knob on the whole grid: the model on top.
Beside them, not one of the four: plain_pile, the plain search with the pile
kept (schedule [L_i, L_i]: the pile's adds, and a widen that takes nothing, no
resume), which splits resume in two. Before IMP-O2 (DECISIONS 66) that widen
sealed the whole pile once; the lazy pile never seals a batch no widen takes
from, so plain_pile - plain is now the adds alone; v1_timed_path, v1 through the timed steps' own driver
(TimedSearch::run_pass), a check that the per-query driver adds nothing; and
one_shot at its committed knob, with its own distances, as a reference.

Every arm runs the unchanged run_query (cpp/src/runner.cpp). A query that v1
stops at the first checkpoint has a one-stage schedule in plain, resume and
features, and run_query keeps no pile for a one-stage schedule, so there resume
is plain itself and v1's first-stage pile adds fall into the model part; every
split is also given over the queries v1 stops later (`subset`).

Queries: half B, the first `timing.max_queries` (2,500, all of half B), as in
`timed`, whose time gap this explains. Nothing here chooses a knob.
Records go to results/<exp>/overhead/ only; no timings or caches are written.
"""
from __future__ import annotations

import json

import numpy as np

from .. import _core
from .. import records as rec
from ..calibrate import calibrate
from ..evaluate import Resamples
from ..timing import EachRun, KernelRun, instrumented_pass, time_runs
from .overhead_stats import Subset, arm_stats, part_stats
from .setup import Workspace
from .timed import overhead as probe_summary
from .tuned_pairs import uncommitted

STEP = "overhead"
SAME_WORK = ("plain", "plain_pile", "resume", "features", "v1", "v1_timed_path")
ARMS = SAME_WORK + ("one_shot",)
# part -> (higher arm, lower arm): the four arms' steps, the whole, and the extras
PARTS = {"resume": ("resume", "plain"), "features": ("features", "resume"),
         "model": ("v1", "features"), "staged_total": ("v1", "plain"),
         "pile_adds": ("plain_pile", "plain"), "resume_rest": ("resume", "plain_pile"),
         "driver_check": ("v1_timed_path", "v1"), "one_shot_vs_v1": ("one_shot", "v1")}
PROVISIONAL = "provisional, non-quiet"
QUIET = "quiet (the operator's statement; not checked)"


class OverheadRefused(RuntimeError):
    """The committed knobs cannot be used; nothing was written."""

    def __init__(self, detail: str):
        super().__init__(f"overhead refused: {detail}. Nothing written")


def committed_knob(ws: Workspace, target: float, policy: str) -> dict:
    """The knob of `policy` at `target` in the committed timed record, checked
    against today's calibration on half A (which must give the same knob)."""
    cfg = ws.config
    folder = cfg.results_dir / "timed"
    path = folder / f"{target}_{policy}.json"
    if not path.exists():
        raise OverheadRefused(f"no timed record {path}")
    changed = uncommitted([folder])
    if changed:
        raise OverheadRefused(f"uncommitted changes in {folder}: {changed[:5]}")
    record = json.loads(path.read_text())
    if record.get("git_dirty") is not False:
        raise OverheadRefused(f"{path} was made on a dirty tree")
    if record.get("config") != rec.resolved(cfg):
        raise OverheadRefused(f"{path} was made with another config")
    spec = ws.specs()[policy]
    today = calibrate(spec, ws.test.subset(ws.half_a), target).knob
    if spec.describe(today) != record["knob"]:
        raise OverheadRefused(f"today's calibration of {policy} at {target} gives "
                              f"{spec.describe(today)}, the record {record['knob']}")
    return {"knob": today, "record": str(path), "git_sha": record.get("git_sha")}


def build_arms(ws: Workspace, stops: np.ndarray, v1_policy, one_shot: KernelRun) -> dict:
    """{arm: run} for queries whose v1 stop stages are `stops`."""
    grid = [int(g) for g in ws.config.grid]
    upto = [grid[: s + 1] for s in stops]
    return {"plain": EachRun([[grid[s]] for s in stops]),
            "plain_pile": EachRun([[grid[s], grid[s]] for s in stops]),
            "resume": EachRun(upto),
            "features": EachRun(upto, _core.ContinuePolicy()),
            "v1": EachRun([grid] * len(stops), v1_policy),
            "v1_timed_path": KernelRun(grid, v1_policy),
            "one_shot": EachRun([one_shot.schedule] * len(stops), one_shot.policy)}


def same_results(timed: dict) -> dict:
    """Whether the same-work arms counted the same distances and expansions and
    returned the same top-k as plain, query by query."""
    ref = timed["plain"]
    out = {}
    for arm in SAME_WORK[1:]:
        r = timed[arm]
        out[arm] = {key: bool(np.array_equal(r[key], ref[key]))
                    for key in ("ndist", "nexp", "ids", "final_list")}
        out[arm]["dists"] = bool(np.array_equal(r["dists"], ref["dists"]))
    return out


def _estimate_seconds(ws: Workspace, n: int, reps: int) -> float:
    """From the committed timed records' service times: every arm but one_shot
    about v1's (the same work), plus warm-up and the two instrumented passes."""
    folder = ws.config.results_dir / "timed"
    total = 0.0
    for t in ws.config.targets:
        ms = {p: json.loads((folder / f"{t}_{p}.json").read_text())["svc_ms_mean"]
              for p in ("budget_beam", "one_shot")}
        per_pass = n * ((len(ARMS) - 1) * ms["budget_beam"] + ms["one_shot"]) / 1e3
        total += per_pass * (reps + 1) + 2 * n * ms["budget_beam"] / 1e3
    return total


def run_overhead(ws: Workspace, provisional: bool = False) -> list[dict]:
    cfg = ws.config
    knobs = {t: {p: committed_knob(ws, t, p) for p in ("budget_beam", "one_shot")}
             for t in cfg.targets}  # every refusal comes before anything runs
    picked = ws.half_b[: cfg.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    traces_b, reps = ws.test.subset(picked), cfg.timing["reps"]
    label = PROVISIONAL if provisional else QUIET
    print(f"overhead: {len(ARMS)} arms x {len(cfg.targets)} targets, {reps} passes over "
          f"{len(picked)} queries of half B ({label}); estimated "
          f"{_estimate_seconds(ws, len(picked), reps) / 60:.1f} min of timed passes")
    rs = Resamples(len(picked), reps, n_boot=2000)
    specs = ws.specs()
    v1_spec, os_spec = specs["budget_beam"], specs["one_shot"]
    folder, out = cfg.results_dir / STEP, []
    for t in cfg.targets:
        v1_knob, os_knob = knobs[t]["budget_beam"]["knob"], knobs[t]["one_shot"]["knob"]
        stops = v1_spec.stops(traces_b, v1_knob)
        one_shot = KernelRun(os_spec.schedule(os_knob), os_spec.build(os_knob))
        arms = build_arms(ws, stops, v1_spec.build(v1_knob), one_shot)
        timed = time_runs(ws.graph, queries, kth, arms, cfg.k, reps)
        # after the timed passes, on their own search memory (as in `timed`)
        probes = {"v1": instrumented_pass(ws.graph, queries, arms["v1_timed_path"], cfg.k),
                  "one_shot": instrumented_pass(ws.graph, queries, one_shot, cfg.k)}
        checks = same_results(timed)
        replay = {"v1": v1_spec.stop_lists(traces_b, v1_knob),
                  "one_shot": os_spec.stop_lists(traces_b, os_knob)}
        live = {arm: bool(np.array_equal(timed[arm]["final_list"], replay[arm]))
                for arm in replay}
        live["v1_timed_path"] = bool(np.array_equal(timed["v1_timed_path"]["final_list"],
                                                    replay["v1"]))
        if not all(all(c.values()) for c in checks.values()) or not all(live.values()):
            raise RuntimeError(f"overhead at {t}: the arms did not end where v1 does "
                               f"(same_results {checks}, live_matches_replay {live}); "
                               "nothing written")
        subsets = [Subset("all", np.ones(len(picked), bool), rs),
                   Subset("first", stops == 0, rs), Subset("later", stops > 0, rs)]
        common = dict(experiment=cfg.name, target=t, timing_label=label,
                      queries=f"half B, first {len(picked)}", n_passes=reps,
                      knobs=knobs[t])
        for arm in ARMS:
            r = timed[arm]
            record = dict(common, kind="overhead", arm=arm,
                          stages_mean=float((r["stop_stage"] + 1).mean()),
                          n_checks_mean=float(r["n_checks"].mean()),
                          expansions_mean=float(r["nexp"].mean()),
                          recall_mean=float(r["recall"].mean()),
                          live_matches_replay=live.get(arm),
                          **arm_stats(subsets[0], r),
                          by_subset={s.name: arm_stats(s, r) for s in subsets[1:]})
            if arm in probes:
                record["instrumented"] = probe_summary(
                    probes[arm], r, (v1_spec if arm == "v1" else os_spec).model_calls(
                        traces_b, v1_knob if arm == "v1" else os_knob))
            out.append(record)
            ws.record(folder, f"{t}_{arm}", **record)
        for sub in subsets:
            for part, (high, low) in PARTS.items():
                record = dict(common, kind="overhead_split", subset=sub.name, part=part,
                              high=high, low=low,
                              **part_stats(sub, timed[high], timed[low],
                                           same_work=high in SAME_WORK and low in SAME_WORK))
                out.append(record)
                ws.record(folder, f"{t}_{sub.name}_{part}", **record)
        record = dict(common, kind="overhead_check", same_results=checks,
                      all_same_results=True, live_matches_replay=live,
                      all_live_matches_replay=True,
                      v1_stops_at_first_share=float((stops == 0).mean()),
                      v1_stop_stage_counts=np.bincount(stops, minlength=len(cfg.grid)).tolist(),
                      core_l2_kernel=_core.L2_KERNEL)
        out.append(record)
        ws.record(folder, f"{t}_check", **record)
    return out
