"""Cumulative time at each checkpoint of one query, from the instrumented pass.

`TimedSearch.run_instrumented_stages` (cpp/src/probed_query.cpp) reads a clock at the end
of each checkpoint (its stage, features and decision); the timed loop has no such clock.
Each rule runs on its own schedule and policy; the path is the plain staged search over
the whole grid. Rules run `runs` rounds in rotated order and the medians are kept. Checks:
the path's work at every checkpoint equals the cached trace's, and every rule stops where
its checked search did (list size and distances), else `ProbeMismatch`.

Used by the live server (`live.py`, on request) and by the export (`export.py`, once per
stored query, so the app's fixed Results page can show time). These are warm-cache times
on whatever machine ran them, not a quiet run, and a little slower than the timed loop.
On an SSD experiment (task K1-b) the session is the SSD search (`timed_session`), which
has no clock at each checkpoint: each rule gets its whole-query time from the SSD
instrumented pass (stop, distances and model calls checked), and the plain path is not
probed (`NO_SSD_PATH`); warm cache except the node file, read uncached from SSD.
"""
from __future__ import annotations

import numpy as np

PROBE_RUNS = 30
# The SSD session (task K1-a) has the timed and instrumented passes but no clock at each
# checkpoint: an SSD probe gives each rule's total time per run (`_totals`).
NO_STAGE_CLOCK = ("no time at each checkpoint: the SSD session's instrumented pass "
                  "(SsdTimedSearch.run_instrumented_pass) clocks whole queries only")
NO_SSD_PATH = ("not probed on the SSD: the plain search over the whole grid would need a "
               "clock at every checkpoint, which the SSD session does not have")


class ProbeMismatch(RuntimeError):
    """An instrumented run left the checked path or stop: no time is given."""


def _summary(schedule: list[int], visited: list[int], seconds: list) -> dict:
    total = np.array([t for t, _ in seconds]) * 1e6
    per = np.stack([s for _, s in seconds]) * 1e6
    return {"stage": visited, "list": [schedule[s] for s in visited],
            "stage_us": [round(float(v), 3) for v in np.median(per, 0)],
            "total_us": round(float(np.median(total)), 3),
            "p10_us": round(float(np.percentile(total, 10)), 3),
            "p90_us": round(float(np.percentile(total, 90)), 3), "runs": len(total)}


def timed_session(ws, k: int, max_list: int):
    """The timed session of the workspace's graph: in RAM, or the SSD search when the graph
    has a node file (`ssd_nodes.SsdGraph`, as `timing._session` picks it)."""
    from budget_beam import _core
    nodes = getattr(ws.graph, "nodes", None)
    if nodes is None:
        return _core.TimedSearch(ws.graph.core, k, max_list)
    return _core.SsdTimedSearch(ws.graph.core, str(nodes.path), k, max_list, nodes.block)


def on_ssd(session) -> bool:
    return not hasattr(session, "run_instrumented_stages")


def _totals(session, query, keys: dict, order: list, stops: dict, runs: int) -> dict:
    """Each rule's whole-query time on the SSD session's instrumented pass, `runs` rounds
    in rotated order; every run must stop where the checked search did."""
    seconds: dict = {key: [] for key in order}
    for r in range(runs):
        shift = r % len(order)
        for key in order[shift:] + order[:shift]:
            m, schedule, policy = keys[key]
            out = session.run_instrumented_pass(query, schedule, policy)
            if int(out["final_list"][0]) != stops[m]["stop"] or \
                    int(out["work"][0, 0]) != stops[m]["dist"] or \
                    int(out["model_calls"][0]) != int(stops[m].get("calls", 0)):
                raise ProbeMismatch(f"{m}: an instrumented SSD run stopped elsewhere than the "
                                    "checked search")
            seconds[key].append((float(out["seconds"][0]), float(out["feature_s"][0]),
                                 float(out["policy_s"][0])))
    got = {}
    for key in order:
        total, feature, policy = (np.array(v) * 1e6 for v in zip(*seconds[key]))
        got[key] = {"stage": None, "list": None, "stage_us": None,
                    "stage_us_reason": NO_STAGE_CLOCK,
                    "total_us": round(float(np.median(total)), 3),
                    "p10_us": round(float(np.percentile(total, 10)), 3),
                    "p90_us": round(float(np.percentile(total, 90)), 3), "runs": len(total),
                    "final_list": stops[keys[key][0]]["stop"],
                    "feature_us": round(float(np.median(feature)), 3),
                    "policy_us": round(float(np.median(policy)), 3),
                    "clock": "SsdTimedSearch.run_instrumented_pass, whole query"}
    return got


def probe(session, grid, query: np.ndarray, plans: dict, stops: dict, work: np.ndarray,
          runs: int = PROBE_RUNS, path: bool = True) -> dict:
    """{"path": run or None, "methods": {method: run}} for one query (1, dim).

    plans: {method: (curve, knob, schedule, policy)}; methods sharing (curve, knob) run
    once. stops: {method: {"stop", "dist", ...}} from the checked search. work: the cached
    trace's (n_stages, 2) work of this query.
    """
    query = np.ascontiguousarray(query, np.float32).reshape(1, -1)
    grid = [int(g) for g in grid]
    work = np.asarray(work).astype(np.uint32)
    ssd = on_ssd(session)
    keys: dict = {("path", None): (None, grid, None)} if path and not ssd else {}
    for m, (curve, knob, schedule, policy) in plans.items():
        keys.setdefault((curve, knob), (m, [int(s) for s in schedule], policy))
    if ssd:
        got = _totals(session, query, keys, list(keys), stops, runs) if keys else {}
        out = {"path": None,
               "methods": {m: got[(curve, knob)] for m, (curve, knob, _, _) in plans.items()}}
        if path:
            out["path_reason"] = NO_SSD_PATH
        return out
    if not keys:
        return {"path": None, "methods": {}}
    order = list(keys)
    stages: dict = {}
    seconds: dict = {key: [] for key in order}
    for r in range(runs):
        shift = r % len(order)
        for key in order[shift:] + order[:shift]:
            m, schedule, policy = keys[key]
            out = session.run_instrumented_stages(query, schedule, policy)
            visited = out["stage"].tolist()
            if m is None:
                if visited != list(range(len(grid))) or not np.array_equal(out["stage_work"], work):
                    raise ProbeMismatch("the instrumented plain search left the cached trace's path")
            else:
                if out["final_list"] != stops[m]["stop"] or out["ndist"] != stops[m]["dist"]:
                    raise ProbeMismatch(f"{m}: an instrumented run stopped elsewhere than the "
                                        "checked search")
                if schedule == grid and not np.array_equal(out["stage_work"], work[visited]):
                    raise ProbeMismatch(f"{m}: an instrumented run's checkpoints left the cached "
                                        "trace's path")
            if stages.setdefault(key, visited) != visited:
                raise ProbeMismatch("instrumented runs of one rule visited other checkpoints")
            seconds[key].append((out["seconds"], out["stage_seconds"]))
    by_key = {key: _summary(keys[key][1], stages[key], seconds[key]) for key in order}
    return {"path": by_key.get(("path", None)),
            "methods": {m: by_key[(curve, knob)] for m, (curve, knob, _, _) in plans.items()}}
