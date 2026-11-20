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
"""
from __future__ import annotations

import numpy as np

PROBE_RUNS = 30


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
    keys: dict = {("path", None): (None, grid, None)} if path else {}
    for m, (curve, knob, schedule, policy) in plans.items():
        keys.setdefault((curve, knob), (m, [int(s) for s in schedule], policy))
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
