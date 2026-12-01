"""Cumulative time at each checkpoint of one query, from the instrumented pass.

`TimedSearch.run_instrumented_stages` (cpp/src/probed_query.cpp) reads a clock at the end
of each checkpoint (its stage, features and decision); the timed loop has no such clock.
Each rule runs on its own schedule and policy. As in the record timing (`budget_beam/timing.py`,
where a run's passes follow one another), each rule's `runs` repetitions run back to back after
one discarded warm-up repetition, and the rules' block order rotates from one call to the next.
The path (the plain staged search, never stopping) is timed one checkpoint at a time, after the
rules: for checkpoint i, the plain search over grid[:i+1], its own block of `runs` repetitions
after one discarded warm-up, and stage_us[i] is that block's median total. So no checkpoint's
time carries a later checkpoint's walk, and no run follows a larger search of another block
except at a block start. Values are kept as measured; if they are not non-decreasing,
`path_note` says where. (Until UI-3c the repetitions were interleaved, so the rule after the
L 1024 path always ran on caches that path had flushed, about 1.5x slow; probe times stored
before then carry that bias.) Checks, on every repetition including the warm-ups: the path's
work at every checkpoint equals the cached trace's, and every rule stops where its checked
search did (list size and distances), else `ProbeMismatch`.

Used by the live server (`live.py`, on request) and by the export (`export.py`, once per
stored query, so the app's fixed Results page can show time). These are warm-cache times
on whatever machine ran them, not a quiet run, and a little slower than the timed loop.
On an SSD experiment (task K1-b) the session is the SSD search (`timed_session`), which
has no clock at each checkpoint: each rule gets its whole-query time from the SSD
instrumented pass (stop, distances and model calls checked), and the plain path is not
probed (`NO_SSD_PATH`); warm cache except the node file, read uncached from SSD.
"""
from __future__ import annotations

import itertools

import numpy as np

PROBE_RUNS = 30
WARMUP = 1  # discarded repetitions before each block
_calls = itertools.count()  # rotates the rules' block order from one call to the next
# The SSD session (task K1-a) has the timed and instrumented passes but no clock at each
# checkpoint: an SSD probe gives each rule's total time per run (`_totals`).
NO_STAGE_CLOCK = ("no time at each checkpoint: the SSD session's instrumented pass "
                  "(SsdTimedSearch.run_instrumented_pass) clocks whole queries only")
NO_SSD_PATH = "No path timing on the SSD: its session has no clock at each checkpoint."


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


def block_order(keys: list, shift: int, last=None) -> list:
    """The order the blocks run in: the rules rotated by `shift`, then `last` (the path)."""
    rules = [k for k in keys if k != last]
    s = shift % len(rules) if rules else 0
    return rules[s:] + rules[:s] + ([last] if last in keys else [])


def run_blocks(order: list, runs: int, one) -> dict:
    """Each key's `runs` repetitions back to back after WARMUP discarded ones; `one(key)`
    runs (and checks) one repetition and returns its timing."""
    got: dict = {}
    for key in order:
        for _ in range(WARMUP):
            one(key)
        got[key] = [one(key) for _ in range(runs)]
    return got


def _totals(session, query, keys: dict, order: list, stops: dict, runs: int) -> dict:
    """Each rule's whole-query time on the SSD session's instrumented pass, `runs` repetitions
    back to back after one warm-up, block by block in `order`; every run must stop where the
    checked search did."""
    def one(key):
        m, schedule, policy = keys[key]
        out = session.run_instrumented_pass(query, schedule, policy)
        if int(out["final_list"][0]) != stops[m]["stop"] or \
                int(out["work"][0, 0]) != stops[m]["dist"] or \
                int(out["model_calls"][0]) != int(stops[m].get("calls", 0)):
            raise ProbeMismatch(f"{m}: an instrumented SSD run stopped elsewhere than the "
                                "checked search")
        return float(out["seconds"][0]), float(out["feature_s"][0]), float(out["policy_s"][0])
    seconds = run_blocks(order, runs, one)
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
          runs: int = PROBE_RUNS, path: bool = True, shift: int | None = None) -> dict:
    """{"path": run or None, "methods": {method: run}} for one query (1, dim).

    plans: {method: (curve, knob, schedule, policy)}; methods sharing (curve, knob) run
    once. stops: {method: {"stop", "dist", ...}} from the checked search. work: the cached
    trace's (n_stages, 2) work of this query. shift: the rules' block rotation (default:
    the next of a counter, so successive calls rotate).
    """
    query = np.ascontiguousarray(query, np.float32).reshape(1, -1)
    grid = [int(g) for g in grid]
    work = np.asarray(work).astype(np.uint32)
    ssd = on_ssd(session)
    shift = next(_calls) if shift is None else shift
    keys: dict = {}
    for m, (curve, knob, schedule, policy) in plans.items():
        keys.setdefault((curve, knob), (m, [int(s) for s in schedule], policy))
    if ssd:
        got = _totals(session, query, keys, block_order(list(keys), shift), stops, runs) if keys else {}
        out = {"path": None,
               "methods": {m: got[(curve, knob)] for m, (curve, knob, _, _) in plans.items()}}
        if path:
            out["path_reason"] = NO_SSD_PATH
        return out
    if not keys and not path:
        return {"path": None, "methods": {}}
    # The path: one block per checkpoint, the plain search over grid[:i+1], after the rules.
    path_keys = [("path", i) for i in range(len(grid))] if path else []
    for key in path_keys:
        keys[key] = (None, grid[:key[1] + 1], None)
    order = block_order([k for k in keys if k not in path_keys], shift) + path_keys
    stages: dict = {}

    def one(key):
        m, schedule, policy = keys[key]
        out = session.run_instrumented_stages(query, schedule, policy)
        visited = out["stage"].tolist()
        if m is None:
            n = key[1] + 1
            if visited != list(range(n)) or not np.array_equal(out["stage_work"], work[:n]):
                raise ProbeMismatch("the instrumented plain search left the cached trace's path "
                                    f"(checkpoint {key[1]})")
        else:
            if out["final_list"] != stops[m]["stop"] or out["ndist"] != stops[m]["dist"]:
                raise ProbeMismatch(f"{m}: an instrumented run stopped elsewhere than the "
                                    "checked search")
            if schedule == grid and not np.array_equal(out["stage_work"], work[visited]):
                raise ProbeMismatch(f"{m}: an instrumented run's checkpoints left the cached "
                                    "trace's path")
        if stages.setdefault(key, visited) != visited:
            raise ProbeMismatch("instrumented runs of one rule visited other checkpoints")
        return out["seconds"], out["stage_seconds"]
    seconds = run_blocks(order, runs, one)
    by_key = {key: _summary(keys[key][1], stages[key], seconds[key])
              for key in order if key not in path_keys}
    out = {"path": _path_summary(grid, [seconds[k] for k in path_keys]) if path else None,
           "methods": {m: by_key[(curve, knob)] for m, (curve, knob, _, _) in plans.items()}}
    if out["path"] is not None:
        dips = [grid[i] for i in range(1, len(grid))
                if out["path"]["stage_us"][i] < out["path"]["stage_us"][i - 1]]
        if dips:
            out["path_note"] = ("checkpoint times measured separately; not monotone at "
                                + ", ".join(f"L {g}" for g in dips))
    return out


def _path_summary(grid: list[int], blocks: list) -> dict:
    """stage_us[i]: the median total of checkpoint i's own runs; p10 / p90 and total from the
    last checkpoint's (the whole grid)."""
    totals = [np.array([t for t, _ in block]) * 1e6 for block in blocks]
    last = totals[-1]
    return {"stage": list(range(len(grid))), "list": list(grid),
            "stage_us": [round(float(np.median(t)), 3) for t in totals],
            "total_us": round(float(np.median(last)), 3),
            "p10_us": round(float(np.percentile(last, 10)), 3),
            "p90_us": round(float(np.percentile(last, 90)), 3), "runs": len(last),
            "clock": "one block per checkpoint: the plain search over the grid up to it"}
