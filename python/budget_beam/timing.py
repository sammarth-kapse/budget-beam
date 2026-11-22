"""Wall-clock measurement on the live search loop.

Runs are timed in passes: a pass runs one run (a policy at one knob, or a
library's own search at one list size) over all queries, single-threaded, so a
query's data has left the CPU cache before it is searched again. Every run
gets `reps` passes. Pass r visits the runs in an order rotated by r * len /
reps, so no run always comes first or last, and the library references are
timed in the same passes as our kernel, not in a separate call.

On a graph with a node file (`ssd_nodes.SsdGraph`, an experiment with
`storage: ssd`, task K1-a) the kernel runs on the SSD search: every expansion
reads its node's record uncached inside the query's timed region. Library
references and per-query schedules have no SSD path and are refused there.

The reported statistic is unchanged: each query keeps its fastest pass, and
the mean of those minima is the run's time. A reference timed per whole pass
(Faiss) keeps its fastest pass instead. Each run also keeps every pass's
per-query times (or pass means), so intervals can resample passes as well as
queries (`evaluate.py`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _core
from .index import GraphIndex
from .metrics import tie_aware_recall

DEFAULT_REPS = 5
WARMUP = 50


@dataclass
class KernelRun:
    """Our search kernel: a schedule and a C++ policy (None for fixed ef)."""
    schedule: list[int]
    policy: object = None


@dataclass
class EachRun:
    """Our kernel with a schedule per query (task IMP-O), so each query can end at
    its own list size; the same run_query, timed the same way as a KernelRun.
    A pass over the first n queries uses the first n schedules."""
    schedules: list[list[int]]
    policy: object = None


@dataclass
class ReferenceRun:
    """A graph library's own search at one list size."""
    reference: object
    list_size: int


def pass_orders(names: list, reps: int) -> list[list]:
    """Run order of every pass: pass r is the list rotated left by r * len / reps."""
    n = len(names)
    return [names[(r * n) // reps:] + names[: (r * n) // reps] for r in range(reps)]


def _kernel_pass(session, queries, run: KernelRun) -> dict:
    out = session.run_pass(queries, run.schedule, run.policy)
    return {"seconds": out["seconds"], "dists": out["dists"], "ids": out["ids"],
            "stop_stage": out["stop_stage"], "final_list": out["final_list"],
            "ndist": out["work"][:, 0].astype(np.float64),
            "nexp": out["work"][:, 1].astype(np.float64), "n_checks": out["n_checks"]}


def _each_pass(session, queries, run: EachRun) -> dict:
    out = session.run_pass_each(queries, run.schedules[: len(queries)], run.policy)
    return {"seconds": out["seconds"], "dists": out["dists"], "ids": out["ids"],
            "stop_stage": out["stop_stage"], "final_list": out["final_list"],
            "ndist": out["work"][:, 0].astype(np.float64),
            "nexp": out["work"][:, 1].astype(np.float64), "n_checks": out["n_checks"]}


def _session(graph: GraphIndex, k: int, max_list: int, runs=()):
    """The timed session: in RAM, or on the SSD search when the graph has a node file."""
    nodes = getattr(graph, "nodes", None)
    if nodes is None:
        return _core.TimedSearch(graph.core, k, max_list)
    other = sorted({type(r).__name__ for r in runs if not isinstance(r, KernelRun)})
    if other:
        raise ValueError(f"storage ssd times our kernel only; {other} have no SSD path")
    return _core.SsdTimedSearch(graph.core, str(nodes.path), k, max_list, nodes.block)


def _reference_pass(queries, k, run: ReferenceRun) -> dict:
    return run.reference.time_pass(queries, k, run.list_size)


def time_runs(graph: GraphIndex, queries: np.ndarray, kth_true: np.ndarray,
              runs: dict, k: int, reps: int = DEFAULT_REPS, warmup: int = WARMUP) -> dict:
    """Times every run in `runs` ({name: KernelRun | EachRun | ReferenceRun}) for
    `reps` passes.

    Returns {name: result}. A result holds per-query "recall"; "pass_means"
    (reps,) seconds per query of each pass; "svc_s" (the statistic above);
    "ids" and "dists", the top-k of the last pass; and, when timed per query,
    "pass_seconds" (reps, n) and "seconds" (n,) the per-query minimum. Kernel runs also hold stop_stage, final_list,
    ndist, nexp and n_checks.
    """
    queries = np.ascontiguousarray(queries, np.float32)
    widest = max([max(r.schedule) for r in runs.values() if isinstance(r, KernelRun)] +
                 [max(map(max, r.schedules)) for r in runs.values() if isinstance(r, EachRun)]
                 + [k])
    session = _session(graph, k, widest, runs.values())

    def one_pass(run, qs):
        if isinstance(run, KernelRun):
            return _kernel_pass(session, qs, run)
        if isinstance(run, EachRun):
            return _each_pass(session, qs, run)
        return _reference_pass(qs, k, run)

    for run in runs.values():  # warm caches and allocations
        one_pass(run, queries[:warmup])
    passes = {name: [] for name in runs}
    for order in pass_orders(list(runs), reps):
        for name in order:
            passes[name].append(one_pass(runs[name], queries))
    return {name: _summarize(passes[name], kth_true) for name in runs}


def instrumented_pass(graph: GraphIndex, queries: np.ndarray, run: KernelRun, k: int,
                      warmup: int = WARMUP) -> dict:
    """One extra pass of `run` with clocks around feature extraction and policy
    calls, and a count of model calls (`cpp/src/probed_query.cpp`).

    The timed passes are untouched: this pass runs after them, on its own
    search memory, and its clocks make it slower, so only its split of the
    time (and its counts) are reported. Per query: "seconds", "feature_s",
    "policy_s" (decisions, model calls included), "model_calls",
    "final_list", "ndist", "nexp", "n_checks".
    """
    queries = np.ascontiguousarray(queries, np.float32)
    session = _session(graph, k, max(max(run.schedule), k))
    session.run_instrumented_pass(queries[:warmup], run.schedule, run.policy)
    out = session.run_instrumented_pass(queries, run.schedule, run.policy)
    out["ndist"] = out["work"][:, 0].astype(np.float64)
    out["nexp"] = out["work"][:, 1].astype(np.float64)
    return out


def _summarize(passes: list[dict], kth_true) -> dict:
    last = passes[-1]
    result = {key: value for key, value in last.items()
              if key not in ("seconds", "dists", "ids", "total_s")}
    result["recall"] = tie_aware_recall(last["dists"], kth_true)
    result["ids"], result["dists"] = last["ids"], last["dists"]
    if last.get("seconds") is not None:
        result["pass_seconds"] = np.stack([p["seconds"] for p in passes])
        result["seconds"] = result["pass_seconds"].min(0)
        result["pass_means"] = result["pass_seconds"].mean(1)
        result["svc_s"] = float(result["seconds"].mean())
    else:
        result["pass_means"] = np.array([p["total_s"] / len(p["dists"]) for p in passes])
        result["seconds"] = result["pass_seconds"] = None
        result["svc_s"] = float(result["pass_means"].min())
    if "stop_stage" in last:  # the same query must take the same path every pass
        for p in passes[:-1]:
            if not np.array_equal(p["final_list"], last["final_list"]):
                raise RuntimeError("a query stopped at different list sizes in two passes")
    return result
