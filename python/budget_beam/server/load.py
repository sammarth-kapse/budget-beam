"""Load generation and serving experiments.

`run_load` drives the real multi-threaded C++ server. `simulate_fcfs` is the
pilot's queueing model, kept to cross-check the real server at low load.
"""
from __future__ import annotations

import heapq

import numpy as np

from .. import _core
from ..index import GraphIndex


def poisson_arrivals(rate_per_s: float, n: int, seed: int = 0) -> np.ndarray:
    """Arrival times (seconds) of n requests from many independent clients."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(1.0 / rate_per_s, n))


def request_plan(n_queries: int, n_requests: int, seed: int = 0) -> np.ndarray:
    """Which query each request runs: drawn with replacement, fixed by the seed,
    so every policy at a load level and seed serves the same requests."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_queries, n_requests).astype(np.int32)


def run_load(graph: GraphIndex, queries: np.ndarray, schedule: list[int], policy,
             k: int, rate_per_s: float, n_requests: int, workers: int,
             seed: int = 0, load_gain: float = 0.0) -> dict:
    """Serves n_requests randomly chosen queries at the given open-loop rate."""
    which = request_plan(len(queries), n_requests, seed)
    arrival = poisson_arrivals(rate_per_s, n_requests, seed + 1)
    out = _core.serve(graph.core, np.ascontiguousarray(queries, np.float32), which,
                      arrival, schedule, policy, k, workers, load_gain)
    out["query_index"] = which
    return out


def simulate_fcfs(arrival: np.ndarray, service: np.ndarray, workers: int) -> np.ndarray:
    """Latency of each request in an ideal first-come-first-served queue."""
    free = [0.0] * workers
    latency = np.empty(len(arrival))
    for i, (a, s) in enumerate(zip(arrival, service)):
        start = max(a, heapq.heappop(free))
        heapq.heappush(free, start + s)
        latency[i] = start + s - a
    return latency
