"""The open-loop server returns the same answers as a direct search."""
import numpy as np

from budget_beam import _core
from budget_beam.server import poisson_arrivals, run_load, simulate_fcfs


def test_server_matches_direct_search(any_workspace):
    workspace = any_workspace
    spec = workspace.specs()["budget_beam"]
    knob = spec.knobs()[150]
    schedule, policy = spec.schedule(knob), spec.build(knob)
    queries = workspace.bundle.test
    out = run_load(workspace.graph, queries, schedule, policy, 10, rate_per_s=5000,
                   n_requests=800, workers=2)
    direct = _core.search(workspace.graph.core, queries, schedule, policy, 10, 2)
    assert np.array_equal(out["ids"], direct["ids"][out["query_index"]])
    assert np.all(out["latency"] >= out["service"] - 1e-9)


def test_fcfs_simulation_idle_server():
    arrival = poisson_arrivals(10.0, 50)
    service = np.full(50, 1e-6)
    assert np.allclose(simulate_fcfs(arrival, service, 2), service)
