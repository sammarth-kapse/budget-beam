"""The search kernel: order property, resumability, agreement with the graph library."""
import numpy as np

from budget_beam import _core
from budget_beam.metrics import tie_aware_recall


def test_expansion_order_does_not_depend_on_list_size(any_workspace):
    """A search at L makes exactly the first moves of a search at any larger L."""
    workspace = any_workspace
    graph, queries = workspace.graph.core, workspace.bundle.test[:100]
    sizes = [16, 32, 64, 128, 256]
    for q in queries:
        orders = [_core.expansion_order(graph, q, size, 10) for size in sizes]
        for small, large in zip(orders, orders[1:]):
            assert large[: len(small)] == small


def test_resumed_search_equals_fresh_search(any_workspace):
    """Stage s of a staged search returns what a plain search at grid[s] returns."""
    workspace = any_workspace
    cfg, test = workspace.config.search, workspace.test
    queries = workspace.bundle.test
    for stage in (0, 5, 11, len(cfg.grid) - 1):
        fresh = _core.search(workspace.graph.core, queries, [cfg.grid[stage]], None,
                             cfg.k, 2)
        assert np.array_equal(fresh["ids"], test.ids[:, stage])
        assert np.array_equal(fresh["work"], test.work[:, stage])


def test_recall_grows_with_list_size(any_workspace):
    mean = any_workspace.test.recall.mean(0)
    assert np.all(np.diff(mean) >= -1e-9)
    assert mean[-1] > 0.99


def test_fixed_search_matches_hnswlib(workspace):
    """Same graph, same ef: our kernel and hnswlib's search find the same quality."""
    queries, kth = workspace.bundle.test, workspace.bundle.kth_test
    ours = _core.search(workspace.graph.core, queries, [64], None, 10, 2)
    hnswlib = workspace.references()[0]
    assert hnswlib.name == "hnswlib_reference"
    _, dists = hnswlib.search(queries, 10, 64)
    ours_recall = tie_aware_recall(ours["dists"], kth).mean()
    ref_recall = tie_aware_recall(dists, kth).mean()
    assert abs(ours_recall - ref_recall) < 0.005
    timed = hnswlib.time_pass(queries, 10, 64)  # the timed pass returns the same answers
    assert np.array_equal(timed["dists"], dists) and np.all(timed["seconds"] > 0)


def test_order_and_resume_hold_with_exact_distance_ties():
    """Integer coordinates make squared distances integers, so ties are everywhere.

    The order property must not depend on how ties happen to fall: the kernel
    breaks them by node id everywhere.
    """
    from budget_beam.index import build_hnsw
    grid = np.stack(np.meshgrid(*[[-1, 0, 1]] * 8, indexing="ij"), -1).reshape(-1, 8)
    base = grid.astype(np.float32)
    queries = np.random.default_rng(0).integers(-2, 3, (150, 8)).astype(np.float32)
    graph = build_hnsw(base, m=8, ef_construction=64, threads=1).core
    sizes = [16, 20, 32, 48, 64, 128, 256]
    for q in queries[:60]:
        orders = [_core.expansion_order(graph, q, size, 10) for size in sizes]
        for small, large in zip(orders, orders[1:]):
            assert large[: len(small)] == small
    staged = _core.trace(graph, queries, sizes, 10, 1)
    for stage, size in enumerate(sizes):
        fresh = _core.search(graph, queries, [size], None, 10, 1)
        assert np.array_equal(fresh["ids"], staged["ids"][:, stage])
        assert np.array_equal(fresh["work"], staged["work"][:, stage])
