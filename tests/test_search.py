"""The search kernel: order property, resumability, agreement with hnswlib."""
import numpy as np

from budget_beam import _core
from budget_beam.metrics import tie_aware_recall


def test_expansion_order_does_not_depend_on_list_size(workspace):
    """A search at L makes exactly the first moves of a search at any larger L."""
    graph, queries = workspace.graph.core, workspace.bundle.test[:100]
    sizes = [16, 32, 64, 128, 256]
    for q in queries:
        orders = [_core.expansion_order(graph, q, size, 10) for size in sizes]
        for small, large in zip(orders, orders[1:]):
            assert large[: len(small)] == small


def test_resumed_search_equals_fresh_search(workspace):
    """Stage s of a staged search returns what a plain search at grid[s] returns."""
    cfg, test = workspace.config.search, workspace.test
    queries = workspace.bundle.test
    for stage in (0, 5, 11, len(cfg.grid) - 1):
        fresh = _core.search(workspace.graph.core, queries, [cfg.grid[stage]], None,
                             cfg.k, 2)
        assert np.array_equal(fresh["ids"], test.ids[:, stage])
        assert np.array_equal(fresh["work"], test.work[:, stage])


def test_recall_grows_with_list_size(workspace):
    mean = workspace.test.recall.mean(0)
    assert np.all(np.diff(mean) >= -1e-9)
    assert mean[-1] > 0.99


def test_fixed_search_matches_hnswlib(workspace):
    """Same graph, same ef: our kernel and hnswlib's search find the same quality."""
    queries, kth = workspace.bundle.test, workspace.bundle.kth_test
    ours = _core.search(workspace.graph.core, queries, [64], None, 10, 2)
    _, ref_dists, _ = workspace.hnsw_reference().search(queries, 10, 64, 1)
    ours_recall = tie_aware_recall(ours["dists"], kth).mean()
    ref_recall = tie_aware_recall(ref_dists, kth).mean()
    assert abs(ours_recall - ref_recall) < 0.005
