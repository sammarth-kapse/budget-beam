"""List curves: one search read off at every list size equals a fresh search there."""
import numpy as np

from budget_beam import _core
from budget_beam.metrics import recall_limit, tie_aware_recall
from budget_beam.traces import list_curves


def test_list_curves_equal_fresh_searches_at_every_list_size(any_k_workspace):
    ws = any_k_workspace
    k, top = ws.config.k, ws.config.grid[-1]
    queries, kth = ws.bundle.test[:40], ws.bundle.kth_test[:40]
    recall, work = list_curves(ws.graph, queries, kth, k, top, threads=2)
    assert recall.shape == (40, top + 1) and np.isnan(recall[:, :k]).all()
    for size in range(k, top + 1):
        fresh = _core.search(ws.graph.core, queries, [size], None, k, 2)
        assert np.array_equal(fresh["work"], work[:, size]), size
        assert np.array_equal(tie_aware_recall(fresh["dists"], kth).astype(np.float32),
                              recall[:, size]), size


def test_list_curves_count_hits_against_the_recall_limit(workspace):
    queries, kth = workspace.bundle.test[:5], workspace.bundle.kth_test[:5]
    out = _core.list_curves(workspace.graph.core, queries, recall_limit(kth), 10, 64, 1)
    assert out["hits"].dtype == np.uint8 and out["hits"][:, 10:].max() <= 10
    # a limit below every distance counts nothing
    none = _core.list_curves(workspace.graph.core, queries, np.full(5, -1.0, np.float32),
                             10, 64, 1)
    assert none["hits"].max() == 0 and np.array_equal(none["ndist"], out["ndist"])


def test_fixed_ef_reads_the_test_traces_list_curves(workspace):
    spec, test = workspace.specs()["fixed"], workspace.test
    for ef in (10, 23, 64, 1024):
        fresh = _core.search(workspace.graph.core, workspace.bundle.test, [ef], None, 10, 2)
        outcome = spec.outcome(test, ef)
        assert np.array_equal(outcome.ndist, fresh["work"][:, 0])
        assert np.array_equal(outcome.recall,
                              tie_aware_recall(fresh["dists"], workspace.bundle.kth_test)
                              .astype(np.float32))
