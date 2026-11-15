"""Flattened forests, ground truth, recall metric and file round trips."""
import numpy as np

from budget_beam.data import Bundle, exact_topk
from budget_beam.index import GraphIndex
from budget_beam.metrics import tie_aware_recall
from budget_beam.model.gbdt import fit_forest
from budget_beam.traces import Traces


def test_flat_forest_matches_sklearn():
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 6)).astype(np.float32)
    y = np.sin(x[:, 0]) + x[:, 1] * x[:, 2] + 0.1 * rng.standard_normal(3000)
    flat = fit_forest(x, y, backend="sklearn")
    reference = HistGradientBoostingRegressor(
        max_iter=30, learning_rate=0.15, max_leaf_nodes=15, min_samples_leaf=50,
        early_stopping=False, random_state=0).fit(x, y)
    assert np.allclose(flat.predict(x), reference.predict(x), atol=1e-6)


def test_exact_topk_against_naive():
    rng = np.random.default_rng(1)
    base, queries = rng.standard_normal((500, 8)), rng.standard_normal((20, 8))
    ids, kth = exact_topk(base, queries, 5)
    naive = ((queries[:, None] - base[None]) ** 2).sum(-1)
    assert np.array_equal(ids, np.argsort(naive, 1)[:, :5])
    assert np.allclose(kth, np.sort(naive, 1)[:, 4], rtol=1e-5)


def test_tie_aware_recall():
    dists = np.array([[0.1, 0.2, 0.3], [0.1, 0.5, np.inf]], np.float32)
    assert np.allclose(tie_aware_recall(dists, np.array([0.3, 0.3])), [1.0, 1 / 3])


def test_round_trips(workspace, tmp_path):
    workspace.bundle.save(tmp_path)
    again = Bundle.load(tmp_path, workspace.bundle.name)
    assert np.array_equal(again.gt_test, workspace.bundle.gt_test)

    workspace.graph.save(tmp_path, "g")
    graph = GraphIndex.load(tmp_path, "g", workspace.bundle.base)
    assert np.array_equal(graph.adj, workspace.graph.adj) and graph.entry == workspace.graph.entry

    workspace.test.save(tmp_path / "t.npz")
    traces = Traces.load(tmp_path / "t.npz")
    assert np.array_equal(traces.list_work, workspace.test.list_work)
    assert np.array_equal(traces.list_recall, workspace.test.list_recall, equal_nan=True)
    assert not (tmp_path / "t.tmp.npz").exists()


def test_traces_from_older_caches_load(workspace, tmp_path):
    """Caches written before list curves carried fixed_* arrays; they still load."""
    old = {name: getattr(workspace.test, name) for name in ("feats", "ids", "dists", "work",
                                                           "recall")}
    np.savez(tmp_path / "old.npz", fixed_recall=np.zeros((3, 2)), **old)
    traces = Traces.load(tmp_path / "old.npz")
    assert traces.list_recall is None and np.array_equal(traces.ids, workspace.test.ids)
