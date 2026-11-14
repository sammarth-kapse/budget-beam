"""Graph kinds: NSG export, builder dispatch, cache separation, reference rows."""
import numpy as np
import pytest

from budget_beam.experiments.setup import ExperimentConfig, open_workspace
from budget_beam.experiments.timed import run_timed
from budget_beam.index import GraphIndex
from budget_beam.index.faiss_nsg import compact_rows
from budget_beam.index.graph import unreachable_count

REFERENCE_ROW = {"hnsw": "hnswlib_reference", "nsg": "faiss_nsg_reference"}


def test_compact_rows_moves_padding_to_the_end():
    adj = np.array([[3, -1, 2, -5], [-1, -1, 0, 1], [1, 2, 3, 0]], np.int64)
    out = compact_rows(adj)
    assert out.dtype == np.int32
    assert out.tolist() == [[3, 2, -1, -1], [0, 1, -1, -1], [1, 2, 3, 0]]


def test_unreachable_count():
    adj = np.array([[1, -1], [0, -1], [0, -1]], np.int32)  # nothing points at node 2
    assert unreachable_count(adj, 0) == 1
    assert unreachable_count(adj, 2) == 0


def test_nsg_export_is_a_valid_single_layer_graph(nsg_workspace, tmp_path):
    g = nsg_workspace.graph
    n = len(nsg_workspace.bundle.base)
    assert g.kind == "nsg" and g.max_level == 0 and 0 <= g.entry < n
    assert g.adj.shape == (n, 32) and g.adj.dtype == np.int32
    assert g.adj.min() >= -1 and g.adj.max() < n
    assert not np.any((g.adj[:, :-1] < 0) & (g.adj[:, 1:] >= 0))  # padding trails
    assert g.meta["unreachable"] == 0 and g.meta["r"] == 32
    g.save(tmp_path, "g")
    again = GraphIndex.load(tmp_path, "g", nsg_workspace.bundle.base)
    assert again.kind == "nsg" and again.meta == g.meta
    assert np.array_equal(again.adj, g.adj) and again.entry == g.entry


def test_cached_graph_of_another_kind_is_refused(workspace):
    """Reusing an experiment name for another graph must not reuse its cache."""
    cfg = ExperimentConfig(name=workspace.config.name, dataset=workspace.config.dataset,
                           graph={"kind": "nsg", "r": 32})
    with pytest.raises(ValueError, match="own experiment name"):
        open_workspace(cfg)
    cfg = ExperimentConfig(name=workspace.config.name, dataset=workspace.config.dataset,
                           graph={"m": 24, "ef_construction": 200})
    with pytest.raises(ValueError, match="own experiment name"):
        open_workspace(cfg)


def test_unknown_graph_kind_is_refused():
    with pytest.raises(ValueError, match="unknown graph kind"):
        ExperimentConfig(name="x", dataset={}, graph={"kind": "ivf"}).graph_spec


def test_timed_step_writes_the_kind_s_reference_row(any_workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kind = any_workspace.graph.kind
    records = run_timed(any_workspace)
    assert all(r["live_matches_replay"] for r in records if "live_matches_replay" in r)
    refs = [r for r in records if r["policy"] == REFERENCE_ROW[kind]]
    assert len(refs) == len(any_workspace.config.targets)
    fixed = {r["target"]: r for r in records if r["policy"] == "fixed"}
    for ref in refs:
        assert ref["svc_ms_mean"] > 0
        # same graph, same list size: the library finds what our kernel finds
        assert abs(ref["recall_mean"] - fixed[ref["target"]]["recall_mean"]) < 0.01
    folder = any_workspace.config.results_dir / "timed"
    assert (folder / f"{refs[0]['target']}_{REFERENCE_ROW[kind]}.json").exists()


def test_timed_step_skips_the_row_for_a_kind_without_reference(nsg_workspace, tmp_path,
                                                               monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(type(nsg_workspace), "reference", lambda self: None)
    records = run_timed(nsg_workspace)
    assert not any(r["policy"].endswith("_reference") for r in records)
    assert {r["policy"] for r in records} == set(nsg_workspace.config.policies)
