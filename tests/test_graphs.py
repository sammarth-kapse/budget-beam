"""Graph kinds: NSG and Vamana export, builder dispatch, cache separation, reference rows."""
import numpy as np
import pytest

from budget_beam import _core, cli
from budget_beam.experiments.offline import run_offline
from budget_beam.experiments.setup import ExperimentConfig, open_workspace
from budget_beam.experiments.timed import run_timed
from budget_beam.index import GraphIndex
from budget_beam.index.faiss_nsg import compact_rows
from budget_beam.index.graph import unreachable_count
from conftest import estimates_outside

# Library searches per kind; the first runs on our exact graph, Faiss HNSW on its own.
REFERENCE_ROWS = {"hnsw": ["hnswlib_reference", "faiss_hnsw_reference"],
                  "nsg": ["faiss_nsg_reference"], "vamana": []}
SAME_GRAPH = {"hnswlib_reference", "faiss_nsg_reference"}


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


def test_timed_step_writes_the_kind_s_reference_rows(any_workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    kind = any_workspace.graph.kind
    records = run_timed(any_workspace)
    assert estimates_outside(records) == []
    assert all(r["live_matches_replay"] for r in records if "live_matches_replay" in r)
    refs = [r for r in records if r["policy"].endswith("_reference")]
    targets = any_workspace.config.targets
    assert [r["policy"] for r in refs] == REFERENCE_ROWS[kind] * len(targets)
    assert {r["policy"] for r in records} - set(REFERENCE_ROWS[kind]) == \
        set(any_workspace.config.policies)
    fixed = {r["target"]: r for r in records if r["policy"] == "fixed"}
    for ref in refs:
        assert ref["svc_ms_mean"] > 0 and len(ref["svc_ms_pass_means"]) == ref["n_passes"]
        assert ref["knob"] == fixed[ref["target"]]["knob"]  # at fixed ef's list size
        assert np.isclose(ref["recall_gap_vs_fixed"],
                          ref["recall_mean"] - fixed[ref["target"]]["recall_mean"])
        if ref["policy"] in SAME_GRAPH:
            # same graph, same list size: the library finds what our kernel finds
            assert abs(ref["recall_gap_vs_fixed"]) < 0.01
        else:
            assert ref["recall_mean"] > 0.8 and ref["dist_mean"] > 0
    folder = any_workspace.config.results_dir / "timed"
    for name in REFERENCE_ROWS[kind]:
        assert (folder / f"{targets[0]}_{name}.json").exists()
    for r in records:
        if "recall_p1" in r:
            assert r["recall_p1"] <= r["recall_p5"] <= r["recall_p10"]
        if r.get("svc_ms_p50") is not None:
            p = [r[f"svc_ms_{q}"] for q in ("p50", "p95", "p99", "p999")]
            assert p == sorted(p)
        if r["policy"] in any_workspace.config.policies:  # overhead from the instrumented pass
            assert r["instrumented_matches_timed"] and r["model_calls_match_replay"]
            assert 0 <= r["features_share"] + r["policy_share"] < 1
            assert (r["model_calls_mean"] == 0) == (r["policy"] in ("fixed", "patience"))
    table = cli.format_table("timed", records)
    assert "timed: overhead" in table and "timed: recall and latency distribution" in table


def test_offline_step_counts_model_calls_and_prices_two_oracles(workspace, tmp_path,
                                                                monkeypatch):
    monkeypatch.chdir(tmp_path)
    records = run_offline(workspace)
    assert estimates_outside(records) == []
    for target in workspace.config.targets:
        rows = {r["policy"]: r for r in records if r["target"] == target}
        assert set(rows) == set(workspace.config.policies) | {"oracle", "oracle_expansions"}
        assert rows["oracle"]["priced_in"] == "ndist"
        assert rows["oracle_expansions"]["priced_in"] == "nexp"
        assert all(rows[o]["recall_mean"] >= target for o in ("oracle", "oracle_expansions"))
        assert rows["fixed"]["model_calls_mean"] == 0 < rows["budget_beam"]["model_calls_mean"]
        assert rows["budget_beam"]["recall_p1"] <= rows["budget_beam"]["recall_p10"]


def test_vamana_export_is_a_valid_single_layer_graph(vamana_workspace, tmp_path):
    g, base = vamana_workspace.graph, vamana_workspace.bundle.base
    n = len(base)
    assert g.kind == "vamana" and g.max_level == 0
    assert g.entry == int(((base - base.mean(0)) ** 2).sum(1).argmin())  # the medoid
    assert g.adj.shape == (n, 64) and g.adj.dtype == np.int32
    assert not np.any((g.adj[:, :-1] < 0) & (g.adj[:, 1:] >= 0))  # padding trails
    assert not np.any(g.adj == np.arange(n)[:, None])               # no self loops
    rows = np.sort(np.where(g.adj < 0, n + np.arange(64), g.adj), axis=1)
    assert not np.any(rows[:, 1:] == rows[:, :-1])                   # no repeated edges
    assert g.meta["unreachable"] == unreachable_count(g.adj, g.entry) <= n // 1000
    g.save(tmp_path, "g")
    again = GraphIndex.load(tmp_path, "g", base)
    assert again.kind == "vamana" and again.meta == g.meta and np.array_equal(again.adj, g.adj)


def test_robust_prune_follows_alpha_degree_and_candidate_cap():
    # From node 0: a = 1 is closest; b = 2 has d(0,b) / d(a,b) = 1.3025 / 1.2025
    # in squared L2, so alpha = 1 occludes it and alpha = 1.2 keeps it; c = 3
    # sits behind a on the same line and stays occluded.
    x = np.array([[0, 0], [1, 0], [0.55, 1], [2, 0]], np.float32)
    assert _core.vamana_prune(x, 0, [3, 2, 1], 1.0, 8, 750) == [1]
    assert _core.vamana_prune(x, 0, [3, 2, 1], 1.2, 8, 750) == [1, 2]
    assert _core.vamana_prune(x, 0, [3, 2, 1, 0], 1.2, 1, 750) == [1]  # degree bound, no self
    assert _core.vamana_prune(x, 0, [3, 2], 1.2, 8, 1) == [2]          # only the closest candidate


def test_vamana_alpha_adds_long_edges_and_build_is_reproducible(vamana_workspace):
    base = vamana_workspace.bundle.base[:2000]
    tight = _core.build_vamana(base, r=32, build_l=64, alpha=1.0, threads=1)["adj"]
    loose = _core.build_vamana(base, r=32, build_l=64, alpha=1.2, threads=1)["adj"]
    assert (loose >= 0).sum() > (tight >= 0).sum() and (loose >= 0).sum(1).max() <= 32
    again = _core.build_vamana(base, r=32, build_l=64, alpha=1.2, threads=1)["adj"]
    other = _core.build_vamana(base, r=32, build_l=64, alpha=1.2, seed=7, threads=1)["adj"]
    assert np.array_equal(again, loose) and not np.array_equal(other, loose)


def test_faiss_hnsw_reference_is_cached_with_its_parameters(tmp_path):
    from budget_beam.index import FaissHnswReference
    x = np.random.default_rng(0).standard_normal((2000, 16)).astype(np.float32)
    built = FaissHnswReference.load_or_build(tmp_path, x, 16, 200)
    cached = FaissHnswReference.load_or_build(tmp_path, x, 16, 200)
    assert built.params == cached.params == {"m": 16, "ef_construction": 200}
    _, a = built.search(x[:50], 10, 64)
    _, b = cached.search(x[:50], 10, 64)
    assert np.array_equal(a, b)
    with pytest.raises(ValueError, match="delete it to rebuild"):
        FaissHnswReference.load_or_build(tmp_path, x, 24, 200)
