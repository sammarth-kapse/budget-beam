"""Task G: a graph imported read-only from a saved Faiss IndexHNSWFlat, and the
counted step on it (synthetic data; DECISIONS 60).

The fake "authors' files" here come from stock Faiss (pip), the authors' fork's
format: an index file, the driver's per-query ids and distances, and committed-
looking baselines records, laid out as the gist1m baselines step leaves them.
"""
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from budget_beam import _core, cli
from budget_beam.config import data_dir
from budget_beam.data.export import DIGESTS, _digest
from budget_beam.data.vecs import write_vecs
from budget_beam.experiments.counted import LABEL, LABEL_IMPORTED, PAIRS, run_counted
from budget_beam.experiments.import_check import returned_distances
from budget_beam.experiments.setup import ExperimentConfig, open_workspace
from budget_beam.index.faiss_common import faiss_module
from budget_beam.index.faiss_import import read_faiss_hnsw, to_graph
from budget_beam.metrics import tie_aware_recall
from conftest import UNIT_BRACKET, UNIT_TARGETS, estimates_outside

SOURCE = "unit_src"
INDEX = f"{SOURCE}/baselines/hnsw_M16_efC200.index"
CHECK_EFS = (16, 40, 64, 128)


def _snapshot(folder: Path) -> dict:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
            for p in folder.rglob("*") if p.is_file()}


def _faiss_index(vectors, m=16, ef_construction=200, metric=None):
    faiss = faiss_module()
    faiss.omp_set_num_threads(1)  # one thread: the same small graph every session
    index = (faiss.IndexHNSWFlat(vectors.shape[1], m) if metric is None else
             faiss.IndexHNSWFlat(vectors.shape[1], m, metric))
    index.hnsw.efConstruction = ef_construction
    index.add(np.ascontiguousarray(vectors, np.float32))
    return index


@pytest.fixture(scope="module")
def source_index(workspace):
    """A Faiss HNSW index of the unit bundle, saved where the baselines step keeps it."""
    path = data_dir() / INDEX
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss_module().write_index(_faiss_index(workspace.bundle.base), str(path))
    return path


def _config(workspace, name="unit_faissgraph", graph_import=INDEX) -> ExperimentConfig:
    return dataclasses.replace(workspace.config, name=name, graph_import=graph_import,
                               graph={"kind": "faiss_hnsw", "m": 16, "ef_construction": 200},
                               references=())


@pytest.fixture(scope="module")
def faiss_ws(workspace, source_index):
    return open_workspace(_config(workspace))


# ---- the import -------------------------------------------------------------

def test_import_holds_every_level_and_the_entry_as_faiss_does(workspace, source_index):
    faiss = faiss_module()
    index = faiss.read_index(str(source_index))
    h, n = index.hnsw, index.ntotal
    levels = faiss.vector_to_array(h.levels)
    offsets = faiss.vector_to_array(h.offsets).astype(np.int64)
    nb = faiss.vector_to_array(h.neighbors)
    parsed = read_faiss_hnsw(source_index)
    assert (parsed.n, parsed.d, parsed.m) == (n, index.d, 16)
    assert (parsed.entry, parsed.max_level) == (h.entry_point, h.max_level)
    assert parsed.ef_construction == 200 and levels.max() > 1  # upper levels exist
    graph = to_graph(parsed, workspace.bundle.base)
    assert graph.kind == "faiss_hnsw" and graph.adj.shape == (n, 32) and graph.up_m == 16
    assert (graph.entry, graph.max_level) == (h.entry_point, h.max_level)
    for v in np.random.default_rng(1).choice(n, 200, replace=False):
        assert np.array_equal(graph.adj[v], nb[offsets[v]:offsets[v] + 32])
        for level in range(1, levels[v]):
            lo = offsets[v] + 32 + 16 * (level - 1)
            assert np.array_equal(graph.up_nb[graph.up_ptr[v] + 16 * (level - 1):][:16],
                                  nb[lo:lo + 16]), (v, level)
        assert graph.up_ptr[v + 1] - graph.up_ptr[v] == 16 * (levels[v] - 1)
    assert graph.meta["late_ids_base"] == 0 and graph.meta["late_ids_upper"] == 0
    assert sum(graph.meta["nodes_per_level"]) == n


def test_our_kernel_on_the_imported_graph_returns_faiss_ids(faiss_ws, source_index):
    index = faiss_module().read_index(str(source_index))
    queries = faiss_ws.bundle.test[:300]
    for ef in CHECK_EFS:
        index.hnsw.efSearch = ef
        _, theirs = index.search(queries, 10)
        ours = _core.search(faiss_ws.graph.core, queries, [ef], None, 10, 1)["ids"]
        same = np.mean([set(a) == set(b) for a, b in zip(ours, theirs)])
        assert same >= 0.98, (ef, same)


def test_the_source_is_never_written(workspace, source_index, tmp_path):
    before = _snapshot(source_index.parent)
    ws = open_workspace(_config(workspace, "unit_fg_readonly"))
    again = open_workspace(_config(workspace, "unit_fg_readonly"))  # from its own cache
    assert _snapshot(source_index.parent) == before
    own = data_dir() / "unit_fg_readonly"
    assert (own / "graph.npz").exists() and (own / "traces_test.npz").exists()
    meta = json.loads((own / "graph.json").read_text())
    assert meta["source"] == str(source_index.resolve()) and meta["vectors_identical"]
    assert meta["source_identity"]["size"] == source_index.stat().st_size
    assert np.array_equal(ws.graph.adj, again.graph.adj)


def test_a_changed_source_is_refused(workspace, source_index):
    copy = data_dir() / "unit_src_copy" / "copy.index"
    copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_index, copy)
    cfg = _config(workspace, "unit_fg_changed", "unit_src_copy/copy.index")
    open_workspace(cfg)
    faiss = faiss_module()
    rebuilt = _faiss_index(workspace.bundle.base, ef_construction=200)
    rebuilt.hnsw.efSearch = 77  # another file with the same graph settings
    faiss.write_index(rebuilt, str(copy))
    with pytest.raises(ValueError, match="changed since"):
        open_workspace(cfg)


def test_a_missing_source_is_never_built(workspace):
    cfg = _config(workspace, "unit_fg_missing", "unit_nowhere/none.index")
    with pytest.raises(FileNotFoundError, match="never built"):
        open_workspace(cfg)
    assert not (data_dir() / "unit_nowhere").exists()


def test_a_source_inside_the_experiment_s_own_folder_is_refused(workspace, source_index):
    own = data_dir() / "unit_fg_own"
    own.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_index, own / "mine.index")
    with pytest.raises(ValueError, match="own folder"):
        open_workspace(_config(workspace, "unit_fg_own", "unit_fg_own/mine.index"))


def test_other_vectors_or_metrics_are_refused(workspace):
    folder = data_dir() / "unit_src_other"
    folder.mkdir(parents=True, exist_ok=True)
    faiss = faiss_module()
    moved = workspace.bundle.base.copy()
    moved[17] += 1e-3
    faiss.write_index(_faiss_index(moved), str(folder / "moved.index"))
    with pytest.raises(ValueError, match="not bundle"):
        open_workspace(_config(workspace, "unit_fg_moved", "unit_src_other/moved.index"))
    faiss.write_index(_faiss_index(workspace.bundle.base[:500], metric=faiss.METRIC_INNER_PRODUCT),
                      str(folder / "ip.index"))
    with pytest.raises(ValueError, match="not squared L2"):
        read_faiss_hnsw(folder / "ip.index")
    (folder / "junk.index").write_bytes(b"IxF2" + bytes(64))
    with pytest.raises(ValueError, match="not a Faiss IndexHNSWFlat"):
        read_faiss_hnsw(folder / "junk.index")


def test_the_kind_and_the_import_go_together(workspace):
    base = dict(name="x", dataset=workspace.config.dataset)
    with pytest.raises(ValueError, match="go together"):
        ExperimentConfig(**base, graph={"kind": "faiss_hnsw", "m": 16})
    with pytest.raises(ValueError, match="go together"):
        ExperimentConfig(**base, graph_import=INDEX)
    with pytest.raises(ValueError, match="give one"):
        ExperimentConfig(**base, graph={"kind": "faiss_hnsw"}, graph_import=INDEX,
                         graph_from="unit")
    cfg = _config(workspace)
    with pytest.raises(RuntimeError, match="never built"):
        from budget_beam.experiments.setup import GRAPH_KINDS
        GRAPH_KINDS["faiss_hnsw"][0](workspace.bundle.base)
    assert cfg.graph_spec == ("faiss_hnsw", {"m": 16, "ef_construction": 200})


def test_the_gist1m_config_changes_only_the_graph():
    default = yaml.safe_load(open("configs/gist1m.yaml"))
    cfg = yaml.safe_load(open("configs/gist1m_faissgraph.yaml"))
    # holdout names gist1m's holdout file (task O); never in records' config
    changed = {key for key in set(cfg) | set(default) - {"holdout"}
               if cfg.get(key) != default.get(key)}
    assert changed == {"name", "graph", "graph_import", "references"}
    assert default["holdout"] == {"name": "gist1m_official"} and "holdout" not in cfg
    assert cfg["graph"] == {"kind": "faiss_hnsw", "m": 16, "ef_construction": 200}
    assert cfg["graph_import"] == "gist1m/baselines/hnsw_M16_efC200.index"
    assert cfg["references"] == []


# ---- the counted step -------------------------------------------------------

def _authors_files(ws, results: Path, source_index: Path) -> None:
    """What the source's baselines step leaves: the export digest, the driver's
    saved plain runs and one method run, and committed-looking records."""
    faiss = faiss_module()
    index = faiss.read_index(str(source_index))
    picked = ws.half_b[: ws.config.timing["max_queries"]]
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    export = data_dir() / f"{ws.bundle.name}_fvecs"
    export.mkdir(parents=True, exist_ok=True)
    (export / DIGESTS).write_text(json.dumps({"digests": {"half_b": _digest(queries)}}))
    driver = data_dir() / SOURCE / "baselines" / "driver"
    plan, count = driver / "plan_1", driver / "official_count"
    plan.mkdir(parents=True, exist_ok=True)
    count.mkdir(parents=True, exist_ok=True)

    def run(ef):
        faiss.cvar.hnsw_stats.reset()
        index.hnsw.efSearch = ef
        ids, ndist = [], []
        for q in queries:  # their counter is per query
            faiss.cvar.hnsw_stats.reset()
            ids.append(index.search(q[None], 10)[1][0])
            ndist.append(faiss.cvar.hnsw_stats.ndis)
        ids = np.array(ids, np.int32)
        return ids, np.array(ndist, np.int32)[:, None]

    recall_by_ef, lines = {}, []
    for ef in CHECK_EFS:
        ids, ndist = run(ef)
        write_vecs(plan / f"plain_{ef}.ids.ivecs", ids)
        write_vecs(plan / f"plain_{ef}.ndist.ivecs", ndist)
        lines.append(f"plain_{ef} baseline {ef}")
        recall_by_ef[str(ef)] = float(tie_aware_recall(
            returned_distances(ids, queries, ws.bundle.base), kth).mean())
    (plan / "runs.txt").write_text("\n".join(lines) + "\n")
    folder = results / SOURCE / "baselines"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "setup.json").write_text(json.dumps(
        {"kind": "baselines_setup", "git_sha": "fake", "plain_ladder": {
            "recall_by_ef": recall_by_ef}}))
    for t in ws.config.curve_targets:
        (folder / f"plain_hnsw_{t}.json").write_text(json.dumps(
            {"kind": "baselines_plain", "target": t, "git_sha": "fake",
             "plain_bracket": {"efs": [40, 64]}, "dist_at_target": 1000.0}))
        ids, ndist = run(64)
        write_vecs(count / f"darth_{t}.ids.ivecs", ids)
        write_vecs(count / f"darth_{t}.ndist.ivecs", ndist)
        recall = tie_aware_recall(returned_distances(ids, queries, ws.bundle.base), kth)
        (folder / f"darth_{t}.json").write_text(json.dumps(
            {"kind": "baselines", "row": "darth", "method": "darth", "efSearch": 500,
             "target": t, "recall_mean": float(recall.mean()),
             "dist_mean": float(ndist.mean()), "plain_dist_mean": float(ndist.mean()),
             "git_sha": "fake"}))
        (folder / f"darth_ef1024_{t}.json").write_text(json.dumps(
            {"kind": "baselines", "row": "darth_ef1024", "method": "darth", "target": t,
             "ran": False, "refused": "memory", "git_sha": "fake"}))


def _unit(ws, monkeypatch):
    monkeypatch.setattr(ws.config, "curve_targets", UNIT_TARGETS["hnsw"])
    return ws


def test_counted_on_the_imported_graph(faiss_ws, source_index, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = _unit(faiss_ws, monkeypatch)
    _authors_files(ws, tmp_path / "results", source_index)
    out = run_counted(ws, UNIT_BRACKET)
    assert estimates_outside(out) == []
    labelled = [r for r in out if "label" in r]
    assert labelled and all(r["label"] == LABEL_IMPORTED and r["timed"] is False
                            for r in labelled)
    check = next(r for r in out if r["kind"] == "counted_import_check")
    # the committed brackets' efSearch values; 500 and 1024 have no saved run here
    assert [r["ef"] for r in check["per_ef"]] == [40, 64]
    assert check["efs_missing"] == [500, 1024]
    for r in check["per_ef"]:
        assert r["matches_committed"] and r["ids_identical_share"] >= 0.98
        assert r["dist_diff_min"] > 0  # their stock counter leaves out the descent
    assert check["dist_within_tolerance"] is False  # said so, not dropped
    targets = ws.config.curve_targets
    at = [r for r in out if r["kind"] == "counted"]
    assert {(r["target"], r["policy"]) for r in at} == {
        (t, p) for t in targets for p in ws.config.policies}
    pairs = [r for r in out if r["kind"] == "counted_vs"]
    assert {(r["target"], r["pair"], r["cost"]) for r in pairs} == {
        (t, p, c) for t in targets for p in PAIRS for c in ("ndist", "nexp")}
    for r in pairs:
        assert r["ratio"] is not None
    authors = [r for r in out if r["kind"] == "counted_vs_authors"]
    assert {(r["row"], r["ran"]) for r in authors} == {("darth", True), ("darth_ef1024", False)}
    for r in authors:
        if r["ran"]:
            assert r["files_reproduce_committed"]
            assert r["their_dist_over_budget_beam"] is not None
    folder = tmp_path / "results" / ws.config.name / "counted"
    assert (folder / "import_check.json").exists()
    assert len(list(folder.glob("curve_*.json"))) == len(ws.config.policies)
    table = cli.format_table("counted", out)
    assert "ids_identical_share" in table and "their_dist_over_budget_beam" in table
    assert check["imported_from"] == SOURCE and f"\n{SOURCE} " in table


def test_counted_on_our_own_graph(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = _unit(workspace, monkeypatch)
    out = run_counted(ws, UNIT_BRACKET)
    assert estimates_outside(out) == []
    assert {r["label"] for r in out} == {LABEL}
    kinds = {r["kind"] for r in out}
    assert "counted_import_check" not in kinds and "counted_vs_authors" not in kinds
    assert all(r["on_source_graph"] is None for r in out if r["kind"] == "counted")
