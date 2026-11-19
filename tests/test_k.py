"""Task K (DECISIONS 54): the pipeline at k = 1 and k = 100.

Ground truth at the config's k, a graph borrowed read-only from the k = 10
experiment (`graph_from`), the guards that refuse a k and a ground truth that
disagree, and every step at both k on synthetic data.
"""
import dataclasses
import json
import shutil

import numpy as np
import pytest

from budget_beam import _core, cli
from budget_beam.config import DEFAULT_GRID, MAX_K, SearchConfig, data_dir
from budget_beam.data import Bundle
from budget_beam.data import truth
from budget_beam.evaluate import BRACKET_MAX
from budget_beam.experiments import graph_source
from budget_beam.experiments.baselines import run_baselines
from budget_beam.experiments.cost import run_cost
from budget_beam.experiments.disk import run_disk
from budget_beam.experiments.ladders import bracket_fields, plan_ladders, reference_ladder
from budget_beam.experiments.offline import run_offline
from budget_beam.experiments.pareto import run_pareto
from budget_beam.experiments.setup import ExperimentConfig, open_workspace
from budget_beam.experiments.timed import run_timed
from budget_beam.records import resolved
from budget_beam.ssd import RECORD
from conftest import K100_GRID, WORKSPACES, estimates_outside, k_workspace

FEATURES = {name: i for i, name in enumerate(_core.feature_names())}


def _snapshot(folder):
    """Every file under `folder` with its size and modification time."""
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


# ---- ground truth at the config's k ---------------------------------------

def test_at_the_bundle_k_the_workspace_arrays_are_the_bundle_s(workspace):
    saved = Bundle.load(data_dir(), workspace.bundle.name)
    assert truth.at_k(saved, 10) is saved
    for key in ("gt_train", "gt_test", "kth_train", "kth_test", "base", "train", "test"):
        assert np.array_equal(getattr(workspace.bundle, key), getattr(saved, key)), key
    assert workspace.bundle.meta == saved.meta and "ground_truth" not in workspace.bundle.meta
    assert not truth.cache_path(saved, 10).exists()


def test_ground_truth_at_k1_is_the_first_column_of_the_bundle_s(workspace):
    bundle = workspace.bundle
    one = truth.at_k(bundle, 1)
    assert one.gt_test.shape == (len(bundle.test), 1) and one.meta["k"] == 1
    assert np.array_equal(one.gt_train[:, 0], bundle.gt_train[:, 0])
    assert np.array_equal(one.gt_test[:, 0], bundle.gt_test[:, 0])
    nearest = ((bundle.base[bundle.gt_test[:, 0]] - bundle.test) ** 2).sum(1)
    assert np.allclose(one.kth_test, nearest, rtol=1e-5)
    assert np.all(one.kth_test <= bundle.kth_test)
    # the bundle itself is untouched
    assert bundle.gt_test.shape[1] == 10 and bundle.meta["k"] == 10


def test_ground_truth_at_k100_extends_the_bundle_s(workspace):
    bundle, hundred = workspace.bundle, truth.at_k(workspace.bundle, 100)
    assert hundred.gt_test.shape == (len(bundle.test), 100)
    assert np.array_equal(hundred.gt_test[:, :10], bundle.gt_test)
    assert np.all(hundred.kth_test >= bundle.kth_test)


def test_ground_truth_is_cached_with_the_bundle_digest(workspace, monkeypatch):
    bundle = workspace.bundle
    first = truth.at_k(bundle, 3)
    path = truth.cache_path(bundle, 3)
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
    assert meta == {"bundle": bundle.name, "bundle_digest": truth.bundle_digest(bundle),
                    "k": 3, "bundle_k": 10}
    monkeypatch.setattr(truth, "exact_topk", lambda *a: pytest.fail("computed again"))
    again = truth.at_k(bundle, 3)
    assert np.array_equal(again.kth_test, first.kth_test)
    # a changed bundle does not meet the old cache
    other = dataclasses.replace(bundle, test=bundle.test + np.float32(1e-3))
    with pytest.raises(ValueError, match="holds ground truth for"):
        truth.at_k(other, 3)


def test_a_k_and_ground_truth_that_disagree_are_refused(workspace):
    bundle = workspace.bundle
    with pytest.raises(ValueError, match="k = 10, the experiment runs at k = 1"):
        truth.require_k(bundle, 1)
    with pytest.raises(ValueError, match="does not agree with itself"):
        truth.bundle_k(dataclasses.replace(bundle, meta={**bundle.meta, "k": 1}))
    with pytest.raises(ValueError, match="does not agree with itself"):
        truth.bundle_k(dataclasses.replace(bundle, kth_test=bundle.kth_test[:-1]))
    cfg = dataclasses.replace(workspace.config, k=1)
    with pytest.raises(ValueError, match="experiment runs at k = 1"):
        dataclasses.replace(workspace, config=cfg)


def test_cached_traces_at_another_k_are_refused(workspace, tmp_path):
    with pytest.raises(ValueError, match="holds traces at k = 10"):
        graph_source.check_cached_traces(workspace.test, SearchConfig(k=1), tmp_path)
    with pytest.raises(ValueError, match="over 19 checkpoints"):
        graph_source.check_cached_traces(workspace.test, SearchConfig(grid=(16, 32)), tmp_path)


def test_k_and_grid_are_checked_against_the_core():
    assert MAX_K == _core.MAX_K
    for bad in (dict(k=0), dict(k=MAX_K + 1), dict(k=100), dict(grid=(16, 16, 32))):
        with pytest.raises(ValueError):
            SearchConfig(**bad)
    with pytest.raises(ValueError, match="below k = 100"):
        ExperimentConfig(name="x", dataset={"name": "x", "source": "synthetic"}, k=100)
    assert SearchConfig(k=100, grid=K100_GRID).fixed_efs[0] == 100


def test_the_core_refuses_k_beyond_its_arrays_and_lists_below_k(workspace):
    core, q = workspace.graph.core, workspace.bundle.test[:3]
    with pytest.raises(ValueError, match="k must be between"):
        _core.search(core, q, [256], None, MAX_K + 1, 1)
    with pytest.raises(ValueError, match="k must be between"):
        _core.TimedSearch(core, 0, 64)
    with pytest.raises(ValueError, match="at least k"):
        _core.trace(core, q, [8, 16], 10, 1)
    with pytest.raises(ValueError, match="at least k"):
        _core.TimedSearch(core, 10, 64).run_pass(q, [5], None)


# ---- graph_from ------------------------------------------------------------

@pytest.mark.parametrize("kind", list(WORKSPACES))
def test_graph_from_reads_the_source_graph_and_never_writes_there(request, kind):
    source = request.getfixturevalue(WORKSPACES[kind])
    folder = data_dir() / source.config.name
    source.references()  # the source's own reference files exist before the k runs read them
    before = _snapshot(folder)
    for k in (1, 100):
        ws = k_workspace(request, kind, k)
        assert ws.config.graph_from == source.config.name
        assert np.array_equal(ws.graph.adj, source.graph.adj)
        assert ws.graph.entry == source.graph.entry
        assert [r.name for r in ws.references()] == [r.name for r in source.references()]
        own = data_dir() / ws.config.name
        assert (own / "traces_test.npz").exists() and not (own / "graph.npz").exists()
        assert ws.test.ids.shape[2] == k and ws.train.ids.shape[2] == k
    assert _snapshot(folder) == before


def test_graph_from_refuses_a_missing_or_foreign_source(workspace, nsg_workspace):
    cfg = workspace.config
    with pytest.raises(FileNotFoundError, match="never built"):
        open_workspace(dataclasses.replace(cfg, name="unit_k1_none", k=1, graph_from="none"))
    with pytest.raises(ValueError, match="other settings"):
        open_workspace(dataclasses.replace(cfg, name="unit_k1_m8", k=1, graph_from="unit",
                                           graph={"m": 8, "ef_construction": 200}))
    # another bundle's vectors (same size) on the HNSW graph
    with pytest.raises(ValueError, match="other vectors or queries"):
        open_workspace(dataclasses.replace(nsg_workspace.config, name="unit_nsg_on_hnsw",
                                           k=1, graph=cfg.graph, graph_from="unit"))
    with pytest.raises(ValueError, match="names the experiment itself"):
        dataclasses.replace(cfg, graph_from=cfg.name)


def test_graph_from_refuses_a_missing_reference_rather_than_building_it(workspace):
    src = data_dir() / workspace.config.name
    copy = data_dir() / "unit_copy_no_faiss"
    copy.mkdir(exist_ok=True)
    for name in ("graph.npz", "graph.json", "hnswlib.bin", "traces_test.npz"):
        shutil.copy(src / name, copy / name)
    ws = open_workspace(dataclasses.replace(workspace.config, name="unit_copy_k1", k=1,
                                            graph_from=copy.name))
    with pytest.raises(FileNotFoundError, match="never built here"):
        ws.references()
    assert not (copy / "faiss_hnsw.index").exists()


def test_records_leave_graph_from_out_while_unset(workspace, request):
    assert "graph_from" not in resolved(workspace.config)
    assert resolved(k_workspace(request, "hnsw", 1).config)["graph_from"] == "unit"


def test_configs_change_only_name_k_graph_from_and_the_k100_grid():
    import yaml
    for base in ("msmarco1m", "gist1m"):
        default = yaml.safe_load(open(f"configs/{base}.yaml"))
        for k in (1, 100):
            cfg = yaml.safe_load(open(f"configs/{base}_k{k}.yaml"))
            # holdout names a k = 10 file for the holdout step only (DECISIONS 66), never
            # in records' config; the k experiments read none
            assert "holdout" not in cfg
            changed = {key for key in (set(cfg) | set(default)) - {"holdout"}
                       if cfg.get(key) != default.get(key)}
            expected = {"name", "k", "graph_from"} | ({"grid"} if k == 100 else set())
            assert changed == expected, (base, k, changed)
            assert cfg["name"] == f"{base}_k{k}" and cfg["k"] == k and cfg["graph_from"] == base
            if k == 100:
                assert tuple(cfg["grid"]) == K100_GRID
                assert K100_GRID == (100,) + tuple(L for L in DEFAULT_GRID if L > 100)


# ---- the pipeline at both k ------------------------------------------------

@pytest.mark.parametrize("kind", list(WORKSPACES))
def test_features_are_finite_and_k1_ratios_degenerate_as_expected(request, kind):
    for k in (1, 100):
        ws = k_workspace(request, kind, k)
        for traces in (ws.train, ws.test):
            assert np.isfinite(traces.feats).all()
            assert np.isfinite(_core.scale_free_features(traces.feats)).all()
    f = k_workspace(request, kind, 1).train.feats
    d1, dk = f[..., FEATURES["d1"]], f[..., FEATURES["dk"]]
    assert np.array_equal(d1, dk) and np.array_equal(f[..., FEATURES["d_mid"]], d1)
    assert not f[..., FEATURES["dk_minus_d1"]].any()
    assert np.array_equal(f[..., FEATURES["dk_drop"]], f[..., FEATURES["d1_drop"]])
    ratio = f[..., FEATURES["dk_over_d1"]]
    assert np.allclose(ratio[d1 > 1e-6], 1.0)


@pytest.mark.parametrize("kind", list(WORKSPACES))
@pytest.mark.parametrize("k", [1, 100])
def test_no_list_size_starts_below_k(request, kind, k):
    ws = k_workspace(request, kind, k)
    specs = ws.specs()
    assert specs["fixed"].knobs()[0] == k and specs["fixed"].ladder_knobs()[0] == k
    assert specs["one_shot"]._lists.min() >= k and specs["one_shot_staged"]._lists.min() >= k
    assert ws.config.grid[0] >= k
    picked = ws.half_b[:100]
    for ref in ws.references():
        efs, _, _ = reference_ladder(ref, ws.bundle.test[picked], ws.bundle.kth_test[picked],
                                     (0.95,), ws.config.search.fixed_efs, k)
        assert min(efs) >= k


def test_bracket_check_reports_knob_limits_at_small_list_sizes(request, monkeypatch):
    """At k = 1 one integer ef moves recall by many points at small ef: a target
    there is a knob limit for fixed ef and the references, and out of range for
    the staged rules, not a failed bracket."""
    ws = k_workspace(request, "hnsw", 1)
    picked = ws.half_b[: ws.config.timing["max_queries"]]
    ef1, ef2 = ws.test.list_recall[picked][:, 1:3].mean(0)
    target = float((ef1 + ef2) / 2)
    assert ef2 - ef1 > 2 * BRACKET_MAX
    monkeypatch.setattr(ws.config, "curve_targets", (target,))
    plan = plan_ladders(ws, with_references=True)  # the real guard; must not raise
    fixed = bracket_fields(plan.candidates["fixed"], target)
    assert fixed["target_in_range"] and fixed["bracket_knob_limit"]
    for ref in ws.references():
        assert bracket_fields(plan.candidates[ref.name], target)["bracket_knob_limit"]
    for name in ("budget_beam", "recall_target", "patience", "one_shot_staged", "one_shot"):
        assert not bracket_fields(plan.candidates[name], target)["target_in_range"]


def _step_targets(ws):
    """Targets on these tiny graphs: one in range for every curve and one below all."""
    b = ws.test.subset(ws.half_b[: ws.config.timing["max_queries"]])
    top = float(b.recall.mean(0)[-1])
    return (0.5, round(min(0.995, (float(b.recall.mean(0)[0]) + top) / 2), 4))


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("k", [1, 100])
def test_every_step_runs_at_k_without_dividing_by_zero(request, k, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = k_workspace(request, "hnsw", k)
    targets = _step_targets(ws)
    monkeypatch.setattr(ws.config, "targets", targets[1:])
    monkeypatch.setattr(ws.config, "curve_targets", targets)
    RECORD.parent.mkdir(parents=True)
    RECORD.write_text(json.dumps({"t_read_ms_mean": 0.08, "cache_bypassed": True}))
    offline = run_offline(ws)
    timed = run_timed(ws)
    pareto = run_pareto(ws, bracket_max=1.0)  # the guard itself is tested above
    disk = run_disk(ws, bracket_max=1.0)
    cost = run_cost(ws)
    for records in (offline, timed, pareto, disk, cost):
        assert estimates_outside(records) == []
    written = [json.loads(p.read_text()) for p in ws.config.results_dir.rglob("*.json")]
    assert written and all(r["config"]["k"] == k for r in written)
    assert all(r["config"]["graph_from"] == "unit" for r in written)
    assert all(r["live_matches_replay"] for r in timed if "live_matches_replay" in r)
    assert all(r["live_matches_replay"] for r in pareto
               if r.get("kind") == "pareto" and r["policy"] in ws.config.policies)
    method = json.loads((ws.config.results_dir / "cost" / "method.json").read_text())
    assert method["reproduces_cache"] and all(method["reproduces_cache"].values())
    if k == 1:  # per-query recall is 0 or 1
        n = len(ws.half_b[: ws.config.timing["max_queries"]])
        rows = [r for r in offline + timed if "below_80" in r and "recall_mean" in r]
        assert rows
        for r in rows:
            assert np.isclose(r["below_80"], 1 - r["recall_mean"])
            # NumPy's linear percentile lies between 0 and 1 only where the 5th
            # percentile falls on the step from the failed queries to the rest
            if "recall_p5" in r and r["recall_p5"] not in (0.0, 1.0):
                assert abs(r["below_80"] - 0.05) <= 2 / n
        for r in pareto:
            if r.get("kind") == "pareto" and r.get("below_80_at_target") is not None:
                assert np.isclose(r["below_80_at_target"], 1 - r["target"])
    table = cli.format_table("pareto", pareto, k)
    assert (cli.TAIL_AT_K1 in table) == (k == 1)
    assert cli.TAIL_AT_K1 not in cli.format_table("offline", offline, k)
    tails = [json.loads(p.read_text())
             for p in (ws.config.results_dir / "pareto").glob("tail_*.json")]
    assert (cli.TAIL_AT_K1 in cli.format_table("pareto", tails)) == (k == 1)  # from JSON


# ---- the authors' code -----------------------------------------------------

@pytest.mark.parametrize("k", [1, 100])
def test_baselines_refuse_k_other_than_10(k, monkeypatch, capsys):
    cfg = ExperimentConfig(name="x", dataset={"name": "x", "source": "synthetic"}, k=k,
                           grid=K100_GRID if k == 100 else DEFAULT_GRID)
    with pytest.raises(ValueError, match="k = 10 only"):
        run_baselines(dataclasses.make_dataclass("W", ["config"])(cfg))
    monkeypatch.setattr(cli, "load_config", lambda path: cfg)
    monkeypatch.setattr(cli, "open_bundle_workspace", lambda c: pytest.fail("opened"))
    monkeypatch.setattr("sys.argv", ["cli", "unused.yaml", "--steps", "baselines"])
    with pytest.raises(SystemExit):
        cli.main()
    assert "k = 10 only" in capsys.readouterr().err
