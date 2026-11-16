"""Task E8: the ablate rows keep one decision path and the step reads half A only."""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.config import DEFAULT_GRID, SearchConfig, data_dir
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_floor as F
from budget_beam.experiments import ablate_grids as G
from budget_beam.experiments import ablate_rows as R
from budget_beam.experiments import variants as V
from budget_beam.model.train import gain_table, train_gain
from budget_beam.policies import BudgetBeam
from conftest import estimates_outside

FEATS = list(_core.feature_names())


def test_feature_groups_cover_every_feature_once(monkeypatch):
    cols = R.feature_groups()
    assert sorted(c for idx in cols.values() for c in idx) == list(range(len(FEATS)))
    assert len(FEATS) == 21
    monkeypatch.setitem(R.GROUPS, "frontier", ("frontier_close",))
    with pytest.raises(ValueError, match="worst_over_dk"):
        R.feature_groups()


def test_ablated_feats(workspace):
    feats = workspace.train.feats[:30]
    cols = R.feature_groups()
    for group in ("distance", "change", "frontier", "progress"):
        out = R.ablated_feats(feats, f"no_{group}")
        assert np.all(out[:, :, cols[group]] == 0)
        rest = [c for c in range(len(FEATS)) if c not in cols[group]]
        assert np.array_equal(out[:, :, rest], feats[:, :, rest])
    only = R.ablated_feats(feats, "only_progress")
    assert np.array_equal(only[:, :, cols["progress"]], feats[:, :, cols["progress"]])
    assert np.count_nonzero(only) == np.count_nonzero(feats[:, :, cols["progress"]])
    frozen = R.ablated_feats(feats, "frozen_first")
    live = cols["progress"]
    held = [c for c in range(len(FEATS)) if c not in live]
    assert np.array_equal(frozen[:, :, live], feats[:, :, live])
    assert np.array_equal(frozen[:, :, held], np.broadcast_to(feats[:, :1, held],
                                                              frozen[:, :, held].shape))
    assert not np.array_equal(frozen, feats)
    assert np.array_equal(workspace.train.feats[:30], feats)  # the input is not changed


def test_grids_and_limits(workspace):
    fine, horizons = G.grids(DEFAULT_GRID)["fine"]
    assert len(fine) == 37 and set(DEFAULT_GRID) <= set(fine) and horizons == (2, 4, 8, 16)
    assert fine[:4] == (16, 18, 20, 22) and fine[-2:] == (887, 1024)
    assert G.grids(DEFAULT_GRID)["coarse"] == (G.COARSE, (1, 2, 4))
    traces = workspace.test.subset(workspace.half_a)
    G.check_search(workspace.config.search, traces, 1024)
    with pytest.raises(ValueError, match="horizons"):
        G.check_search(SearchConfig(10, DEFAULT_GRID, (1, 2, 19)), traces, 1024)
    with pytest.raises(ValueError, match="grid"):
        G.check_search(SearchConfig(10, DEFAULT_GRID[:-1] + (2048,), (1, 2)), traces, 1024)
    with pytest.raises(ValueError, match="stages"):
        G.check_search(SearchConfig(10, G.COARSE, (1, 2)), traces, 1024)


def test_seed_zero_and_the_full_training_set_give_the_cached_models(workspace):
    cfg = workspace.config
    forest, mult, _ = train_gain(R.train_part(workspace.train, None), cfg.search, table_seed=0,
                                 **R.gbdt_params(workspace, R.Ablation("x", "", "")))
    x = gain_table(workspace.train, cfg.horizons, mult)[0][:400]
    assert np.array_equal(forest.predict(x), workspace.models.gain.predict(x))
    need = R.need_model(workspace, workspace.train, cfg.grid, {})
    f0 = workspace.train.feats[:, 0]
    assert np.array_equal(need.predict(f0), workspace.models.need.predict(f0))
    assert R.same_forest(need, workspace.models.need)
    seeded, _, _ = train_gain(workspace.train, cfg.search, table_seed=1, seed=1)
    assert not R.same_forest(seeded, workspace.models.gain)  # the table subsample moved
    ctx = R.Context(workspace, workspace.test.subset(workspace.half_a))
    for a in R.ablations():
        if a.name in ("seed1", "one_shot_seed1"):
            facts = R.build_row(ctx, a).facts
            assert facts["gbdt_backend"] == R.backend(workspace)
            assert isinstance(facts["same_forest_as_seed0"], bool)


def test_training_sizes_are_nested_prefixes_of_one_permutation(workspace):
    small, large = (R.train_part(workspace.train, n) for n in (300, 600))
    assert np.array_equal(large.feats[:300], small.feats)
    perm = np.random.default_rng(0).permutation(len(workspace.train))
    assert np.array_equal(small.feats, workspace.train.feats[perm[:300]])
    with pytest.raises(ValueError):
        R.train_part(workspace.train, len(workspace.train) + 1)


def test_floor_zero_is_v1_and_its_model_calls_add_one_recall_call_per_stop(workspace):
    traces = workspace.test.subset(workspace.half_a)
    ctx = R.Context(workspace, traces)
    row = R.build_row(ctx, R.Ablation("f0", "recall_floor", "", kind="floor", floor=0.0))
    v1 = BudgetBeam(workspace.config.search, workspace.models)
    knobs = v1.ladder_knobs()
    n_stages = traces.recall.shape[1]
    for i in (0, 200, 600, 900, len(knobs) - 1):
        stops = v1.stops(traces, knobs[i])
        rows = np.arange(len(traces))
        assert np.array_equal(row.curve.recall[i], traces.recall[rows, stops])
        gain = _core.scores(v1.build(1.0), traces.feats, traces.work)
        ratios = F.horizon_ratios(v1, traces)
        calls = F.floor_calls(ratios, gain, stops, knobs[i])
        live = _core.model_calls(v1.build(knobs[i]), traces.feats, traces.work)
        assert np.array_equal(calls - (stops < n_stages - 1), live)


def test_floor_stops_only_where_v1_stops_and_recall_is_predicted_high(workspace):
    traces = workspace.test.subset(workspace.half_a)
    ctx = R.Context(workspace, traces)
    row = R.build_row(ctx, R.Ablation("f9", "recall_floor", "", kind="floor", floor=0.9))
    v1 = BudgetBeam(workspace.config.search, workspace.models)
    gain = _core.scores(v1.build(1.0), traces.feats, traces.work)
    pred = _core.scores(_core.RecallTargetPolicy(workspace.models.recall.core, 1.0),
                        traces.feats, traces.work)
    knob = v1.ladder_knobs()[400]
    stops = F._first_true((gain < np.float32(knob)) & (pred >= np.float32(0.9)))
    rows = np.arange(len(traces))
    assert np.array_equal(row.curve.recall[400], traces.recall[rows, stops])
    early = stops < traces.recall.shape[1] - 1
    assert np.all(pred[rows[early], stops[early]] >= np.float32(0.9))
    assert np.all(stops >= v1.stops(traces, knob))


def _strip(r):
    return json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},
                      sort_keys=True, default=float)


def test_ablate_step_reads_half_a_only_and_reproduces_the_variants_rows(
        workspace, tmp_path, monkeypatch):
    """v1 and one_shot equal the variants step's records; poisoning every half-B row
    changes no record; no default cache is written."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(V, "N_BOOT", 200)
    monkeypatch.setattr(V, "ROWS", ("v1", "one_shot"))
    monkeypatch.setattr(R, "TRAIN_SIZES", (500,))
    monkeypatch.setattr(R, "SEEDS", (1,))
    V.run_variants(workspace)
    names = ("v1", "one_shot", "h12", "no_change", "frozen_first", "n500", "one_shot_n500",
             "m10x7", "coarse", "floor70", "seed1", "one_shot_cap256", "one_shot_seed1",
             "one_shot_cap256_seed1")
    folder = data_dir() / workspace.config.name
    before = {p for p in folder.rglob("*") if "ablate" not in p.parts}
    stamps = {p: p.stat().st_mtime_ns for p in before if p.is_file()}
    clean = AB.run_ablate(workspace, names)
    after = {p for p in folder.rglob("*") if "ablate" not in p.parts}
    assert after == before and all(p.stat().st_mtime_ns == t for p, t in stamps.items())
    assert (folder / "ablate" / "traces_coarse_half_a.npz").exists()
    assert not list((folder / "ablate").glob("*half_b*"))

    check = [r for r in clean if r["kind"] == "ablation_check"][0]
    assert check["equal"] and check["n_compared"] == 2 * len(V.TARGETS)
    test = workspace.test
    poisoned = dataclasses.replace(test, recall=test.recall.copy(), feats=test.feats.copy(),
                                   list_recall=test.list_recall.copy())
    poisoned.recall[workspace.half_b] = np.nan
    poisoned.feats[workspace.half_b] = np.nan
    poisoned.list_recall[workspace.half_b] = np.nan
    again = AB.run_ablate(dataclasses.replace(workspace, test=poisoned), names)
    assert [_strip(r) for r in clean] == [_strip(r) for r in again]

    rows = [r for r in clean if r["kind"] == "ablation"]
    targets = workspace.config.curve_targets
    assert len(targets) == 6 and len(rows) == len(names) * 6
    assert [r["row"] for r in rows[:12]] == ["v1"] * 6 + ["one_shot"] * 6
    spread = [r for r in clean if r["kind"] == "ablation_seed_spread"]
    assert [r["target"] for r in spread] == list(targets)
    for r in rows:
        assert r["query_set"] == "half_a" and not estimates_outside(r), r["row"]
        assert (r["dist_at_target"] is not None) == r["target_in_range"]
        if r["row"] == "v1" and r["reachable"]:
            assert np.isclose(r["vs_v1"][0], 1.0)
        if r["row"] == "n500":
            assert "vs_one_shot_same_n" in r and r["fit_queries"] == 500
        if r["row"] == "coarse":
            assert r["oracle_grid"] == "coarse" and "oracle_share_default_grid" in r
        if r["row"] in ("v1", "one_shot"):
            assert "pareto_half_b_dist_speedup" in r
    out = workspace.config.results_dir / "ablate"
    assert (out / "floor70" / "0.95.json").exists() and (out / "seed_spread" / "0.9.json").exists()
    repo = Path(__file__).resolve().parents[1]
    table = subprocess.run([sys.executable, str(repo / "scripts" / "ablate_table.py"),
                            workspace.config.name], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": str(repo / "python")})
    assert table.returncode == 0, table.stderr
    assert "floor70" in table.stdout and "one_shot_cap256_seed1" in table.stdout
    assert "ablate: v1 and one_shot against the variants step's records" in table.stdout
    v1 = {r["target"]: r for r in rows if r["row"] == "v1"}
    for target in V.TARGETS:
        theirs = json.loads((workspace.config.results_dir / "variants" / "v1" /
                             f"{target}.json").read_text())
        assert all(AB._same(v1[target][f], theirs[f]) for f in AB.SHARED)


def test_variants_check_fails_on_a_difference(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = workspace.config.results_dir / "variants" / "v1" / "0.95.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"dist_at_target": 1.0}))
    with pytest.raises(ValueError, match="differs"):
        AB.variants_check(workspace, {("v1", 0.95): {"dist_at_target": 2.0}})
