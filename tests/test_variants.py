"""Task V2a: the variants keep one decision path and read half A only."""
import dataclasses
import json

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.config import DEFAULT_GRID
from budget_beam.experiments import variants as V
from budget_beam.model import FlatForest, Models
from budget_beam.model.isotonic import fit_stage_maps, holdout_split
from budget_beam.model.train import gain_table, train_gain
from budget_beam.policies import BudgetBeam
from conftest import estimates_outside

FEATS = list(_core.feature_names())
SCALED = ("d1", "dk", "dk_minus_d1", "d_mid", "first_min")


def _stump(n_inputs: int) -> FlatForest:
    """One split on input 1 at 0.5, leaves 0.1 and 0.4."""
    return FlatForest(np.array([1, -1, -1], np.int32), np.array([0.5, 0, 0]),
                      np.array([1, -1, -1], np.int32), np.array([2, -1, -1], np.int32),
                      np.array([0.0, 0.1, 0.4]), np.ones(3, np.uint8), np.array([0], np.int32))


def test_forest_map_is_np_interp_of_the_raw_sum_per_checkpoint():
    rng = np.random.default_rng(0)
    n = 4000
    x = np.zeros((n, 3), np.float32)
    x[:, 0] = rng.integers(0, 3, n)            # checkpoint
    x[:, 1] = rng.random(n)
    x[:, 2] = rng.random(n)
    forest = _stump(3)
    raw = forest.predict_raw(x)
    assert np.array_equal(forest.predict(x), raw)  # no map: unchanged
    y = (raw * (1 + x[:, 0]) * 0.5 + rng.normal(0, 0.01, n)).clip(0)
    mapped = fit_stage_maps(forest, x, y, x[:, 0].astype(int), 3)
    out = mapped.predict(x)
    for s in range(3):
        a, b = mapped.map_start[s], mapped.map_start[s + 1]
        pick = x[:, 0] == s
        want = np.interp(raw[pick], mapped.map_x[a:b], mapped.map_y[a:b])
        assert np.allclose(out[pick], want, rtol=0, atol=1e-12)
        assert np.isclose(out[pick].mean(), y[pick].mean())  # isotonic keeps the mean
    # a stage past the last map uses the last map
    late = x[:5].copy()
    late[:, 0] = 7
    last = late.copy()
    last[:, 0] = 2
    assert np.array_equal(mapped.predict(late), mapped.predict(last))


def test_models_saved_before_the_map_load_without_one(workspace, tmp_path):
    path = tmp_path / "old.npz"
    workspace.models.save(path)
    with np.load(path) as z:
        old = {k: z[k] for k in z.files if "map_" not in k and k != "gain_scale_free"}
    np.savez(path, **old)
    loaded = Models.load(path)
    assert loaded.gain.map_input == -1 and loaded.gain_scale_free is False
    x = np.random.default_rng(0).random((50, len(FEATS) + 2)).astype(np.float32)
    assert np.array_equal(loaded.gain.predict(x), workspace.models.gain.predict(x))


def test_scale_free_divides_the_distance_features_by_first_mean(workspace):
    feats = workspace.train.feats[:40]
    out = _core.scale_free_features(feats)
    scale = feats[..., FEATS.index("first_mean")]
    for i, name in enumerate(FEATS):
        want = feats[..., i] / scale if name in SCALED else feats[..., i]
        assert np.array_equal(out[..., i], want.astype(np.float32)), name


def test_holdout_split_is_disjoint_and_complete():
    fit, held = holdout_split(1000, 0.2)
    assert len(held) == 200 and len(np.intersect1d(fit, held)) == 0
    assert np.array_equal(np.sort(np.r_[fit, held]), np.arange(1000))


def test_calibrated_gain_model_is_fitted_on_held_out_training_queries_only(workspace):
    cfg = workspace.config.search
    forest, mult, facts = train_gain(workspace.train, cfg, holdout=0.2, calibrate=True)
    control, control_mult, _ = train_gain(workspace.train, cfg, holdout=0.2)
    assert np.array_equal(mult, control_mult)  # same fit part, same forest
    assert np.array_equal(forest.value, control.value)
    _, held = holdout_split(len(workspace.train), 0.2)
    assert facts["held_out_queries"] == len(held)
    hx, hy, stage = gain_table(workspace.train.subset(held), cfg.horizons, mult, subsample=1.0,
                               with_stage=True)
    again = fit_stage_maps(control, hx, hy, stage, cfg.n_stages - 1)
    assert np.array_equal(again.map_x, forest.map_x) and np.array_equal(again.map_y, forest.map_y)
    pred = forest.predict(hx)
    for s in range(cfg.n_stages - 1):
        assert np.isclose(pred[stage == s].mean(), hy[stage == s].mean(), atol=1e-9)


def test_default_gain_training_is_unchanged(workspace):
    forest, mult, _ = train_gain(workspace.train, workspace.config.search)
    x = gain_table(workspace.train, workspace.config.horizons, mult)[0][:500]
    assert np.array_equal(forest.predict(x), workspace.models.gain.predict(x))
    assert np.array_equal(mult, workspace.models.work_mult)


def test_grid10_and_end_horizon():
    grid = V.grid10(10, DEFAULT_GRID)
    assert grid[:12] == (10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32)
    assert grid[12:] == tuple(g for g in DEFAULT_GRID if g > 32) and len(grid) == 27
    assert V.Variant.parse("e1+e4") == V.Variant("e1+e4", end_horizon=True, grid10=True)
    assert V.Variant.parse("e4").needs_retrace and not V.Variant.parse("e1+e2+e3+e5").needs_retrace


@pytest.mark.parametrize("name", ["e1", "e2", "e3", "e5", "e1+e2+e3", "e4", "e1+e3+e4"])
def test_variant_live_loop_matches_replay(workspace, name):
    """Each variant's C++ policy stops in the live loop where the offline replay says."""
    v = V.Variant.parse(name)
    search = V.search_config(workspace, v)
    if v.grid10:
        train, traces = V.grid10_traces(workspace)
        queries = workspace.bundle.test[workspace.half_a]
    else:
        train, traces, queries = workspace.train, workspace.test, workspace.bundle.test
    models, _ = V.variant_models(workspace, v, train, search)
    spec = BudgetBeam(search, models)
    assert search.horizons[-1] == (search.n_stages - 1 if v.end_horizon else 8)
    for knob in spec.knobs()[[60, 150, 240]]:
        live = _core.search(workspace.graph.core, queries, spec.schedule(knob),
                            spec.build(knob), workspace.config.k, 2)
        stops = spec.stops(traces, knob)
        assert np.array_equal(live["stop_stage"], stops)
        assert np.array_equal(live["ids"], traces.ids[np.arange(len(traces)), stops])
        assert np.array_equal(_core.replay(spec.build(knob), traces.feats, traces.work), stops)


def test_variants_step_reads_half_a_only(workspace, tmp_path, monkeypatch):
    """Poisoning every half-B row of the test traces changes no record."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(V, "N_BOOT", 200)
    names = ("v1", "e1", "e2", "e2_control", "e4", "one_shot", "one_shot_e4", "e1+e3+e5")
    monkeypatch.setattr(V, "ROWS", names)
    clean = V.run_variants(workspace)
    checks = [r for r in clean if r["kind"] == "variant_check"]
    assert {r["check"] for r in checks} == {"scale_spread", "e2_calibration"}
    test = workspace.test
    poisoned = dataclasses.replace(
        test, recall=test.recall.copy(), feats=test.feats.copy(),
        list_recall=test.list_recall.copy())
    poisoned.recall[workspace.half_b] = np.nan
    poisoned.feats[workspace.half_b] = np.nan
    poisoned.list_recall[workspace.half_b] = np.nan
    again = V.run_variants(dataclasses.replace(workspace, test=poisoned))
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},  # noqa: E731
                                 sort_keys=True, default=float)
    assert [strip(r) for r in clean] == [strip(r) for r in again]
    clean = [r for r in clean if r["kind"] == "variant"]
    assert {r["variant"] for r in clean} == set(names)
    assert len(clean) == len(names) * len(V.TARGETS)
    assert all(r["query_set"] == "half_a" for r in clean)
    for r in clean:
        assert not estimates_outside(r), r["variant"]
        if r["variant"] == "v1" and r["reachable"]:
            assert np.isclose(r["vs_v1"][0], 1.0)
        if r["reachable"]:
            assert r["model_calls_mean_at_target"] >= (1 if "one_shot" in r["variant"] else 0)
    assert any(r.get("oracle_share_own_grid") for r in clean if r["variant"] == "e4")
    assert (workspace.config.results_dir / "variants" / "e1" / "0.95.json").exists()
