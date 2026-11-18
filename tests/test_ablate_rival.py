"""Task R1: the rival family of the ablate step (stronger one-shot rivals), its
rival_choice and boot_spread records, and the cached-models guard."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from budget_beam import records
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_choice as C
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import ablate_grids as G
from budget_beam.experiments import ablate_rival as RV
from budget_beam.experiments import ablate_rows as R
from budget_beam.experiments import tuned_caps_timed
from budget_beam.experiments import variants as V
from budget_beam.experiments.setup import check_cached_models, open_workspace
from budget_beam.experiments.tuned_caps import CAPS, run_tuned_caps
from budget_beam.model import Models
from budget_beam.model.gbdt import fit_forest
from budget_beam.model.train import needed_log2_list
from budget_beam.policies import OneShot, oracle_outcome, oracle_stops
from budget_beam import diagnosis as dg
from conftest import estimates_outside


def _grid(ws):
    return np.asarray(ws.config.grid)


def _stage(y, grid):
    """Checkpoint index of each log2 label (labels above the grid give -1)."""
    lists = np.exp2(y).round().astype(np.int64)
    return np.array([list(grid).index(v) if v in grid else -1 for v in lists])


def _hard(train):
    """The unit training traces with every third query's recall capped at 0.8: the
    synthetic graph is easy enough that every query reaches perfect recall, so the
    labels' censored and fallback cases need queries that do not (recall stays
    non-decreasing)."""
    recall = train.recall.copy()
    recall[::3] = np.minimum(recall[::3], np.float32(0.8))
    return dataclasses.replace(train, recall=recall)


def test_default_and_censored_labels(workspace):
    train, grid = _hard(workspace.train), _grid(workspace)
    y, facts = RV.label_values(train, grid, None)
    assert np.array_equal(y, needed_log2_list(train, workspace.config.grid))
    y_c, facts_c = RV.label_values(train, grid, "label_cens1024")
    perfect = (train.recall >= 1).any(1)
    assert np.array_equal(y_c[perfect], y[perfect])
    assert np.all(y_c[~perfect] == np.log2(grid[-1])) and np.all(y[~perfect] == np.log2(2 * grid[-1]))
    assert facts["label_censored_share"] == facts_c["label_censored_share"] == 1 - perfect.mean()
    assert 0 < facts["label_censored_share"] < 1  # the synthetic data has both kinds


def test_final_and_r90_labels(workspace):
    train, grid = _hard(workspace.train), _grid(workspace)
    rows = np.arange(len(train))
    y, facts = RV.label_values(train, grid, "label_final")
    s = _stage(y, grid)
    assert np.all(s >= 0) and facts["label_censored_share"] == 0.0
    assert np.all(train.recall[rows, s] == train.recall[:, -1])
    assert np.all(train.recall[rows[s > 0], s[s > 0] - 1] < train.recall[s > 0, -1])
    assert np.all(np.diff(train.recall, axis=1) >= 0)  # recall never falls, so >= is ==
    y9, facts9 = RV.label_values(train, grid, "label_r90")
    s9 = _stage(y9, grid)
    hit = (train.recall >= np.float32(0.9)).any(1)
    assert 0 < hit.mean() < 1 and np.isclose(facts9["label_fallback_share"], 1 - hit.mean())
    assert np.all(train.recall[rows[hit], s9[hit]] >= np.float32(0.9))
    early = hit & (s9 > 0)
    assert np.all(train.recall[rows[early], s9[early] - 1] < np.float32(0.9))
    assert np.array_equal(y9[~hit], y[~hit])
    y_d, _ = RV.label_values(train, grid, None)
    perfect = (train.recall >= 1).any(1)
    assert np.array_equal(y[perfect], y_d[perfect]) and np.all(y[~perfect] < y_d[~perfect])


@pytest.mark.parametrize("name", ["label_oracle95", "label_oracle97"])
def test_oracle_labels_follow_oracle_outcome(workspace, name):
    train, grid = workspace.train, _grid(workspace)
    level = RV.ORACLE_LEVEL[name]
    y, facts = RV.label_values(train, grid, name)
    price = facts["label_oracle_price"]
    assert facts["label_oracle_reached"] and facts["label_oracle_train_recall"] >= level
    out = oracle_outcome(train, price, "ndist")
    assert np.isclose(out.recall.astype(np.float64).mean(), facts["label_oracle_train_recall"])
    assert np.array_equal(y, np.log2(grid[oracle_stops(train, price)]))
    # the highest price of the oracle grid that reaches the level, as diagnose reads it
    sweep = dg.sweep_oracle(train)
    assert price == dg.ORACLE_PRICES[sweep.first_reaching(level)]
    i = list(dg.ORACLE_PRICES).index(price)
    if i:
        assert oracle_outcome(train, dg.ORACLE_PRICES[i - 1]).recall.mean() < level
    # a level no price reaches: price 0, the most thorough oracle, and said so
    hard = _hard(train)
    y0, f0 = RV.label_values(hard, grid, name)
    assert not f0["label_oracle_reached"] and f0["label_oracle_price"] == 0.0
    assert f0["label_oracle_train_recall"] < level
    assert np.array_equal(y0, np.log2(grid[oracle_stops(hard, 0.0)]))


def test_quantile_forest_flattens_exactly():
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3000, 6)).astype(np.float32)
    y = np.sin(x[:, 0]) + np.abs(x[:, 1]) * rng.standard_normal(3000)
    for q in (0.5, 0.7):
        flat = fit_forest(x, y, backend="sklearn", loss="quantile", quantile=q)
        ref = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=30, learning_rate=0.15, max_leaf_nodes=15,
            min_samples_leaf=50, early_stopping=False, random_state=0).fit(x, y)
        assert np.allclose(flat.predict(x), ref.predict(x), atol=1e-6)
        assert abs((y <= flat.predict(x)).mean() - q) < 0.05
    plain = fit_forest(x, y, backend="sklearn")
    assert np.array_equal(plain.value, fit_forest(x, y, "sklearn", loss="squared_error").value)
    with pytest.raises(ValueError, match="quantile"):
        fit_forest(x, y, backend="sklearn", loss="quantile")


def _row(workspace, name):
    ctx = R.Context(workspace, workspace.test.subset(workspace.half_a))
    a = next(a for a in R.ablations() if a.name == name)
    return ctx, a, R.build_row(ctx, a)


def test_rival_rows_fit_their_own_need_models(workspace):
    rival = [a for a in R.ablations() if a.family == RV.FAMILY]
    assert [a.name for a in rival if a.kind == "one_shot"] == RV.one_shot_rows()
    assert [a.name for a in rival if a.kind == "budget_beam"] == [f"boot{i}" for i in RV.BOOTS]
    assert not any(a.cached_model for a in rival)
    for name, loss, q in (("label_final", "squared_error", None), ("q70", "quantile", 0.7),
                          ("m200x31", "squared_error", None)):
        _, a, row = _row(workspace, name)
        f = row.facts
        assert f["need_loss"] == loss and f["need_quantile"] == q and not f["cached_model"]
        assert f["label"] == ("label_final" if name == "label_final" else "default")
        assert row.spec.models.need is not workspace.models.need
        if q is not None:
            assert f["gbdt"]["loss"] == "quantile" and f["gbdt"]["quantile"] == q
        if name == "m200x31":
            assert f["gbdt"]["n_estimators"] == 200 and f["gbdt"]["num_leaves"] == 31
            assert len(row.spec.models.need.roots) == 200
        y, _ = RV.label_values(workspace.train, _grid(workspace), a.label)
        expect = fit_forest(workspace.train.feats[:, 0], y, workspace.config.backend,
                            **R.gbdt_params(workspace, a))
        assert np.array_equal(row.spec.models.need.value, expect.value)


def test_at_rows_predict_once_at_their_first_list_size(workspace):
    default = tuple(workspace.config.grid)
    for name, start in RV.AT.items():
        grid, horizons = G.grids(default)[name]
        assert grid == tuple(g for g in default if g >= start) and grid[-1] == default[-1]
        ctx, a, row = _row(workspace, name)
        train, half_a, search = ctx.on_grid(name)
        assert tuple(search.grid) == grid and train.recall.shape[1] == len(grid)
        assert row.facts["predicts_at_list"] == start and row.facts["needs_retrace"]
        spec = row.spec
        assert isinstance(spec, OneShot) and spec._lists[0] == start
        assert spec._lists[-1] == default[-1]
        stops = np.concatenate([spec.stop_lists(half_a, k) for k in spec.ladder_knobs()[::97]])
        assert stops.min() >= start
        # the staged search paused at L did exactly a plain search's work at L
        assert np.array_equal(half_a.work[:, 0, 0], half_a.list_work[:, start, 0])
        # its need model is fitted on the retraced training queries' features at L = start
        y, _ = RV.label_values(train, grid, None)
        expect = fit_forest(train.feats[:, 0], y, workspace.config.backend)
        assert np.array_equal(spec.models.need.value, expect.value)
        assert not np.array_equal(train.feats[:, 0], workspace.train.feats[:, 0])
    with pytest.raises(ValueError, match="not a checkpoint"):
        RV.at_grid(default, 33)


def test_bootstrap_resamples(workspace, monkeypatch):
    monkeypatch.setattr(RV, "BOOT_DRAWS", 900)
    a, facts = RV.boot_part(workspace.train, 3)
    b, _ = RV.boot_part(workspace.train, 3)
    c, _ = RV.boot_part(workspace.train, 4)
    pick = np.random.default_rng(3).integers(0, len(workspace.train), 900)
    assert np.array_equal(a.feats, workspace.train.feats[pick]) and np.array_equal(a.recall,
                                                                                    b.recall)
    assert not np.array_equal(a.recall, c.recall)
    assert facts == {"boot_seed": 3, "boot_draws": 900, "boot_distinct_queries":
                     len(np.unique(pick)), "train_queries": len(workspace.train)}
    assert facts["boot_distinct_queries"] < 900


def test_cached_models_guard(workspace, tmp_path):
    search = workspace.config.search
    check_cached_models(workspace.models, search, "ok.npz")
    for cols in (3, 5):
        bad = dataclasses.replace(workspace.models,
                                  work_mult=np.ones((search.n_stages, cols), np.float32))
        with pytest.raises(ValueError, match="horizons"):
            check_cached_models(bad, search, "bad.npz")
    # open_workspace refuses the cached file when the config changes the horizons
    with pytest.raises(ValueError, match="work multipliers"):
        open_workspace(dataclasses.replace(workspace.config, horizons=(1, 2, 4)))


# --- the step ---------------------------------------------------------------------

NEW = ("label_final", "q50", "at32", "boot1", "boot2", "one_shot_boot1", "one_shot_boot2")


def _strip(r):
    return json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},
                      sort_keys=True, default=float)


def _on_disk(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): _strip(json.loads(p.read_text()))
            for p in sorted(folder.rglob("*.json"))}


@pytest.fixture
def rival_ws(workspace, tmp_path, monkeypatch):
    """The unit workspace with clean committed tuned_caps records, two resamples and a
    candidate list cut to the rows this test runs (the full family is fitted as well
    in test_whole_family_runs)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(records, "code_state",
                        lambda: {"git_sha": "abc1234", "git_dirty": False, "git_dirty_paths": []})
    monkeypatch.setattr(tuned_caps_timed, "uncommitted", lambda folders: [])
    monkeypatch.setattr(AF, "uncommitted", lambda folders: [])
    monkeypatch.setattr(V, "N_BOOT", 200)
    monkeypatch.setattr(V, "ROWS", ("v1", "one_shot"))
    monkeypatch.setattr(RV, "BOOTS", (1, 2))
    monkeypatch.setattr(RV, "BOOT_DRAWS", len(workspace.train))
    monkeypatch.setattr(C, "candidates_of",
                        lambda: [C.BASE, "label_final", "q50", "at32", "one_shot_boot1",
                                 "one_shot_boot2"])
    run_tuned_caps(workspace)
    V.run_variants(workspace)
    return workspace


def _poisoned(ws):
    test = ws.test
    bad = dataclasses.replace(test, recall=test.recall.copy(), feats=test.feats.copy(),
                              list_recall=test.list_recall.copy(), work=test.work.copy())
    for array in (bad.recall, bad.feats, bad.list_recall):
        array[ws.half_b] = np.nan
    bad.work[ws.half_b] = 7
    return dataclasses.replace(ws, test=bad)


def test_rival_records_read_half_a_only_and_the_filter_writes_only_them(rival_ws):
    ws = rival_ws
    names = ("v1", "one_shot", *NEW, C.CHOICE, C.SPREAD)
    clean = AB.run_ablate(ws, names)
    out = ws.config.results_dir / "ablate"
    full = _on_disk(out)
    assert [_strip(r) for r in AB.run_ablate(_poisoned(ws), names)] == [_strip(r) for r in clean]
    assert _on_disk(out) == full

    rows = {(r["row"], r["target"]): r for r in clean if r["kind"] == "ablation"}
    for (name, _), r in rows.items():
        assert r["query_set"] == "half_a" and not estimates_outside(r), name
        if name in NEW:
            assert r["family"] == RV.FAMILY and "vs_v1" in r
    targets = ws.config.curve_targets
    choices = {r["target"]: r for r in clean if r["kind"] == "ablation_rival_choice"}
    spreads = {r["target"]: r for r in clean if r["kind"] == "ablation_boot_spread"}
    assert sorted(choices) == sorted(spreads) == sorted(targets)
    for t in targets:
        _check_choice(ws, choices[t], rows, t)
        _check_spread(ws, spreads[t], rows, t)

    # The filter: only the named rows and records (and the check) are written.
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    only = AB.run_ablate(ws, only=["q50", C.CHOICE])
    rewritten = {p for p in out.rglob("*.json") if stamps.get(p) != p.stat().st_mtime_ns}
    assert rewritten == ({out / "q50" / f"{t}.json" for t in targets}
                         | {out / "rival" / f"{C.CHOICE}_{t}.json" for t in targets}
                         | {out / "checks" / "filter_v1_match.json"})
    after = _on_disk(out)
    assert {k: v for k, v in after.items() if k != "checks/filter_v1_match.json"} == full
    assert [_strip(r) for r in AB.run_ablate(_poisoned(ws), only=["q50", C.CHOICE])] == \
        [_strip(r) for r in only]

    # A tuned_caps record that the default one_shot does not reproduce stops the step.
    path = ws.config.results_dir / "tuned" / "caps" / f"choice_{targets[0]}_one_shot.json"
    record = json.loads(path.read_text())
    if record["dist_a_at_target"] is not None:
        path.write_text(json.dumps({**record, "dist_a_at_target": record["dist_a_at_target"] * 2}))
        stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
        with pytest.raises(ValueError, match="one_shot at cap"):
            AB.run_ablate(ws, only=[C.CHOICE])
        path.write_text(json.dumps({**record, "git_dirty": True}))
        with pytest.raises(ValueError, match="dirty"):
            AB.run_ablate(ws, only=[C.CHOICE])
        assert all(p.stat().st_mtime_ns == s for p, s in stamps.items()
                   if p.name != "filter_v1_match.json")


def _check_choice(ws, rec, rows, t):
    assert rec["query_set"] == "half_a" and rec["n_candidates"] == len(C.candidates_of()) * len(CAPS)
    reach = [c for c in rec["candidates"] if c["reaches_a"]]
    assert rec["n_reaching"] == len(reach)
    # at32 has no rule below its first list size; every other cap is a candidate
    assert {c["cap"] for c in rec["candidates"] if c["row"] == "at32" and not c["available"]} \
        == {c for c in CAPS if c is not None and c < 32}
    if not reach:
        assert rec["chosen_row"] is None
        return
    best = min(c["dist_a"] for c in reach)
    assert rec["chosen_dist_a"] == best
    first = next(c for c in rec["candidates"] if c["reaches_a"] and c["dist_a"] == best)
    assert (rec["chosen_row"], rec["chosen_cap"]) == (first["row"], first["cap"])
    committed = json.loads((ws.config.results_dir / "tuned" / "caps" /
                            f"choice_{t}_one_shot.json").read_text())
    assert rec["one_shot_tuned_cap"] == committed["chosen_cap"]
    if committed["chosen_cap"] is not None:
        assert np.isclose(rec["one_shot_tuned_dist_a"], committed["dist_a_at_target"], rtol=1e-9)
        assert rec["one_shot_tuned_over_chosen"][0] >= 1 - 1e-6  # chosen among them
    if rec["chosen_cap"] == "none":
        assert np.isclose(rec["vs_v1"][0], rows[rec["chosen_row"], t]["vs_v1"][0])


def _check_spread(ws, rec, rows, t):
    assert rec["boots"] == [1, 2]
    for key in ("cap256", "tuned_cap"):
        values = rec[f"one_shot_{key}_over_v1_per_boot"]
        if rec[f"one_shot_{key}_in_range"]:
            assert rec[f"one_shot_{key}_over_v1_min"] == min(values)
            assert rec[f"one_shot_{key}_over_v1_max"] == max(values)
    if rec["one_shot_tuned_cap"] == "none" and rec["one_shot_tuned_cap_in_range"]:
        for i, value in zip(rec["boots"], rec["one_shot_tuned_cap_over_v1_per_boot"]):
            ours, v1 = rows[f"one_shot_boot{i}", t], rows[f"boot{i}", t]
            assert np.isclose(value, ours["dist_at_target"] / v1["dist_at_target"])


def test_whole_family_runs(workspace, tmp_path, monkeypatch):
    """Every rival row fits and reads on the unit workspace (no records compared)."""
    monkeypatch.setattr(RV, "BOOT_DRAWS", len(workspace.train))
    ctx = R.Context(workspace, workspace.test.subset(workspace.half_a))
    for a in R.ablations():
        if a.family == RV.FAMILY:
            row = R.build_row(ctx, a)
            assert row.curve.recall.shape[1] == len(workspace.half_a), a.name
            assert np.isfinite(row.curve.recall).all(), a.name
