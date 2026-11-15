"""Curve reading (cost at exactly equal recall), ladders, brackets and the pareto step."""
import numpy as np
import pytest

from budget_beam import cli
from budget_beam.evaluate import (BRACKET_MAX, Curve, Resamples, bracket, bracket_ok, cost_at,
                                  frontier, recall_shares, speedup_at, speedup_per_pass)
from budget_beam.experiments import ladders
from budget_beam.experiments.ladders import (BracketError, coarse_ladder, knob_ladder,
                                             near_targets)
from budget_beam.experiments.pareto import run_pareto
from conftest import UNIT_BRACKET


def test_frontier_prices_dominated_points_at_the_cheaper_one():
    recall = np.array([0.90, 0.95, 0.94, 0.99])
    cost = np.array([1.0, 4.0, 5.0, 8.0])
    r, c = frontier(recall, cost)
    assert r.tolist() == [0.90, 0.94, 0.95, 0.99]
    assert c.tolist() == [1.0, 4.0, 4.0, 8.0]
    assert cost_at(recall, cost, 0.95) == 4.0
    assert np.isclose(cost_at(recall, cost, 0.92), 2.0)  # halfway in log cost
    assert np.isnan(cost_at(recall, cost, 0.995))


def _scaled_curves(rng, n=400, passes=3):
    recall = np.clip(np.linspace(0.90, 0.99, 6)[:, None] + rng.normal(0, 0.02, (6, n)), 0, 1)
    work = np.linspace(100, 600, 6)[:, None] * rng.uniform(0.5, 1.5, (6, n))
    noise = rng.uniform(1.0, 1.2, (6, passes, n))
    base = Curve(recall, {"ndist": work}, pass_seconds=work[:, None, :] * 1e-6 * noise)
    ours = Curve(recall, {"ndist": work / 2}, pass_seconds=work[:, None, :] * 0.5e-6 * noise)
    return base, ours


def test_speedup_at_equal_recall_is_exact_for_a_scaled_curve():
    base, ours = _scaled_curves(np.random.default_rng(0))
    rs = Resamples(400, 3, n_boot=50)
    for cost in ("ndist", "seconds"):
        ratio, lo, hi = speedup_at(base, ours, 0.95, cost, rs)
        assert np.allclose([ratio, lo, hi], 2.0)
    assert np.allclose(speedup_per_pass(base, ours, 0.95), 2.0)
    assert speedup_at(base, ours, 0.999, "ndist", rs) is None


def test_time_intervals_cover_passes_as_well_as_queries():
    """A run that is slow in one pass gets a wider interval than queries alone give."""
    rng = np.random.default_rng(1)
    base, ours = _scaled_curves(rng, passes=5)
    one_pass = Curve(ours.recall, ours.counts, pass_seconds=ours.pass_seconds[:, :1].repeat(5, 1))
    jumpy = ours.pass_seconds.copy()
    jumpy[:, 1:] *= 1.5  # only the first pass is fast: minima depend on which passes are drawn
    jumpy_curve = Curve(ours.recall, ours.counts, pass_seconds=jumpy)
    rs = Resamples(400, 5, n_boot=300)
    steady = speedup_at(base, one_pass, 0.95, "seconds", rs)
    wobbly = speedup_at(base, jumpy_curve, 0.95, "seconds", rs)
    assert (wobbly[2] - wobbly[1]) > 2 * (steady[2] - steady[1])


def test_resample_weights_are_bootstrap_draws():
    rs = Resamples(50, 4, n_boot=20, seed=3)
    assert np.allclose(rs.weights.sum(1), 1.0)
    assert np.allclose((rs.weights * 50) % 1, 0)  # whole numbers of draws per query
    assert rs.masks.min() >= 1 and rs.masks.max() < 16


def test_whole_pass_timing_resamples_passes():
    rs = Resamples(10, 3, n_boot=200, seed=0)
    curve = Curve(np.full((2, 10), 0.95), pass_means=np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]]))
    draws = curve.draws(rs, "seconds")
    assert set(np.unique(draws[:, 0])) <= {1.0, 2.0, 3.0}
    assert np.allclose(draws[:, 1], 2 * draws[:, 0])
    assert curve.point("seconds").tolist() == [1.0, 2.0]


def test_recall_shares_count_queries_strictly_below():
    recall = np.array([1.0, 0.9, 0.8, 0.7], np.float32)
    assert recall_shares(recall, 0.95) == {"below_80": 0.25, "below_target": 0.75}


def test_brackets_and_ladder_points():
    recall = np.array([0.90, 0.9475, 0.9490, 0.9510, 0.9540, 0.98])
    assert np.allclose(list(bracket(recall, 0.95).values()), [0.001, 0.001])
    assert bracket_ok(bracket(recall, 0.95))
    assert not bracket_ok(bracket(recall, 0.97))      # 0.016 below, 0.010 above
    assert bracket(recall, 0.99) is None               # not spanned
    assert near_targets(recall, [0.95]) == [2, 3]      # nearest on each side
    assert near_targets(recall, [0.95], every=True) == [1, 2, 3]
    assert coarse_ladder(np.array([0.85, 0.91, 0.95, 0.995])) == [1, 2, 3]
    assert BRACKET_MAX == 0.003


def test_fixed_ladder_uses_every_integer_ef_near_a_target(workspace, unit_targets):
    unit_targets(workspace)
    spec = workspace.specs()["fixed"]
    traces_a, traces_b = workspace.test.subset(workspace.half_a), workspace.test.subset(
        workspace.half_b)
    ladder, recall_b = knob_ladder(spec, traces_a, traces_b, workspace.config.targets,
                                   UNIT_BRACKET)
    for t in workspace.config.targets:
        every = [ef for ef in spec.ladder_knobs()
                 if abs(spec.outcome(traces_b, ef).recall.mean() - t) <= UNIT_BRACKET]
        assert every and set(every) <= set(ladder)
        assert every == list(range(every[0], every[-1] + 1))  # a contiguous run of integers


def test_pareto_refuses_wide_brackets_before_timing(workspace, monkeypatch):
    """The default 0.3-point guard cannot hold on the tiny unit graph: fail, time nothing."""
    monkeypatch.setattr(ladders, "time_runs", lambda *a, **k: pytest.fail("timed anyway"))
    with pytest.raises(BracketError, match="nothing timed") as err:
        run_pareto(workspace)
    assert err.value.records == []


def test_pareto_step_runs_and_matches_replay(any_workspace, unit_targets, tmp_path,
                                             monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(any_workspace)
    records = run_pareto(ws, bracket_max=UNIT_BRACKET)
    refs = [ref.name for ref in ws.references()]
    names = {r["policy"] for r in records}
    assert names == set(ws.config.policies) | set(refs) | {"oracle"}
    assert all(r["live_matches_replay"] for r in records if r["policy"] in ws.config.policies)
    assert all(r["bracket_ok"] for r in records)
    for r in records:
        assert r["n_passes"] == ws.config.timing["reps"]
        if r["policy"] == "oracle":
            assert "time_speedup" not in r and r["dist_speedup_vs_fixed"] is not None
            continue
        assert r["baseline"] in ["fixed"] + refs
        assert set(r["time_speedup_vs_plain"]) == {"fixed", *refs}
        assert len(r["time_speedup_per_pass"]) == r["n_passes"]
        if r["policy"] == r["baseline"]:
            assert np.isclose(r["time_speedup"][0], 1.0)
        if r["policy"] == "fixed":
            assert np.isclose(r["time_speedup_vs_fixed"][0], 1.0)
        if r["policy"] in refs:
            assert np.isfinite(r["ms_at_target"]) and "dist_speedup_vs_fixed" not in r
    folder = ws.config.results_dir / "pareto"
    assert (folder / "curves.csv").exists() and (folder / "curve_oracle.json").exists()


def test_cli_saves_the_table_then_fails_on_a_wide_bracket(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = dict(target=0.95, policy="fixed", bracket={"below": 0.004, "above": 0.001},
                  bracket_ok=False)

    def fails(ws):
        raise BracketError("too wide", [record])

    monkeypatch.setattr(cli, "open_workspace", lambda cfg: workspace)
    monkeypatch.setitem(cli.STEPS, "pareto", fails)
    monkeypatch.setattr("sys.argv", ["cli", "unused.yaml", "--steps", "pareto"])
    monkeypatch.setattr(cli, "load_config", lambda path: workspace.config)
    with pytest.raises(SystemExit, match="too wide"):
        cli.main()
    table = (workspace.config.results_dir / "pareto" / "table.txt").read_text()
    assert "0.40/0.10" in table
