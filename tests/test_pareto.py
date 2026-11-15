"""Curve reading (cost at exactly equal recall), ladders, brackets and the pareto step."""
import numpy as np
import pytest

from budget_beam import cli
from budget_beam.evaluate import (BRACKET_MAX, Curve, Resamples, bracket, bracket_ok, cost_at,
                                  frontier, recall_shares, speedup_at, speedup_per_pass,
                                  verdict)
from budget_beam.experiments import ladders
from budget_beam.experiments.estimate import duration, estimate_seconds, plan_summary
from budget_beam.experiments.ladders import (BracketError, coarse_ladder, knob_ladder,
                                             near_targets, plan_ladders)
from budget_beam.experiments.pareto import run_pareto
from budget_beam.policies import ORACLES
from conftest import UNIT_BRACKET, estimates_outside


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
    assert near_targets(recall, [0.95], per_side=2) == [1, 2, 3, 4]
    assert near_targets(recall, [0.97]) == [4, 5]      # however far, when nothing is close
    assert near_targets(recall, [0.995]) == [5]        # out of range: the nearest point
    # float32(0.95) is just below 0.95: the ladder must also hold the point above it
    f32 = np.array([0.94, 0.95, 0.952], np.float32)
    assert near_targets(f32, [0.95]) == [1, 2] and bracket_ok(bracket(f32[[1, 2]], 0.95))
    assert coarse_ladder(np.array([0.85, 0.91, 0.95, 0.995])) == [1, 2, 3]
    assert BRACKET_MAX == 0.003


def test_outer_points_reach_past_the_end_targets_or_end_the_range():
    recall = np.array([0.80, 0.85, 0.88, 0.885, 0.89, 0.95, 0.99, 0.992, 0.992])
    picks = ladders.outer_points(recall, (0.90, 0.99))
    assert picks == [4, 7]  # at least 0.01 below 0.90; the range end, cheapest at 0.992
    assert ladders.outer_points(recall, (0.70, 0.95)) == [0, 6]  # range start; 0.99 >= 0.96
    assert ladders.outer_points(np.array([]), (0.9,)) == []


def test_near_targets_counts_distinct_levels_and_takes_the_cheapest():
    # knobs 1-2 and 4-5 give the same recall (one_shot offsets picking the same lists)
    recall = np.array([0.93, 0.945, 0.945, 0.949, 0.951, 0.951, 0.953, 0.96])
    assert near_targets(recall, [0.95]) == [3, 4]
    assert near_targets(recall, [0.95], per_side=2) == [1, 3, 4, 6]
    assert near_targets(recall, [0.95], per_side=3) == [0, 1, 3, 4, 6, 7]
    assert near_targets(recall, [0.92], per_side=2) == [0, 1]  # nothing below: two above


def test_ladders_hold_two_list_sizes_each_side_for_fixed_and_one_shot(workspace,
                                                                       unit_targets):
    """Fixed ef and one_shot get the two nearest recall levels on each side of a
    target, not every integer ef in the window; the other rules get one."""
    unit_targets(workspace)
    traces_a, traces_b = workspace.test.subset(workspace.half_a), workspace.test.subset(
        workspace.half_b)
    targets = workspace.config.targets
    for name, spec in workspace.specs().items():
        ladder, recall_b, candidates = knob_ladder(spec, traces_a, traces_b, targets)
        assert len(candidates) == len(spec.ladder_knobs()) and set(recall_b) <= set(candidates)
        per_side = 2 if name in ("fixed", "one_shot") else 1
        assert spec.side_points == per_side
        coarse = set(coarse_ladder(np.array([spec.outcome(traces_a, k).recall.mean()
                                             for k in spec.ladder_knobs()])))
        knobs = list(spec.ladder_knobs())
        outer = set(ladders.outer_points(candidates, targets))
        assert outer <= {knobs.index(k) for k in ladder}  # and one point past each end target
        near = {knobs.index(k) for k in ladder} - coarse - outer
        assert len(near) <= 2 * per_side * len(targets)
        for t in targets:
            levels = np.unique(np.asarray(candidates, np.float64))
            below, above = levels[levels < t][::-1][:per_side], levels[levels >= t][:per_side]
            got = np.asarray(recall_b, np.float64)
            assert all(np.isin(level, got) for level in np.r_[below, above])
        if name == "fixed":  # the list sizes around the target (the cheapest of equal recall)
            recall = {ef: float(spec.outcome(traces_b, ef).recall.mean()) for ef in knobs}
            for t in targets:
                lo = max(ef for ef in knobs if recall[ef] < t)
                hi = min(ef for ef in knobs if recall[ef] >= t)
                assert hi == lo + 1 and hi in ladder
                assert min(ef for ef in knobs if recall[ef] == recall[lo]) in ladder


def test_plan_counts_ladder_points_and_estimates_the_run(workspace, unit_targets):
    unit_targets(workspace)
    plan = plan_ladders(workspace, True, UNIT_BRACKET)
    assert plan.n_points == sum(len(ladder) for ladder in plan.ladders.values())
    estimates = estimate_seconds(workspace, plan)
    assert set(estimates) == set(plan.ladders) and all(s > 0 for s in estimates.values())
    line = plan_summary("pareto", plan, 5, estimates)
    assert line.startswith(f"pareto: {plan.n_points} ladder points (fixed ")
    assert "5 passes over" in line and "estimated" in line
    assert "estimated" not in plan_summary("disk", plan, 5, None)
    assert [duration(s) for s in (5400, 600, 12)] == ["1.5 h", "10 min", "12 s"]


def test_pareto_refuses_wide_brackets_before_timing(workspace, unit_targets, monkeypatch):
    """A ladder without its near-target points (a coarse ladder) leaves gaps that
    closer knobs could fill: fail, time nothing."""
    unit_targets(workspace)
    monkeypatch.setattr(ladders, "time_runs", lambda *a, **k: pytest.fail("timed anyway"))
    monkeypatch.setattr(ladders, "near_targets", lambda *a, **k: [])
    with pytest.raises(BracketError, match="nothing timed") as err:
        run_pareto(workspace, bracket_max=0.0005)
    assert err.value.records == []


def test_pareto_step_runs_and_matches_replay(any_workspace, unit_targets, tmp_path,
                                             monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(any_workspace)
    # 0.5 is below every curve's cheapest point: reported out of range, not a failure
    monkeypatch.setattr(ws.config, "curve_targets", tuple(ws.config.curve_targets) + (0.5,))
    records = run_pareto(ws, bracket_max=UNIT_BRACKET)
    assert estimates_outside(records) == []
    out = capsys.readouterr().out
    assert "pareto: " in out and " ladder points (" in out and "estimated" in out
    refs = [ref.name for ref in ws.references()]
    rules = [p for p in ws.config.policies if p not in ("fixed", "budget_beam")]
    pareto = [r for r in records if r["kind"] == "pareto"]
    names = {r["policy"] for r in pareto}
    assert names == set(ws.config.policies) | set(refs) | {"oracle", "oracle_expansions"}
    assert all(r["live_matches_replay"] for r in pareto if r["policy"] in ws.config.policies)
    assert all(r["bracket_ok"] or not r["target_in_range"] or r["bracket_knob_limit"]
               for r in pareto)
    for r in pareto:  # a knob limit is the bracket of every candidate knob, not of a sparse ladder
        if r["bracket_knob_limit"]:
            assert np.allclose(list(r["bracket"].values()), list(r["knob_bracket"].values()),
                               atol=1e-6)
    low = [r for r in pareto if r["target"] == 0.5]
    assert low and not any(r["target_in_range"] for r in low)
    assert all(r["recall_range"][0] > 0.5 for r in low)
    for r in pareto:
        assert r["n_passes"] == ws.config.timing["reps"]
        if not r["target_in_range"]:
            continue
        assert r["recall_p1_at_target"] <= r["recall_p5_at_target"] <= r["recall_p10_at_target"]
        if r["policy"] in ORACLES:
            assert "time_speedup" not in r and r["dist_speedup_vs_fixed"] is not None
            own = "oracle_share_dist" if r["policy"] == "oracle" else "oracle_share_exp"
            assert np.isclose(r[own][0], 1.0)  # the oracle captures all of its own saving
            continue
        assert r["baseline"] in ["fixed"] + refs
        assert set(r["time_speedup_vs_plain"]) == {"fixed", *refs}
        assert len(r["time_speedup_per_pass"]) == r["n_passes"]
        if r["policy"] == r["baseline"]:
            assert np.isclose(r["time_speedup"][0], 1.0)
        if r["policy"] == "fixed":
            assert np.isclose(r["time_speedup_vs_fixed"][0], 1.0)
            assert np.isclose(r["oracle_share_dist"][0], 0.0) and r["model_calls_mean_at_target"] == 0
        if r["policy"] in refs:
            assert np.isfinite(r["ms_at_target"]) and "dist_speedup_vs_fixed" not in r
            assert "oracle_share_dist" not in r
        if "svc_ms_p50_at_target" in r:
            p = [r[f"svc_ms_{q}_at_target"] for q in ("p50", "p95", "p99", "p999")]
            assert p == sorted(p)
        if r["policy"] == "budget_beam":
            assert r["model_calls_mean_at_target"] > 0
        if r["policy"] == "patience":
            assert r["model_calls_mean_at_target"] == 0

    vs = [r for r in records if r["kind"] == "pareto_vs_rule"]
    assert {(r["target"], r["cost"]) for r in vs} == {
        (t, c) for t in ws.config.curve_targets for c in ("seconds", "ndist", "nexp")}
    for r in vs:
        assert set(r["vs_each_rule"]) == set(rules)
        if r["ratio"] is not None:
            assert r["rival"] in rules
            each = r["vs_each_rule"][r["rival"]]
            assert each == r["ratio"]
            assert r["verdict"] == verdict(r["ratio"])
            # the rival is the cheapest other rule at the target: no other rule's ratio is lower
            assert all(v is None or v[0] >= r["ratio"][0] - 1e-12
                       for v in r["vs_each_rule"].values())
    assert all(r["ratio"] is None and r["verdict"] is None for r in vs if r["target"] == 0.5)

    tail = [r for r in records if r["kind"] == "pareto_tail"]
    assert {(r["target"], r["matched_on"]) for r in tail} == {
        (t, m) for t in ws.config.curve_targets for m in ("below_80", "recall_p5")}
    assert {r["policy"] for r in tail} == set(ws.config.policies) | set(refs)
    for r in tail:
        if r["policy"] == "fixed" and r.get("time_speedup_vs_fixed") is not None:
            assert np.isclose(r["time_speedup_vs_fixed"][0], 1.0)
            assert np.isclose(r["dist_speedup_vs_fixed"][0], 1.0)
    assert all(r["level"] is None for r in tail if r["target"] == 0.5)

    folder = ws.config.results_dir / "pareto"
    assert (folder / "curves.csv").exists() and (folder / "curve_oracle.json").exists()
    assert (folder / "curve_oracle_expansions.json").exists()
    t = ws.config.curve_targets[0]
    assert (folder / f"vs_rule_{t}_seconds.json").exists()
    assert (folder / f"tail_{t}_below_80_budget_beam.json").exists()
    table = cli.format_table("pareto", records)
    for title in ("best other rule", "equal tail", "distribution at the target",
                  "share of the oracle"):
        assert title in table
    assert "out of range" in table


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
