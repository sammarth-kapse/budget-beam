"""Curve reading (cost at exactly equal recall) and the pareto step."""
import numpy as np

from budget_beam.evaluate import cost_at, frontier, recall_shares, speedup_at
from budget_beam.experiments.pareto import knob_ladder, run_pareto


def test_frontier_prices_dominated_points_at_the_cheaper_one():
    recall = np.array([0.90, 0.95, 0.94, 0.99])
    cost = np.array([1.0, 4.0, 5.0, 8.0])
    r, c = frontier(recall, cost)
    assert r.tolist() == [0.90, 0.94, 0.95, 0.99]
    assert c.tolist() == [1.0, 4.0, 4.0, 8.0]
    assert cost_at(recall, cost, 0.95) == 4.0
    assert np.isclose(cost_at(recall, cost, 0.92), 2.0)  # halfway in log cost
    assert np.isnan(cost_at(recall, cost, 0.995))


def test_speedup_at_equal_recall_is_exact_for_a_scaled_curve():
    rng = np.random.default_rng(0)
    recall = np.clip(np.linspace(0.90, 0.99, 6)[:, None] + rng.normal(0, 0.02, (6, 400)), 0, 1)
    work = np.linspace(100, 600, 6)[:, None] * rng.uniform(0.5, 1.5, (6, 400))
    base, ours = {"recall": recall, "ndist": work}, {"recall": recall, "ndist": work / 2}
    ratio, lo, hi = speedup_at(base, ours, 0.95, "ndist", n_boot=50)
    assert np.allclose([ratio, lo, hi], 2.0)
    assert speedup_at(base, ours, 0.999, "ndist", n_boot=5) is None


def test_recall_shares_count_queries_strictly_below():
    recall = np.array([1.0, 0.9, 0.8, 0.7], np.float32)
    assert recall_shares(recall, 0.95) == {"below_80": 0.25, "below_target": 0.75}


def test_pareto_step_runs_and_matches_replay(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = workspace.specs()["budget_beam"]
    ladder = knob_ladder(spec, workspace.test.subset(workspace.half_a))
    assert ladder == sorted(ladder, reverse=True)  # price falls as recall rises
    records = run_pareto(workspace)
    assert all(r["live_matches_replay"] for r in records if r["policy"] != "oracle")
    for r in records:
        if r["policy"] == "fixed" and r["time_speedup_vs_fixed"] is not None:
            assert np.isclose(r["time_speedup_vs_fixed"][0], 1.0)
    assert (workspace.config.results_dir / "pareto" / "curves.csv").exists()
