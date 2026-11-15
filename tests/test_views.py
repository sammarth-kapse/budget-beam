"""Views read off the curves: best other rule, equal tail, oracle share, ranges."""
import numpy as np
import pytest

from budget_beam.evaluate import Curve, Resamples, bracket, in_range, value_at, verdict
from budget_beam.experiments.ladders import (BracketError, _bracket_problems, bracket_fields,
                                             check_brackets)
from budget_beam.policies import oracle_outcome
from budget_beam.views import (best_rule, oracle_share, percentile_draws, tail_level,
                               tail_speedup, tail_values)


def _curves(rng, n=400, passes=3, points=8):
    """Two curves with the same per-query recall; the second costs half as much."""
    levels = np.linspace(0.85, 0.995, points)[:, None]
    recall = np.round(np.clip(levels + rng.normal(0, 0.08, (points, n)), 0, 1) * 10) / 10
    recall = np.sort(recall, axis=0)  # each query gains recall along the curve
    work = np.linspace(100, 800, points)[:, None] * rng.uniform(0.5, 1.5, (1, n))
    noise = rng.uniform(1.0, 1.2, (points, passes, n))
    make = lambda scale: Curve(recall, {"ndist": work * scale, "nexp": work * scale / 10},
                               pass_seconds=work[:, None, :] * 1e-6 * scale * noise)
    return make(1.0), make(0.5), make(0.8)


def test_percentile_draws_equal_numpy_on_each_drawn_sample():
    rng = np.random.default_rng(0)
    values = rng.integers(0, 11, (5, 300)) / 10.0
    rs = Resamples(300, 2, n_boot=40, seed=4)
    draws = percentile_draws(rs, values, 5)
    for b in range(0, 40, 7):
        sample = np.repeat(np.arange(300), np.rint(rs.weights[b] * 300).astype(int))
        assert np.allclose(draws[b], np.percentile(values[:, sample], 5, axis=1))


def test_verdict_calls_an_interval_holding_one_a_tie():
    assert verdict((1.10, 1.02, 1.20)) == "win"
    assert verdict((0.90, 0.80, 0.97)) == "loss"
    assert verdict((1.05, 0.98, 1.12)) == "tie"
    assert verdict(None) is None


def test_value_at_interpolates_between_neighbours():
    assert np.isclose(value_at([0.94, 0.96, 0.90], [2.0, 4.0, 0.0], 0.95), 3.0)
    assert value_at([0.94, 0.96], [2.0, 4.0], 0.99) is None


def test_tail_speedup_is_exact_for_a_scaled_curve():
    base, ours, _ = _curves(np.random.default_rng(1))
    rs = Resamples(400, 3, n_boot=60)
    for metric in ("below_80", "recall_p5"):
        assert tail_level(base, metric, 0.95) is not None
        for cost in ("ndist", "seconds"):
            ratio, lo, hi = tail_speedup(base, ours, metric, 0.95, cost, rs)
            assert np.allclose([ratio, lo, hi], 2.0)
    assert tail_values(base, "below_80").max() <= 1.0


def test_best_rule_is_the_cheapest_other_rule_and_paired():
    base, half, most = _curves(np.random.default_rng(2))
    curves = {"budget_beam": half, "slow_rule": base, "fast_rule": most}
    rs = Resamples(400, 3, n_boot=60)
    out = best_rule(curves, ["slow_rule", "fast_rule"], 0.95, "ndist", rs)
    assert out["rival"] == "fast_rule" and np.allclose(out["ratio"], 1.6)
    assert out["verdict"] == "win" and set(out["vs_each_rule"]) == {"slow_rule", "fast_rule"}
    assert np.allclose(out["vs_each_rule"]["slow_rule"], 2.0)
    tie = best_rule({"budget_beam": base, "same": base}, ["same"], 0.95, "seconds", rs)
    assert np.allclose(tie["ratio"], 1.0) and tie["verdict"] == "tie"
    assert best_rule(curves, ["fast_rule"], 1.01, "ndist", rs)["rival"] is None


def test_oracle_share_is_the_part_of_the_saving_captured():
    fixed, oracle, ours = _curves(np.random.default_rng(3))  # costs 1, 0.5 and 0.8
    rs = Resamples(400, 3, n_boot=60)
    share = oracle_share(fixed, ours, oracle, 0.95, "ndist", rs)
    assert np.allclose(share, 0.4)                       # (1 - 0.8) / (1 - 0.5)
    assert np.allclose(oracle_share(fixed, oracle, oracle, 0.95, "nexp", rs), 1.0)
    assert np.allclose(oracle_share(fixed, fixed, oracle, 0.95, "nexp", rs), 0.0)


def test_oracle_priced_in_expansions_is_the_best_allocation_in_expansions(workspace):
    """Per query it maximises recall - price * expansions, so no allocation
    priced in distances beats it on that objective."""
    traces = workspace.test
    for price in (1e-2, 1e-3, 1e-4):
        best = oracle_outcome(traces, price, "nexp")
        for other_price in (1e-3, 1e-5):
            other = oracle_outcome(traces, other_price, "ndist")
            assert np.all(best.recall - price * best.nexp >=
                          other.recall - price * other.nexp - 1e-9)


def test_bracket_check_fails_only_on_gaps_a_closer_knob_could_fill():
    candidates = {"fixed": np.array([0.85, 0.90, 0.9489, 0.951, 0.96, 0.99, 0.995]),
                  "patience": np.array([0.958, 0.96, 0.97, 0.99]),
                  "coarse": np.array([0.90, 0.95, 0.9505, 0.99])}
    ladders = {"fixed": np.array([0.90, 0.9489, 0.951, 0.995]),  # 0.92: no closer knob
               "patience": np.array([0.96, 0.99]),               # 0.92 is out of range
               "coarse": np.array([0.90, 0.99])}                  # misses 0.95 and 0.9505
    targets = [0.92, 0.95]
    fields = bracket_fields(candidates["patience"], 0.92)
    assert not fields["target_in_range"] and fields["recall_range"] == [0.958, 0.99]
    assert not in_range((0.958, 0.99), 0.92)
    fixed = bracket_fields(candidates["fixed"], 0.92)
    assert fixed["target_in_range"] and fixed["bracket_knob_limit"]
    assert not bracket_fields(candidates["fixed"], 0.95)["bracket_knob_limit"]
    problems = _bracket_problems(ladders, candidates, targets, 0.003)
    assert len(problems) == 2 and all(p.startswith("coarse at") for p in problems)
    # after timing: the same rule on the records
    limit = dict(policy="fixed", target=0.92, bracket=bracket(ladders["fixed"], 0.92),
                 bracket_ok=False, **fixed)
    out = dict(policy="patience", target=0.92, bracket=None, bracket_ok=False, **fields)
    check_brackets([limit, out], 0.003)  # reported, not raised
    with pytest.raises(BracketError):
        check_brackets([dict(limit, bracket={"below": 0.02, "above": 0.009})], 0.003)
