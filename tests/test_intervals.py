"""Bootstrap intervals: an estimate always lies inside its own interval, and
draws in which a curve misses the target are never silently dropped (F1)."""
import numpy as np

from budget_beam.evaluate import (Curve, Resamples, interval, paired_ratio_ci, reach_share,
                                  speedup_at, verdict)


def _inside(result, point):
    assert result is not None and result[0] == point
    _, lo, hi = result
    assert (lo is None and hi is None) or lo <= point <= hi


def test_an_estimate_always_lies_inside_its_interval():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        n = int(rng.integers(1, 300))
        boots = rng.lognormal(rng.normal(0, 1), rng.uniform(0.01, 2), n)
        boots[rng.random(n) < rng.choice([0.0, 0.01, 0.2, 0.9])] = np.nan
        if rng.random() < 0.3:  # a step statistic: the estimate at the lowest value
            boots = np.floor(boots * 2) / 2
        point = float(rng.choice([np.nanmin(boots) if np.isfinite(boots).any() else 1.0,
                                  rng.lognormal(0, 3)]))
        _inside(interval(point, boots), point)


def test_undefined_draws_widen_the_interval_until_it_is_unbounded():
    boots = np.linspace(1.0, 2.0, 1000)
    _, lo, hi = interval(1.5, boots)
    assert np.isclose(lo, np.percentile(boots, 2.5)) and np.isclose(hi, np.percentile(boots, 97.5))
    few = boots.copy()
    few[::100] = np.nan  # 10 of 1000 undefined: kept as unknown values at both ends
    _, lo_few, hi_few = interval(1.5, few)
    finite = few[np.isfinite(few)]
    assert lo_few < np.percentile(finite, 2.5) and hi_few > np.percentile(finite, 97.5)
    many = boots.copy()
    many[::20] = np.nan  # 5% undefined: no bound can be given
    assert interval(1.5, many) == (1.5, None, None)
    assert interval(float("nan"), boots) is None
    assert verdict((0.8, None, None)) == "unknown"


def test_a_curve_ending_at_the_target_gets_no_interval_above_its_estimate():
    """The F1 case: Budget Beam's last point sat exactly at 0.99 on NSG, so in
    about half of the draws it missed 0.99, and the draws that reached it were
    the easy ones; the kept draws put the interval wholly above the estimate."""
    rng = np.random.default_rng(0)
    n = 2500
    level = np.array([0.95, 0.97, 0.98, 0.9896, 0.99])
    order = rng.permutation(n)  # the queries still missing one neighbour, nested
    recall = np.ones((5, n))
    for i, r in enumerate(level):
        recall[i, order[: int(round((1 - r) * n * 10))]] = 0.9
    assert np.allclose(recall.mean(1), level)
    scale = rng.uniform(0.5, 1.5, (1, n))
    # ours is cheaper than base until its last, steep step (price 0 on NSG)
    ours = Curve(recall, {"ndist": np.array([0.8, 1.0, 1.3, 1.7, 3.3])[:, None] * scale})
    base = Curve(np.vstack([recall, np.ones((1, n))]),
                 {"ndist": np.array([1.0, 1.3, 1.7, 2.2, 2.4, 4.0])[:, None] * scale})
    rs = Resamples(n, 1, n_boot=400, seed=1)
    assert 0.2 < reach_share(ours, 0.99, rs) < 0.8
    assert reach_share(base, 0.99, rs) == 1.0
    result = speedup_at(base, ours, 0.99, "ndist", rs)
    _inside(result, result[0])
    assert result[1] is None  # too many draws miss 0.99 for any bound
    _inside(speedup_at(base, ours, 0.97, "ndist", rs), speedup_at(base, ours, 0.97, "ndist", rs)[0])


def test_paired_ratio_interval_holds_its_estimate():
    rng = np.random.default_rng(2)
    base, ours = rng.lognormal(0, 2, 50), rng.lognormal(0, 2, 50)
    out = paired_ratio_ci(base, ours)
    _inside(out, out[0])
