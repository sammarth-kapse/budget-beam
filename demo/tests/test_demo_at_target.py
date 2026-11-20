"""demo/at_target.py and demo/quiet_runs.py: a group read at the record's own operating
point. For all queries every estimate and interval must equal `evaluate`'s (the records'
code); for a subgroup the same two ladder points and weight are used, with the record's
draws restricted to the group; a timings file that disagrees with its records is refused."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from budget_beam.evaluate import Curve, Resamples, at_target, interval, speedup_at

from demo import at_target as AT
from demo.quiet_runs import QuietRuns, Source, SourceError

N, PASSES = 300, 3


def _curve(seed: int, scale: float, points: int = 9) -> Curve:
    """A ladder whose mean recall rises from about 0.85 to 0.99 with cost."""
    rng = np.random.default_rng(seed)
    level = np.linspace(0.85, 0.99, points)
    recall = np.clip(level[:, None] + rng.normal(0, 0.05, (points, N)), 0, 1)
    recall = np.round(recall * 10) / 10  # k = 10 steps
    ndist = (scale * np.exp(4 * level)[:, None] * rng.lognormal(0, 0.3, (points, N)))
    seconds = ndist[:, None, :] * 1e-7 * rng.lognormal(0, 0.05, (points, PASSES, N))
    return Curve(recall, {"ndist": ndist, "nexp": ndist / 20}, pass_seconds=seconds)


@pytest.fixture(scope="module")
def curves():
    return _curve(1, 30.0), _curve(2, 40.0), Resamples(N, PASSES, n_boot=1000)  # records


def _target(curve: Curve) -> float:
    means = curve.recall.mean(1)
    return float(np.round((means.min() + means.max()) / 2, 3))


@pytest.mark.parametrize("cost", ["ndist", "seconds"])
def test_all_queries_equal_the_records_code(curves, cost):
    ours, base, rs = curves
    t = _target(ours)
    got = AT.measure(ours, base, cost, t, rs)
    assert got["status"] == "available"
    assert got["mean"] == pytest.approx(at_target(ours, t, cost), rel=1e-12)
    assert got["denominator_mean"] == pytest.approx(at_target(base, t, cost), rel=1e-12)
    est, lo, hi = speedup_at(base, ours, t, cost, rs)
    assert (got["ratio"], got["low"], got["high"]) == pytest.approx((est, lo, hi), rel=1e-12)
    draws = AT.draw_values(ours, cost, t, rs)
    finite = np.isfinite(draws)
    assert np.allclose(draws[finite], at_target(ours, t, cost, rs)[finite], rtol=1e-12)


def test_a_group_is_read_at_the_same_points_and_weight(curves):
    ours, base, rs = curves
    t = _target(ours)
    members = np.arange(0, N, 3)
    a, b, w = AT.placement(ours.recall.mean(1), ours.point("ndist"), t)
    g = ours.counts["ndist"][:, members].mean(1)
    want = np.exp((1 - w) * np.log(g[a]) + w * np.log(g[b]))
    got = AT.measure(ours, base, "ndist", t, rs, members, len(members))
    assert got["mean"] == pytest.approx(want, rel=1e-12)
    assert got["points"] == {"ladder_index": [a, b], "weight": w}
    rec = ours.recall[:, members].mean(1)
    assert got["recall_mean"] == pytest.approx((1 - w) * rec[a] + w * rec[b])
    assert got["low"] is not None and got["low"] <= got["ratio"] <= got["high"]
    # the interval: the record's draws, only the group's drawn copies
    counts = np.rint(rs.weights * N)[:, members]
    weights = counts / counts.sum(1, keepdims=True)
    pa, pb, pw = AT.draw_placements(ours, "ndist", t, rs)
    qa, qb, qw = AT.draw_placements(base, "ndist", t, rs)
    gm = weights @ ours.counts["ndist"][:, members].T
    gb = weights @ base.counts["ndist"][:, members].T
    rows = np.arange(rs.n_boot)
    num = np.exp((1 - qw) * np.log(gb[rows, qa]) + qw * np.log(gb[rows, qb]))
    den = np.exp((1 - pw) * np.log(gm[rows, pa]) + pw * np.log(gm[rows, pb]))
    assert (got["ratio"], got["low"], got["high"]) == pytest.approx(
        interval(got["ratio"], num / den), rel=1e-12)


def test_small_groups_get_no_interval_and_misses_are_out_of_range(curves):
    ours, base, rs = curves
    t = _target(ours)
    few = AT.measure(ours, base, "seconds", t, rs, np.arange(5), 5)
    assert few["low"] is None and few["high"] is None and "interval_note" in few
    assert AT.measure(ours, base, "ndist", 0.999, rs)["status"] == "out_of_range"
    assert AT.placement([0.9, 0.9], [1.0, 2.0], 0.9) is None  # one frontier point only


def test_frontier_source_is_the_cheapest_point_at_or_above():
    # point 1 is dominated by point 2 (higher recall, cheaper): the frontier prices it at 2
    recall, cost = [0.90, 0.94, 0.96, 0.99], [10.0, 30.0, 20.0, 50.0]
    a, b, w = AT.placement(recall, cost, 0.95)
    assert (a, b) == (2, 2)  # 0.94 and 0.96 both priced by point 2
    a, b, w = AT.placement(recall, cost, 0.92)
    assert (a, b, w) == (0, 2, pytest.approx(0.5))


# ------------------------------------------------- sources: files, records, the check

def _records(tmp_path, monkeypatch, curves, corrupt=None):
    ours, base, rs = curves
    data, repo = tmp_path / "data", tmp_path / "repo"
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(data))
    picked = np.arange(N)[::-1] + 1000  # test indices, in the run's order
    arrays = {"picked": picked}
    meta = {"timings_id": "abc", "names": ["fixed", "budget_beam"], "git_sha": "sha1"}
    folder = repo / "results" / "fake" / "pareto"
    folder.mkdir(parents=True)
    t = _target(ours)
    for name, c in (("fixed", base), ("budget_beam", ours)):
        arrays[f"{name}.knobs"] = np.arange(len(c.recall), dtype=np.float64)
        for i in range(len(c.recall)):
            arrays.update({f"{name}.{i}.recall": c.recall[i],
                           f"{name}.{i}.pass_seconds": c.pass_seconds[i],
                           f"{name}.{i}.seconds": c.pass_seconds[i].min(0),
                           f"{name}.{i}.ndist": c.counts["ndist"][i],
                           f"{name}.{i}.nexp": c.counts["nexp"][i]})
        points = [{"knob": float(i), "recall_mean": float(r)}
                  for i, r in enumerate(c.recall.mean(1))]
        (folder / f"curve_{name}.json").write_text(json.dumps(
            {"timings_id": "abc", "git_sha": "sha1", "n_queries": N, "n_passes": PASSES,
             "points": points}))
        rec = {"target_in_range": True, "baseline": "fixed", "git_sha": "sha1",
               "dist_at_target": at_target(c, t, "ndist"),
               "ms_at_target": at_target(c, t, "seconds") * 1e3,
               "dist_speedup_vs_fixed": list(speedup_at(base, c, t, "ndist", rs)),
               "time_speedup": list(speedup_at(base, c, t, "seconds", rs))}
        if corrupt and name == "budget_beam":
            rec[corrupt] = rec[corrupt] * 1.001
        (folder / f"{t}_{name}.json").write_text(json.dumps(rec))
    (data / "fake").mkdir(parents=True)
    np.savez(data / "fake" / "pareto_timings.npz", meta=np.array(json.dumps(meta)), **arrays)
    cfg = SimpleNamespace(name="fake", curve_targets=(t,))
    return cfg, repo, t, picked


def test_quiet_runs_equal_the_records_and_read_groups(tmp_path, monkeypatch, curves):
    ours, base, rs = curves
    cfg, repo, t, picked = _records(tmp_path, monkeypatch, curves)
    quiet = QuietRuns(cfg, repo)
    every = quiet.block(t, "budget_beam", None)
    assert every["status"] == "available" and every["time"]["status"] == "available"
    assert every["time"]["ratio"] == pytest.approx(speedup_at(base, ours, t, "seconds", rs)[0])
    assert quiet.summary()["status"] == "equal" and quiet.summary()["values_checked"] == 8
    members = sorted(int(i) for i in picked[:40])  # test indices, not positions
    group = quiet.block(t, "budget_beam", members)
    pos = np.arange(40)
    want = AT.measure(ours, base, "ndist", t, rs, pos, 40)
    assert group["dist"]["ratio"] == pytest.approx(want["ratio"], rel=1e-12)
    assert group["n"] == 40 and group["source"]["step"] == "pareto"
    assert quiet.block(t, "fixed", members)["reference"]
    assert quiet.block(t, "fixed_matched", members)["status"] == "not_a_curve"
    assert quiet.block(t, "one_shot", members)["status"] == "no_record"


@pytest.mark.parametrize("field", ["ms_at_target", "dist_at_target"])
def test_a_record_that_differs_stops_the_run(tmp_path, monkeypatch, curves, field):
    cfg, repo, t, _ = _records(tmp_path, monkeypatch, curves, corrupt=field)
    with pytest.raises(RuntimeError, match="differs from the committed record"):
        QuietRuns(cfg, repo).block(t, "budget_beam", None)


def test_timings_from_another_run_are_refused(tmp_path, monkeypatch, curves):
    cfg, repo, t, _ = _records(tmp_path, monkeypatch, curves)
    path = repo / "results" / "fake" / "pareto" / "curve_budget_beam.json"
    rec = json.loads(path.read_text())
    path.write_text(json.dumps({**rec, "timings_id": "other"}))
    with pytest.raises(SourceError, match="another run"):
        Source(cfg, repo, "pareto").curve("budget_beam")
    got = QuietRuns(cfg, repo).block(t, "budget_beam", None)
    assert got["status"] == "unavailable" and "another run" in got["reason"]
