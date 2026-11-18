"""Task IMP-A: the bound, depth and price families of the ablate step, and its row filter."""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.evaluate import Curve, at_target
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_bounds as B
from budget_beam.experiments import ablate_depth as D
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import ablate_floor as F
from budget_beam.experiments import ablate_rows as R
from budget_beam.experiments import variants as V
from budget_beam.policies import BudgetBeam
from conftest import estimates_outside

NEW = ("bb_exact", "bb_done", "price_need_m50", "price_need_p50")
SAMPLE = (0, 150, 400, 700, 1000, 1200)


def _row(workspace, name, **kw):
    ctx = R.Context(workspace, workspace.test.subset(workspace.half_a))
    a = next((a for a in R.ablations() if a.name == name), None) or R.Ablation(name, changed="", **kw)
    return ctx, R.build_row(ctx, a)


def test_bb_exact_stops_only_exact_queries_early_and_never_after_v1(workspace):
    traces = workspace.test.subset(workspace.half_a)
    _, exact = _row(workspace, "bb_exact")
    _, done = _row(workspace, "bb_done")
    v1 = BudgetBeam(workspace.config.search, workspace.models)
    knobs, rows = v1.ladder_knobs(), np.arange(len(traces))
    first_exact, first_done = B.exact_stop(traces), B.done_stop(traces)
    ratios = F.horizon_ratios(v1, traces)
    n_stages = traces.recall.shape[1]
    for i in SAMPLE:
        own = v1.stops(traces, knobs[i])
        se, sd = np.minimum(own, first_exact), np.minimum(own, first_done)
        assert np.array_equal(exact.curve.recall[i], traces.recall[rows, se])
        assert np.array_equal(done.curve.counts["ndist"][i], traces.ndist[rows, sd])
        assert np.all(se <= own) and np.all(sd <= se)
        early = se < own  # bb_exact stops a query before v1 does only where it is exact
        assert np.all(traces.recall[rows[early], se[early]] == 1.0)
        assert np.all(traces.recall[rows, sd] >= traces.recall[rows, own])
        later = first_done[:, None] <= np.arange(n_stages)[None, :]
        at_done = traces.recall[rows, first_done][:, None]
        assert np.all(np.where(later, traces.recall <= at_done, True))
        assert np.all(traces.recall[rows, first_done - 1][first_done > 0] < at_done[
            first_done > 0, 0])  # the first such checkpoint
        # a bound that never fires counts exactly v1's C++ model calls
        never = np.full(len(traces), n_stages - 1)
        live = _core.model_calls(v1.build(knobs[i]), traces.feats, traces.work)
        assert np.array_equal(B.bound_calls(ratios, own, never, knobs[i]), live)
        # where the bound stops a query it calls no model at that checkpoint
        calls = B.bound_calls(ratios, se, first_exact, knobs[i])
        assert np.all(calls <= live)
    assert exact.facts["bound"] and exact.facts["sees_future"]
    assert exact.facts["bound_rule"] == "exact" and done.facts["bound_rule"] == "done"


def test_price_need_with_a_zero_is_v1(workspace):
    traces = workspace.test.subset(workspace.half_a)
    _, zero = _row(workspace, "p0", family="price", kind="price", price_a=0.0)
    _, v1 = _row(workspace, "v1")
    assert np.array_equal(zero.curve.recall, v1.curve.recall)
    assert np.array_equal(zero.curve.counts["ndist"], v1.curve.counts["ndist"])
    for i in SAMPLE:
        assert zero.calls(i) == v1.calls(i)
    assert zero.facts["price_scale_p10"] == zero.facts["price_scale_p90"] == 1.0
    scale, m = B.price_scale(workspace.models, workspace.config.search, workspace.train,
                             traces, 0.5)
    n = B.need_at_first(workspace.models, workspace.config.search, traces)
    assert np.allclose(scale, np.exp(0.5 * (n.astype(np.float64) - m)), rtol=1e-6)
    train_n = B.need_at_first(workspace.models, workspace.config.search, workspace.train)
    assert m == float(np.median(train_n.astype(np.float64)))


def test_per_query_price_scale_in_the_live_loop_and_the_replay(workspace):
    """The live loop with a per-query price_scale stops where the offline thresholds
    and the C++ replay say; without one, the default path is unchanged."""
    ws, cfg = workspace, workspace.config
    pick = ws.half_a[:200]
    traces = ws.test.subset(pick)
    v1 = BudgetBeam(cfg.search, ws.models)
    scale, _ = B.price_scale(ws.models, cfg.search, ws.train, traces, 0.5)
    assert not np.allclose(scale, 1.0)
    queries = np.ascontiguousarray(ws.bundle.test[pick])
    for knob in v1.knobs()[::60]:
        policy = v1.build(knob)
        offline = B.priced_stops(v1, traces, knob, scale)
        replay = _core.replay(policy, traces.feats, traces.work, price_scale=scale)
        live = _core.search(ws.graph.core, queries, list(cfg.grid), policy, cfg.k, threads=1,
                            price_scale=scale)
        assert np.array_equal(offline, replay) and np.array_equal(offline, live["stop_stage"])
        ones = np.ones(len(traces), np.float32)
        plain = _core.replay(policy, traces.feats, traces.work)
        assert np.array_equal(plain, _core.replay(policy, traces.feats, traces.work,
                                                  price_scale=ones))
        assert np.array_equal(plain, v1.stops(traces, knob))
        assert np.array_equal(_core.model_calls(policy, traces.feats, traces.work),
                              _core.model_calls(policy, traces.feats, traces.work,
                                                price_scale=ones))
    with pytest.raises(ValueError, match="one value per query"):
        _core.replay(v1.build(1e-4), traces.feats, traces.work, price_scale=scale[:-1])


def test_knob_mix_reads_the_target_as_cost_at():
    rng = np.random.default_rng(0)
    recall = np.linspace(0.8, 1.0, 40)[:, None] + rng.uniform(-0.002, 0.002, (40, 300))
    ndist = np.exp(np.linspace(5, 8, 40))[:, None] * rng.uniform(0.5, 1.5, (40, 300))
    ndist[7] *= 3  # a dominated point: point 8 has more recall for less
    curve = Curve(recall, {"ndist": ndist})
    means = recall.mean(1)
    inside = (means[7] + means[8]) / 2  # between a dominated point and the next
    for t in (0.85, 0.9, 0.95, inside):
        mix = D.knob_mix(curve, t)
        lo, hi = mix["knobs"]
        assert np.isclose(mix["dist_at_target"], at_target(curve, t, "ndist"), rtol=1e-12)
        w = mix["weight_dist"]
        assert np.isclose((1 - w) * ndist[lo].mean() + w * ndist[hi].mean(),
                          mix["dist_at_target"], rtol=1e-12)
        w = mix["weight_recall"]
        mixed = (1 - w) * means[lo] + w * means[hi]
        if t == inside:  # priced at point 8 alone, whose recall is above the target
            assert lo == hi == 8 and not mix["recall_exact"] and mixed > t
        else:
            assert mix["recall_exact"] and np.isclose(mixed, t, rtol=0, atol=1e-12)
    assert D.knob_mix(curve, 0.5) is None


def _strip(r):
    return json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},
                      sort_keys=True, default=float)


def _on_disk(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): _strip(json.loads(p.read_text()))
            for p in sorted(folder.rglob("*.json"))}


def test_new_families_read_half_a_only_and_the_filter_keeps_every_other_record(
        workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(V, "N_BOOT", 200)
    monkeypatch.setattr(V, "ROWS", ("v1", "one_shot"))
    monkeypatch.setattr(AF, "uncommitted", lambda folders: [])  # tmp_path is not in git
    V.run_variants(workspace)
    names = ("v1", "one_shot", "h12", "one_shot_cap256", *NEW, AB.DEPTH)
    clean = AB.run_ablate(workspace, names)
    out = workspace.config.results_dir / "ablate"
    full = _on_disk(out)

    test = workspace.test
    poisoned = dataclasses.replace(test, recall=test.recall.copy(), feats=test.feats.copy(),
                                   list_recall=test.list_recall.copy(),
                                   work=test.work.copy())
    for array in (poisoned.recall, poisoned.feats, poisoned.list_recall):
        array[workspace.half_b] = np.nan
    poisoned.work[workspace.half_b] = 7
    bad = dataclasses.replace(workspace, test=poisoned)
    assert [_strip(r) for r in AB.run_ablate(bad, names)] == [_strip(r) for r in clean]
    assert _on_disk(out) == full

    rows = [r for r in clean if r["kind"] == "ablation"]
    assert len(rows) == (len(names) - 1) * 6
    for r in rows:
        assert r["query_set"] == "half_a" and not estimates_outside(r), r["row"]
        if r["row"] in B.BOUNDS:
            assert r["bound"] is True and r["family"] == "bound" and "bound" in r["changed"]
            assert "vs_v1" in r and "oracle_share_dist" in r
        if r["row"] in B.PRICE_A:
            assert r["family"] == "price" and r["price_a"] == B.PRICE_A[r["row"]]
    for t in D.TARGETS:
        rec = json.loads((out / "depth" / f"{t}.json").read_text())
        _check_depth(rec, rows, len(workspace.half_a))
    assert any(r["kind"] == "ablation_depth_group" for r in clean)

    # The filter: only the named rows are written; v1 is read and checked.
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    only = AB.run_ablate(workspace, only=["bb_done", AB.DEPTH])
    rewritten = {p for p in out.rglob("*.json") if stamps.get(p) != p.stat().st_mtime_ns}
    assert rewritten == ({out / "bb_done" / f"{t}.json" for t in workspace.config.curve_targets}
                         | {out / "depth" / f"{t}.json" for t in D.TARGETS}
                         | {out / "checks" / "filter_v1_match.json"})
    after = _on_disk(out)
    assert {k: v for k, v in after.items() if k != "checks/filter_v1_match.json"} == full
    check = json.loads((out / "checks" / "filter_v1_match.json").read_text())
    assert check["equal"] and check["n_compared"] == 6 and check["rows_run"] == ["bb_done",
                                                                                 AB.DEPTH]
    assert {r["row"] for r in only if r["kind"] == "ablation"} == {n for n in names
                                                                     if n != AB.DEPTH}
    poisoned_only = AB.run_ablate(bad, only=["bb_done", AB.DEPTH])
    assert [_strip(r) for r in poisoned_only] == [_strip(r) for r in only]

    repo = Path(__file__).resolve().parents[1]
    table = subprocess.run([sys.executable, str(repo / "scripts" / "ablate_table.py"),
                            workspace.config.name], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": str(repo / "python")})
    assert table.returncode == 0, table.stderr
    for text in ("bb_exact", "price_need_p50", "ablate depth", "filter_v1_match"):
        assert text in table.stdout

    # A v1 that differs from its committed record stops the step before it writes.
    path = out / "v1" / "0.95.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "dist_at_target": record["dist_at_target"] * 1.01}))
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    with pytest.raises(ValueError, match="differs"):
        AB.run_ablate(workspace, only=["bb_exact"])
    assert all(p.stat().st_mtime_ns == t for p, t in stamps.items())
    with pytest.raises(ValueError, match="no such rows"):
        AB.run_ablate(workspace, only=["nonsense"])


def _check_depth(rec: dict, rows: list[dict], n: int) -> None:
    """The groups partition half A and their weighted means give back the whole."""
    assert rec["reachable"] and rec["query_set"] == "half_a"
    groups = rec["groups"]
    assert [g["oracle_stages"][0] for g in groups] == list(D.EDGES)
    assert sum(g["n_queries"] for g in groups) == n
    assert np.isclose(sum(g["share_of_queries"] for g in groups), 1.0)
    t = rec["target"]
    for name, rule in rec["rules"].items():
        if not rule["in_range"]:
            continue
        dist = sum(g["share_of_queries"] * g["rules"][name]["dist_mean"] for g in groups
                   if g["n_queries"])
        assert np.isclose(dist, rule["dist_at_target"], rtol=1e-9)
        assert np.isclose(rec["whole"]["rules"][name]["dist_mean"], rule["dist_at_target"])
        if rule["recall_exact"]:
            assert np.isclose(rec["whole"]["rules"][name]["recall_mean"], t, rtol=0,
                              atol=D.RECALL_TOL)
    for name in D.CAPTURING:
        saving = sum(g["rules"][name]["saving_per_query"] or 0 for g in groups)
        assert np.isclose(saving, rec["whole"]["rules"][name]["saving_per_query"])
    v1 = next(r for r in rows if r["row"] == "v1" and r["target"] == t)
    assert np.isclose(rec["rules"]["v1"]["dist_at_target"], v1["dist_at_target"])
    assert np.isclose(rec["whole"]["rules"]["v1"]["captured_share"], v1["oracle_share_dist"][0])
