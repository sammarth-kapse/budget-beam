"""Task IMP-B: the signal and final rows of the ablate step, and their verdicts."""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_cohesion as CO
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import ablate_final as FN
from budget_beam.experiments import ablate_rows as R
from budget_beam.experiments import ablate_signal as SG
from budget_beam.experiments import ablate_verdicts as AV
from budget_beam.experiments import ablate_zero as Z
from budget_beam.experiments import variants as V
from budget_beam.model.gbdt import FlatForest, fit_forest
from budget_beam.model.train import needed_log2_list
from conftest import estimates_outside

REPO = Path(__file__).resolve().parents[1]


def _ctx(ws):
    return R.Context(ws, ws.test.subset(ws.half_a))


def _row(ws, name):
    a = R.signal_zero() if name == SG.ZERO else next(a for a in R.ablations() if a.name == name)
    return R.build_row(_ctx(ws), a)


def test_out_rows_are_the_rows_the_kernel_reads(any_workspace):
    """GraphIndex.adj is the array the C++ graph views (int32, C-contiguous, so the
    binding copies nothing); OutRows cuts each row at its first -1 as Searcher::expand
    does, and reading it changes no search."""
    ws = any_workspace
    adj = ws.graph.adj
    assert adj.dtype == np.int32 and adj.flags["C_CONTIGUOUS"]
    queries = np.ascontiguousarray(ws.bundle.test[:20])
    before = _core.trace(ws.graph.core, queries, list(ws.config.grid), ws.config.k, 1)
    rows = CO.OutRows.of(ws.graph)
    rows.values(ws.test.ids[:20])
    after = _core.trace(ws.graph.core, queries, list(ws.config.grid), ws.config.k, 1)
    assert all(np.array_equal(before[f], after[f]) for f in ("ids", "dists", "work", "feats"))
    for u in (0, 7, len(adj) - 1):
        stored = adj[u]
        cut = stored[:int(np.argmax(stored < 0)) if (stored < 0).any() else len(stored)]
        assert np.array_equal(rows.rows[u][:rows.degree[u]], cut)
    late = CO.OutRows.from_adj(np.array([[1, -1, 2], [0, 2, -1], [0, 1, 2]], np.int32))
    assert late.copied and late.rows[0].tolist() == [1, -1, -1]
    assert late.degree.tolist() == [1, 2, 3] and late.indeg.tolist() == [2, 2, 1]


def test_cohesion_values_by_hand():
    adj = np.array([[1, 2, -1], [0, -1, -1], [3, -1, -1], [2, 0, 1], [4, -1, -1]], np.int32)
    rows = CO.OutRows.from_adj(adj)
    ids = np.array([[[0, 1, 2], [0, 3, 4]]], np.int32)  # one query, two checkpoints, k = 3
    v, comparisons = rows.values(ids)
    # stage 0: 0->1, 0->2, 1->0 inside; 2's row holds 3 only
    assert v[0, 0, :4].tolist() == [3, 3, 2, 0]
    # stage 1: 3->0 inside; 4's self-loop is not an edge; new 3 is in 2's row, 4 in none
    assert v[0, 1, :4].tolist() == [1, 1, 0, 1]
    indeg = rows.indeg  # [2, 2, 2, 1, 0]
    assert np.isclose(v[0, 0, 4], np.log1p(indeg[0]))
    assert np.isclose(v[0, 1, 5], np.log1p(indeg[[0, 3, 4]].mean()))
    # scans: stage 0 (2+1+1)*3; stage 1 (2+3+1)*3 + (2+1+1)*2 new members
    assert comparisons == ((2 + 1 + 1) * 3 + (2 + 3 + 1) * 3 + (2 + 1 + 1) * 2) / 2


def test_profile_values_by_hand():
    ids = np.array([[[5, 6, 7, 8], [5, 9, 7, 8], [5, 9, 7, 8], [4, 9, 7, 8]]], np.int32)
    d = np.array([[[1, 2, 3, 4]] * 4], np.float32)
    feats = np.zeros((1, 4, 21), np.float32)
    traces = dataclasses.replace(_toy(feats), ids=ids, dists=d)
    v = SG.profile_values(traces)
    assert np.allclose(v[0, :, :3], [3 / 4, 2 / 4, 3 / 4])
    assert v[0, :, 3].tolist() == [1, 2, 0, 1]        # best rank of a new member, 0 if none
    assert v[0, :, 4].tolist() == [4, 1, 0, 1]        # new members in ranks 1-5
    assert v[0, :, 6].tolist() == [0, 1, 2, 0]        # checkpoints since rank 1 changed


def _toy(feats):
    from budget_beam.traces import Traces
    n, S = feats.shape[:2]
    return Traces(feats, np.zeros((n, S, 4), np.int32), np.zeros((n, S, 4), np.float32),
                  np.ones((n, S, 2), np.uint32), np.zeros((n, S), np.float32))


def test_profile_and_cohesion_are_unchanged_by_permuting_queries(any_workspace):
    ws = any_workspace
    traces = ws.train.subset(np.arange(300))
    perm = np.random.default_rng(3).permutation(len(traces))
    shuffled = traces.subset(perm)
    assert np.array_equal(SG.profile_values(shuffled), SG.profile_values(traces)[perm])
    rows = CO.OutRows.of(ws.graph)
    (a, ca), (b, cb) = rows.values(traces.ids), rows.values(shuffled.ids)
    assert np.array_equal(b, a[perm]) and np.isclose(ca, cb)
    assert np.any(a[:, :, 1] > 0)  # edges inside the top-k do occur


def test_need_feat_uses_no_in_fold_prediction_on_training_queries(workspace):
    ws = workspace
    train, grid = ws.train, ws.config.grid

    class Memo:  # a "forest" that answers 1 for any row it was fitted on
        def __init__(self, x):
            self.seen = {r.tobytes() for r in x}

        def predict(self, x):
            return np.array([float(r.tobytes() in self.seen) for r in x])

    calls = []
    memo, fold = SG.oof_need(train, grid, "sklearn", {},
                             fit=lambda x, y, b, **p: calls.append(len(x)) or Memo(x))
    assert len(calls) == SG.NEED_FOLDS and np.all(memo == 0)
    assert np.ptp(np.bincount(fold, minlength=SG.NEED_FOLDS)) <= 1
    pred, fold = SG.oof_need(train, grid, ws.config.backend, dict(ws.config.model))
    x, y = train.feats[:, 0], needed_log2_list(train, grid)
    f = fold == 2
    refit = fit_forest(x[~f], y[~f], ws.config.backend, **ws.config.model)
    assert np.array_equal(pred[f], refit.predict(x[f]))
    assert not np.array_equal(pred, ws.models.need.predict(x))  # not the in-fold model
    sig = _ctx(ws).signal("need_feat")
    col = SG.change_columns()
    assert np.array_equal(sig.train.feats[:, 0, col[0]], pred.astype(np.float32))
    half_a = ws.test.subset(ws.half_a)
    assert np.array_equal(sig.half_a.feats[:, 5, col[0]],
                          ws.models.need.predict(half_a.feats[:, 0]).astype(np.float32))
    assert np.all(sig.half_a.feats[:, :, col[1:]] == 0)
    other = [c for c in range(21) if c not in col]
    assert np.array_equal(sig.half_a.feats[:, :, other], half_a.feats[:, :, other])
    assert sig.facts["signal_columns"]["dk_drop"] == "need_log2@checkpoint0"


def test_zero_columns_equal_no_change(workspace):
    zero, base = _row(workspace, SG.ZERO), _row(workspace, "no_change")
    assert np.array_equal(zero.curve.recall, base.curve.recall)
    assert np.array_equal(zero.curve.counts["ndist"], base.curve.counts["ndist"])
    assert zero.calls(500) == base.calls(500)
    assert set(zero.facts["signal_columns"].values()) == {"0"}


def test_p_final_with_a_constant_score_stops_every_query_at_one_checkpoint(workspace):
    ws = workspace
    traces = ws.test.subset(ws.half_a)
    const = FlatForest(np.array([-1], np.int32), np.zeros(1), np.array([-1], np.int32),
                       np.array([-1], np.int32), np.array([0.25]), np.ones(1, np.uint8),
                       np.array([0], np.int32))
    row = FN.final_row("c", ws.config.search, ws.models, const, traces, "default", {})
    stops = row.spec.stops
    for knob in row.spec.ladder_knobs()[::200]:
        assert np.all(stops(traces, knob) == 0)
    assert np.all(row.curve.counts["ndist"] == row.curve.counts["ndist"][:1])
    assert len(row.spec.ladder_knobs()) == FN.N_KNOBS
    labels = FN.final_labels(ws.train)
    assert np.all(labels[:, -1] == 1) and np.all(np.diff(labels, axis=1) >= 0)


def test_sample_weight_none_is_the_unweighted_fit(workspace):
    x, y = workspace.train.feats[:, 0], needed_log2_list(workspace.train, workspace.config.grid)
    plain = fit_forest(x, y, "sklearn")
    assert R.same_forest(plain, fit_forest(x, y, "sklearn", sample_weight=None))
    assert not R.same_forest(plain, fit_forest(x, y, "sklearn",
                                               sample_weight=np.where(y > y.mean(), 8.0, 1.0)))


def _strip(r):
    return json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},
                      sort_keys=True, default=float)


def _on_disk(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): _strip(json.loads(p.read_text()))
            for p in sorted(folder.rglob("*.json"))}


NEW = ("need_feat", "profile_h1", "cohesion", "one_shot_cohesion", "one_shot_cap256_profile",
       "p_final_w8")


def test_signal_rows_read_half_a_only_and_check_no_change(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(V, "N_BOOT", 200)
    monkeypatch.setattr(V, "ROWS", ("v1", "one_shot"))
    monkeypatch.setattr(AF, "uncommitted", lambda folders: [])  # tmp_path is not in git
    monkeypatch.setattr(Z, "uncommitted", lambda folders: [])
    monkeypatch.setattr(Z, "committed_in", lambda path: None)
    V.run_variants(workspace)
    names = ("v1", "one_shot", "no_change", "one_shot_cap256", *NEW)
    clean = AB.run_ablate(workspace, names)
    out = workspace.config.results_dir / "ablate"
    check = json.loads((out / "checks" / "signal_zero_match.json").read_text())
    assert check["equal"] and check["against"] == "this run" and check["n_compared"] == 6
    assert not (out / SG.ZERO).exists()

    test = workspace.test
    poisoned = dataclasses.replace(test, recall=test.recall.copy(), feats=test.feats.copy(),
                                   list_recall=test.list_recall.copy(), ids=test.ids.copy(),
                                   dists=test.dists.copy(), work=test.work.copy())
    for array in (poisoned.recall, poisoned.feats, poisoned.list_recall, poisoned.dists):
        array[workspace.half_b] = np.nan
    poisoned.ids[workspace.half_b] = 3
    poisoned.work[workspace.half_b] = 7
    bad = dataclasses.replace(workspace, test=poisoned)
    assert [_strip(r) for r in AB.run_ablate(bad, names)] == [_strip(r) for r in clean]

    rows = [r for r in clean if r["kind"] == "ablation"]
    for r in rows:
        assert r["query_set"] == "half_a" and not estimates_outside(r), r["row"]
        if r["row"] in NEW and r["family"] == SG.FAMILY:
            assert "vs_no_change" in r and "signal_columns" in r
        if r["row"] == "cohesion":
            assert r["id_comparisons_per_checkpoint_half_a"] > 0
        if r["row"] == "p_final_w8":
            assert r["family"] == FN.FAMILY and "vs_no_change" not in r
            assert r["final_weight_label0"] == 8.0 and r["gbdt"]["n_estimators"] == 30
        if r["row"] == "profile_h1":
            assert r["horizons"] == [1]
        if r["row"] == "one_shot_cap256_profile":
            assert r["max_list"] == 256 and not r["cached_model"]

    # The filter: only the named rows are written; the zero row is checked against the
    # records on disk ("committed": the git check is patched out in tmp_path).
    full = _on_disk(out)
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    AB.run_ablate(workspace, only=["profile_h1"])
    rewritten = {p for p in out.rglob("*.json") if stamps.get(p) != p.stat().st_mtime_ns}
    assert rewritten == ({out / "profile_h1" / f"{t}.json"
                          for t in workspace.config.curve_targets}
                         | {out / "checks" / n for n in ("filter_v1_match.json",
                                                         "signal_zero_match.json")})
    after = _on_disk(out)
    rows_only = lambda d: {k: v for k, v in d.items() if not k.startswith("checks/")}  # noqa: E731
    assert rows_only(after) == rows_only(full)
    check = json.loads((out / "checks" / "signal_zero_match.json").read_text())
    assert check["against"] == "committed" and check["equal"]

    path = out / "no_change" / "0.95.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "dist_at_target": record["dist_at_target"] * 1.01}))
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    with pytest.raises(ValueError, match="zero-column row"):
        AB.run_ablate(workspace, only=["need_feat"])
    assert all(p.stat().st_mtime_ns == t for p, t in stamps.items())

    table = subprocess.run([sys.executable, str(REPO / "scripts" / "ablate_table.py"),
                            "--verdicts", "--experiments", workspace.config.name],
                           capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": str(REPO / "python")})
    assert table.returncode == 0, table.stderr
    assert "ablate verdicts" in table.stdout and "p_final_w8" in table.stdout
    assert "ablate twins" in table.stdout


def _rec(comp, v1, dist=100.0):
    return {"vs_no_change": comp, "vs_v1": v1, "dist_at_target": dist}


def test_verdict_rules():
    win, tie, loss = [1.05, 1.02, 1.08], [1.01, 0.99, 1.03], [0.95, 0.92, 0.98]
    small = [1.02, 1.01, 1.03]  # excludes 1 but below the 1.03 estimate
    both = lambda c, v: {t: _rec(c, v) for t in AV.TARGETS}  # noqa: E731
    f = "vs_no_change"
    assert AV.verdict({"a": both(win, win), "b": both(win, win), "c": both(tie, tie)},
                      f)["verdict"] == "PASS-A"
    # one experiment with an interval wholly below 1 (here vs_v1) blocks PASS-A
    out = AV.verdict({"a": both(win, win), "b": both(win, win), "c": both(tie, loss)}, f)
    assert out["verdict"] == "EFFECT" and out["direction"] == "+"
    assert AV.verdict({"a": both(small, win), "b": both(small, win)}, f)["verdict"] == "EFFECT"
    assert AV.verdict({"a": both(win, tie), "b": both(win, win)}, f)["verdict"] == "EFFECT"
    out = AV.verdict({"a": both(loss, loss), "b": both(loss, tie)}, f)
    assert out["verdict"] == "EFFECT" and out["direction"] == "-"
    mixed = {"a": {0.95: _rec(win, win), 0.97: _rec(loss, win)}, "b": both(win, win)}
    assert AV.verdict(mixed, f)["verdict"] == "DROP"
    assert AV.verdict({"a": both(win, win), "b": {}}, f)["verdict"] == "DROP"
    unbounded = [1.2, None, None]
    assert AV.verdict({"a": both(unbounded, win), "b": both(win, win)}, f)["verdict"] == "DROP"
