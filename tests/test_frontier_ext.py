"""Task IMP-C2: the frontier_plus values (bb/frontier_ext.h) and their signal rows."""
import dataclasses
import json

import numpy as np
import pytest

from budget_beam import _core
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import ablate_frontier as FX
from budget_beam.experiments import ablate_rows as R
from budget_beam.experiments import ablate_signal as SG
from budget_beam.experiments import ablate_verdicts as AV
from budget_beam.experiments import ablate_zero as Z
from budget_beam.experiments import variants as V
from conftest import estimates_outside

FIELDS = ("feats", "ids", "dists", "work")


def _trace(ws, queries, threads, **kw):
    return _core.trace(ws.graph.core, np.ascontiguousarray(queries, np.float32),
                       list(ws.config.grid), ws.config.k, threads, **kw)


def _bits(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def test_default_trace_is_unchanged_by_the_option_and_ext_ignores_threads(any_workspace):
    ws = any_workspace
    queries = ws.bundle.test[:60]
    plain = _trace(ws, queries, 1)
    off = _trace(ws, queries, 1, ext=False)
    one, four = _trace(ws, queries, 1, ext=True), _trace(ws, queries, 4, ext=True)
    assert set(plain) == set(off) == {*FIELDS, "secs"} and "ext" not in plain
    assert set(one) == {*FIELDS, "ext"}  # no clock in the ext trace
    for f in FIELDS:
        assert _bits(plain[f], off[f]) and _bits(plain[f], one[f]) and _bits(one[f], four[f])
    assert one["ext"].shape == (60, len(ws.config.grid), _core.NUM_EXT)
    assert _bits(one["ext"], four["ext"])
    # tracing with the option leaves the next default trace as it was
    assert all(_bits(plain[f], _trace(ws, queries, 2)[f]) for f in FIELDS)
    assert len(FX.NAMES) == _core.NUM_EXT == 7


def _scored(ws, query, L):
    """Every base-layer node a search at list size L scored: the first node it expands
    (the entry) and each expanded node's out-row up to its first -1. By the order
    property this is the staged search's scored set at the checkpoint L."""
    order = _core.expansion_order(ws.graph.core, query, L, ws.config.k)
    adj = ws.graph.adj
    nodes = {order[0]}
    for u in order:
        row = adj[u]
        cut = int(np.argmax(row < 0)) if (row < 0).any() else len(row)
        nodes.update(int(v) for v in row[:cut])
    return np.array(sorted(nodes), np.int64)


def test_ext_equals_a_brute_force_count(any_workspace):
    ws = any_workspace
    k, grid = ws.config.k, list(ws.config.grid)
    queries = np.ascontiguousarray(ws.bundle.test[:12], np.float32)
    out = _trace(ws, queries, 1, ext=True)
    flat = ws.graph.max_level == 0
    checked = np.zeros(7, np.int64)
    for i, q in enumerate(queries):
        for s, L in enumerate(grid):
            nodes = _scored(ws, q, L)
            d = _core.kernel_distances(q, ws.bundle.base, nodes)
            order = np.lexsort((nodes, d.view(np.uint32)))  # the kernel's strict order
            d, nodes = d[order], nodes[order]
            assert np.array_equal(nodes[:k], out["ids"][i, s]), (i, s)
            if flat:
                assert len(nodes) == out["work"][i, s, 0]
            dk = d[k - 1]
            n = min(L, len(d))
            pile = d[n:]
            counts = [(d <= dk * np.float32(b)).sum() - k for b in (1.05, 1.2, 1.5)]
            counts += [(pile <= dk * np.float32(b)).sum() for b in (1.1, 1.5)]
            got = np.rint(np.expm1(out["ext"][i, s, :5].astype(np.float64))).astype(np.int64)
            assert got.tolist() == counts, (i, s)
            assert np.allclose(out["ext"][i, s, :5], np.log1p(np.array(counts, np.float32)),
                               rtol=1e-6)
            scale = max(dk, np.float32(1e-6))
            ranks = [d[min(2 * k, n) - 1] / scale, d[min(4 * k, n) - 1] / scale]
            assert out["ext"][i, s, 5:].tolist() == np.array(ranks, np.float32).tolist()
            checked += np.array(counts + [1, 1]) > 0
    # every count is non-zero somewhere, so a value that is always 0 would fail
    assert np.all(checked > 0), checked


def test_frontier_close_is_the_same_count_at_its_band(workspace):
    """The 5% / 20% / 50% counts use frontier_close's rule, so they bracket it."""
    out = _trace(workspace, workspace.bundle.test[:80], 1, ext=True)
    fc = out["feats"][:, :, list(_core.feature_names()).index("frontier_close")]
    assert np.all(out["ext"][:, :, 0] <= fc) and np.all(fc <= out["ext"][:, :, 1])
    assert np.all(out["ext"][:, :, 3] <= fc)            # pile within 10% <= all within 10%
    assert np.all(out["ext"][:, :, 4] <= out["ext"][:, :, 2])
    assert np.all(out["ext"][:, :, 5] >= 1) and np.all(out["ext"][:, :, 6] >= out["ext"][:, :, 5])


def test_a_cache_that_differs_from_the_default_traces_is_refused(workspace):
    ws = workspace
    half_a = ws.test.subset(ws.half_a)
    _, v_a, facts = FX.ext_values(ws, ws.train, half_a)
    assert v_a.shape == (len(ws.half_a), len(ws.config.grid), 7)
    assert facts["ext_traces_equal_default"] == list(FIELDS)
    other = dataclasses.replace(half_a, dists=half_a.dists.copy())
    other.dists[0, 0, 0] = np.nextafter(other.dists[0, 0, 0], np.float32(np.inf))
    with pytest.raises(ValueError, match="differs from the default traces in"):
        FX.ext_values(ws, ws.train, other)
    sig = R.Context(ws, half_a).signal("frontier_plus")
    cols = SG.change_columns()
    assert np.array_equal(sig.half_a.feats[:, :, cols], v_a.astype(np.float32))
    rest = [c for c in range(_core.NUM_FEATURES) if c not in cols]
    assert np.array_equal(sig.half_a.feats[:, :, rest], half_a.feats[:, :, rest])
    assert list(sig.facts["signal_columns"].values()) == list(FX.NAMES)


ROWS = ("frontier_plus", "frontier_plus_h1", "one_shot_frontier_plus",
        "one_shot_cap256_frontier_plus")


def _strip(r):
    return json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},
                      sort_keys=True, default=float)


def test_frontier_plus_rows_read_half_a_only(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(V, "N_BOOT", 200)
    monkeypatch.setattr(V, "ROWS", ("v1", "one_shot"))
    monkeypatch.setattr(AF, "uncommitted", lambda folders: [])
    monkeypatch.setattr(Z, "uncommitted", lambda folders: [])
    monkeypatch.setattr(Z, "committed_in", lambda path: None)
    V.run_variants(workspace)
    names = ("v1", "one_shot", "no_change", "one_shot_cap256", *ROWS)
    clean = AB.run_ablate(workspace, names)
    rows = {(r["row"], r["target"]): r for r in clean if r["kind"] == "ablation"}
    for name in ROWS:
        for t in workspace.config.curve_targets:
            r = rows[name, t]
            assert r["family"] == SG.FAMILY and "vs_no_change" in r and not estimates_outside(r)
            assert r["query_set"] == "half_a" and r["ext_values"] == list(FX.NAMES)
    assert rows["frontier_plus_h1", 0.95]["horizons"] == [1]
    assert rows["one_shot_cap256_frontier_plus", 0.95]["max_list"] == 256

    # Half B poisoned in the test traces and in the bundle's query vectors, the ext
    # caches removed so both are traced again: no record changes.
    for split in ("train", "half_a"):
        FX.ext_path(workspace, split).unlink()
    test = workspace.test
    poisoned = dataclasses.replace(test, recall=test.recall.copy(), feats=test.feats.copy(),
                                   list_recall=test.list_recall.copy(), ids=test.ids.copy(),
                                   dists=test.dists.copy(), work=test.work.copy())
    for array in (poisoned.recall, poisoned.feats, poisoned.list_recall, poisoned.dists):
        array[workspace.half_b] = np.nan
    poisoned.ids[workspace.half_b] = 3
    poisoned.work[workspace.half_b] = 7
    vectors = workspace.bundle.test.copy()
    vectors[workspace.half_b] = np.nan
    bad = dataclasses.replace(workspace, test=poisoned,
                              bundle=dataclasses.replace(workspace.bundle, test=vectors))
    assert [_strip(r) for r in AB.run_ablate(bad, names)] == [_strip(r) for r in clean]
    assert all(FX.ext_path(workspace, s).exists() for s in ("train", "half_a"))

    verdicts = {r["row"]: r for r in AV.verdict_records(workspace.config.results_dir.parent,
                                                        (workspace.config.name,))
                if r["kind"] == "ablation_verdict"}
    assert {"frontier_plus", "frontier_plus_h1", "one_shot_frontier_plus"} <= verdicts.keys()
    twins = [r for r in AV.verdict_records(workspace.config.results_dir.parent,
                                           (workspace.config.name,))
             if r["kind"] == "ablation_twins" and r["row"] == "frontier_plus"]
    assert twins and twins[0]["best_twin"] in ("one_shot_frontier_plus",
                                               "one_shot_cap256_frontier_plus", None)
