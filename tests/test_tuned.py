"""Task V3: the tuned rows (grid10, cap256 and their one_shot rivals) through the pareto
and disk views, beside the default rows and without touching them."""
import hashlib
import json

import numpy as np
import pytest

from budget_beam import cli, records
from budget_beam.config import data_dir
from budget_beam.evaluate import Curve, Resamples
from budget_beam.experiments import estimate, ladders
from budget_beam.experiments.ladders import plan_ladders
from budget_beam.experiments.tuned import run_tuned_disk, run_tuned_pareto
from budget_beam.experiments.tuned_rows import CAP, TUNED, grid10_test, tuned_rows
from budget_beam.experiments.variants import grid10_search, grid10_traces
from budget_beam.ssd import RECORD
from budget_beam.views import latency_at, latency_ratio
from conftest import UNIT_BRACKET, estimates_outside


def test_latency_percentiles_are_numpy_percentiles_of_each_draw():
    rng = np.random.default_rng(0)
    n, passes = 97, 3
    curve = Curve(np.full((2, n), 0.95), pass_seconds=rng.exponential(1.0, (2, passes, n)))
    rs = Resamples(n, passes, n_boot=40, seed=2)
    for q in (99.0, 99.9, 50.0):
        got = rs.time_percentiles(lambda p: curve.pass_seconds[:, p].min(1), q)
        for b in range(0, 40, 7):
            drawn = [r for r in range(passes) if rs.masks[b] >> r & 1]
            counts = np.rint(rs.weights[b] * n).astype(int)
            fastest = curve.pass_seconds[:, drawn].min(1)
            want = [np.percentile(np.repeat(fastest[i], counts), q) for i in range(2)]
            assert np.allclose(got[b], want)


def test_latency_ratio_of_a_scaled_curve_is_exact():
    rng = np.random.default_rng(1)
    recall = np.clip(np.linspace(0.90, 0.99, 5)[:, None] + rng.normal(0, 0.02, (5, 300)), 0, 1)
    seconds = rng.uniform(1e-5, 5e-5, (5, 3, 300)) * np.linspace(1, 3, 5)[:, None, None]
    base, ours = Curve(recall, pass_seconds=seconds), Curve(recall, pass_seconds=2 * seconds)
    rs = Resamples(300, 3, n_boot=60)
    for q in (99.0, 99.9):
        assert np.allclose(latency_ratio(base, ours, q, 0.95, rs), 2.0)
    assert latency_ratio(base, ours, 99.0, 0.999, rs) is None  # off the curve
    whole_pass = Curve(recall, pass_means=seconds.mean(2))
    assert latency_at(whole_pass, 99.0, 0.95) is None
    assert latency_ratio(base, whole_pass, 99.0, 0.95, rs) is None


def _digest(folder) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.iterdir()) if p.is_file()}


def test_tuned_rows_cap_at_256_and_use_their_own_grid(workspace):
    folder = data_dir() / workspace.config.name
    before = _digest(folder)
    rows, facts = tuned_rows(workspace)
    assert list(rows)[: len(workspace.config.policies)] == list(workspace.config.policies)
    assert set(rows) == set(workspace.config.policies) | set(TUNED)
    # no default cache is written or changed: new files live in tuned/ and variants/ only
    assert _digest(folder) == before
    traces_b = workspace.test.subset(workspace.half_b)
    for name in ("cap256", "one_shot_cap256"):
        spec, test = rows[name]
        assert test is workspace.test
        stops = [spec.stop_lists(traces_b, knob) for knob in spec.ladder_knobs()]
        assert max(int(s.max()) for s in stops) == CAP
    # one_shot_cap256 finishes in one plain stage to at most 256; cap256 keeps the grid
    # (its policy stops at 256, as `budget_beam: {max_list: 256}` does)
    assert rows["one_shot_cap256"][0].schedule(0.0) == [workspace.config.grid[0], CAP]
    v1, cap = rows["budget_beam"][0], rows["cap256"][0]
    for knob in v1.ladder_knobs()[::97]:  # the cap only ends searches that pass 256
        a, b = v1.stop_lists(traces_b, knob), cap.stop_lists(traces_b, knob)
        assert np.array_equal(np.minimum(a, CAP), b)
    one_shot, capped = rows["one_shot"][0], rows["one_shot_cap256"][0]
    for knob in one_shot.ladder_knobs()[::151]:
        a, b = one_shot.stop_lists(traces_b, knob), capped.stop_lists(traces_b, knob)
        assert np.array_equal(np.minimum(a, CAP), b)

    grid = grid10_search(workspace.config).grid
    for name in ("grid10", "one_shot_grid10"):
        spec, test = rows[name]
        assert tuple(spec.config.grid) == tuple(grid) and grid[0] == workspace.config.k
        assert test.recall.shape == (len(workspace.bundle.test), len(grid))
        assert facts[name]["grid"] == list(grid)
    assert rows["one_shot_grid10"][0].schedule(0.0) == [grid[0], grid[-1]]
    # the same queries give the variants step's half-A traces exactly
    _, half_a = grid10_traces(workspace)
    test = grid10_test(workspace)
    sub = test.subset(workspace.half_a)
    for key in ("feats", "ids", "dists", "work", "recall"):
        assert np.array_equal(getattr(sub, key), getattr(half_a, key))
    # its own models: not v1's
    assert rows["grid10"][0].models.gain is not workspace.models.gain
    assert rows["one_shot_grid10"][0].models.need is not workspace.models.need


def test_default_rows_get_pareto_ladders(workspace, unit_targets):
    """Beside the tuned rows, every default row keeps the ladder pareto gives it."""
    unit_targets(workspace)
    rows, _ = tuned_rows(workspace)
    default = plan_ladders(workspace, True, UNIT_BRACKET)
    tuned = plan_ladders(workspace, True, UNIT_BRACKET, rows)
    for name, ladder in default.ladders.items():
        assert np.array_equal(np.asarray(ladder), np.asarray(tuned.ladders[name]))
    assert set(tuned.ladders) == set(default.ladders) | set(TUNED)


def _clean(sha):
    return lambda: {"git_sha": sha, "git_dirty": False, "git_dirty_paths": []}


def test_tuned_steps_label_rows_and_leave_default_records_alone(workspace, unit_targets,
                                                                tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(workspace)
    # 0.5 is below every curve's cheapest point: printed out of range, not a failure
    monkeypatch.setattr(ws.config, "curve_targets", tuple(ws.config.curve_targets) + (0.5,))
    monkeypatch.setattr(records, "code_state", _clean("abc1234"))
    RECORD.parent.mkdir(parents=True)
    RECORD.write_text(json.dumps({"t_read_ms_mean": 0.08, "cache_bypassed": True}))
    out = run_tuned_pareto(ws, bracket_max=UNIT_BRACKET)
    assert estimates_outside(out) == []
    results = ws.config.results_dir
    assert sorted(p.name for p in results.iterdir()) == ["tuned"]  # no default folder
    policies, tuned = list(ws.config.policies), list(TUNED)
    at = [r for r in out if r["kind"] == "tuned_pareto"]
    refs = [ref.name for ref in ws.references()]
    oracles = {"oracle", "oracle_expansions", "oracle_grid10", "oracle_expansions_grid10"}
    assert {r["policy"] for r in at} == set(policies) | set(tuned) | set(refs) | oracles
    for r in at:
        assert r["label"] == ("tuned" if r["policy"] in tuned or "grid10" in r["policy"]
                              else "default")
        assert r["tuned"] == (r["label"] == "tuned")
        if r["policy"] in policies + tuned:
            assert r["live_matches_replay"]
        if not r["target_in_range"]:
            continue
        if r["policy"] == "fixed":
            assert np.allclose(r["p99_vs_fixed"], 1.0) and np.allclose(r["p999_vs_fixed"], 1.0)
        if r["policy"] in ("grid10", "one_shot_grid10"):
            assert r["oracle_share_dist_own_grid"] is not None and r["grid"][0] == ws.config.k
        if r["policy"] in tuned + ["budget_beam", "one_shot"]:
            assert r["p99_vs_fixed"] is not None and r["p999_vs_fixed"] is not None
            assert r["svc_ms_p99_at_target"] <= r["svc_ms_p999_at_target"]
    assert all(not r["target_in_range"] for r in at if r["target"] == 0.5)

    pairs = [r for r in out if r["kind"] == "tuned_pareto_vs"]
    assert {(r["target"], r["policy"], r["cost"], r["against"]) for r in pairs} == {
        (t, name, c, against) for t in ws.config.curve_targets for name, (default, _) in
        TUNED.items() for c in ("seconds", "ndist", "nexp")
        for against in (["v1", "best_rule"] if default == "budget_beam" else [default])}
    for r in pairs:
        assert r["label"] == "tuned"
        if r["against"] == "best_rule":
            assert "budget_beam" not in r["rules_compared"] and "fixed" not in r["rules_compared"]
            assert {"one_shot", "one_shot_grid10", "one_shot_cap256"} <= set(r["rules_compared"])
            if r["ratio"] is not None:
                assert r["rival"] in r["rules_compared"]
                assert all(v is None or v[0] >= r["ratio"][0] - 1e-12
                           for v in r["vs_each_rule"].values())
        else:
            assert r["against_row"] == ("budget_beam" if r["against"] == "v1" else "one_shot")
    assert all(r["ratio"] is None for r in pairs if r["target"] == 0.5)
    assert {r["kind"] for r in out} >= {"tuned_pareto_vs_rule", "tuned_pareto_tail"}
    table = cli.format_table("tuned_pareto", out)
    assert "label" in table and "out of range" in table and "tail latency" in table
    assert "tuned" in table and "best_rule" in table

    timed = []
    for module in (ladders, estimate):
        real = module.time_runs
        monkeypatch.setattr(module, "time_runs",
                            lambda *a, real=real, **k: timed.append(1) or real(*a, **k))
    disk = run_tuned_disk(ws, bracket_max=UNIT_BRACKET)
    assert timed == []  # tuned_pareto's timings were reused
    assert estimates_outside(disk) == []
    assert sorted(p.name for p in (results / "tuned").iterdir()) == ["disk", "pareto"]
    cpu = {(r["target"], r["policy"]): r["ms_at_target"] for r in at if "ms_at_target" in r}
    rows = [r for r in disk if r["kind"] == "tuned_disk"]
    for r in rows:
        assert r["label"] == ("tuned" if r["policy"] in tuned or "grid10" in r["policy"]
                              else "default")
        if r["policy"] in policies + tuned:
            assert r["timings_from"] == "tuned" and r["live_matches_replay"]
            if r["target_in_range"]:
                assert np.isclose(r["cpu_ms_at_target"], cpu[r["target"], r["policy"]])
                assert r["disk_p99_vs_fixed"] is not None
                assert r["disk_ms_p99_at_target"] <= r["disk_ms_p999_at_target"]
    assert {r["kind"] for r in disk} >= {"tuned_disk_vs", "tuned_disk_vs_rule"}
    assert {r["cost"] for r in disk if r["kind"] == "tuned_disk_vs"} == {"disk", "seconds",
                                                                         "reads"}
    assert "out of range" in cli.format_table("tuned_disk", disk)


def test_cli_saves_tuned_tables_in_their_own_folder(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    record = dict(kind="tuned_pareto_vs", target=0.99, policy="cap256", cost="ndist",
                  against="v1", rival="budget_beam", ratio=None, verdict=None,
                  target_in_range=False)
    monkeypatch.setattr(cli, "open_workspace", lambda cfg: workspace)
    monkeypatch.setitem(cli.STEPS, "tuned_pareto", lambda ws: [record])
    monkeypatch.setattr("sys.argv", ["cli", "unused.yaml", "--steps", "tuned_pareto"])
    monkeypatch.setattr(cli, "load_config", lambda path: workspace.config)
    cli.main()
    table = (workspace.config.results_dir / "tuned" / "pareto" / "table.txt").read_text()
    assert "out of range" in table
    assert not (workspace.config.results_dir / "tuned_pareto").exists()


def test_one_shot_cap_must_lie_on_the_grid(workspace):
    from budget_beam.policies import OneShot
    with pytest.raises(ValueError, match="outside the grid"):
        OneShot(workspace.config.search, workspace.models, max_list=4096)
