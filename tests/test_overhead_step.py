"""Task IMP-O: the overhead step's arms end every query where v1 does, and the step
writes nothing outside results/<exp>/overhead/."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from budget_beam import _core, cli, records
from budget_beam.calibrate import calibrate
from budget_beam.experiments import overhead
from budget_beam.experiments.overhead import (ARMS, PARTS, PROVISIONAL, SAME_WORK,
                                              OverheadRefused, build_arms, run_overhead,
                                              same_results)
from budget_beam.experiments.timed import run_timed
from budget_beam.timing import KernelRun, time_runs
from conftest import estimates_outside


def _v1_and_one_shot(ws, target):
    traces_a = ws.test.subset(ws.half_a)
    specs = ws.specs()
    v1, os_ = specs["budget_beam"], specs["one_shot"]
    v1_knob = calibrate(v1, traces_a, target).knob
    os_knob = calibrate(os_, traces_a, target).knob
    return v1, v1_knob, os_, os_knob


def test_continue_policy_never_stops_and_calls_no_model(workspace):
    traces = workspace.test
    policy = _core.ContinuePolicy()
    stops = _core.replay(policy, traces.feats, traces.work)
    assert (stops == len(workspace.config.grid) - 1).all()
    assert (_core.model_calls(policy, traces.feats, traces.work) == 0).all()


def test_arms_end_alike_on_every_graph(any_workspace, unit_targets):
    """plain, plain_pile, resume, features and v1 count the same distances and
    expansions and return the same top-k, query by query, on every graph kind."""
    ws = unit_targets(any_workspace)
    target = ws.config.targets[0]
    v1, _, os_, os_knob = _v1_and_one_shot(ws, target)
    picked = ws.half_b[:120]
    traces = ws.test.subset(picked)
    # a price at which some queries stop at the first checkpoint and some later
    v1_knob = next(k for k in v1.knobs()
                   if 0.2 < (v1.stops(traces, k) == 0).mean() < 0.8)
    stops = v1.stops(traces, v1_knob)
    arms = build_arms(ws, stops, v1.build(v1_knob),
                      KernelRun(os_.schedule(os_knob), os_.build(os_knob)))
    timed = time_runs(ws.graph, ws.bundle.test[picked], ws.bundle.kth_test[picked], arms,
                      ws.config.k, reps=1, warmup=10)
    checks = same_results(timed)
    assert set(checks) == set(SAME_WORK[1:])
    assert all(all(c.values()) for c in checks.values()), checks
    grid = np.asarray(ws.config.grid)
    assert np.array_equal(timed["plain"]["final_list"], grid[stops])
    assert np.array_equal(timed["v1"]["final_list"], v1.stop_lists(traces, v1_knob))
    # the features arm calls its policy at every checkpoint but the last it runs
    assert np.array_equal(timed["features"]["n_checks"], stops)
    assert (timed["resume"]["n_checks"] == 0).all() and (timed["plain"]["n_checks"] == 0).all()
    assert np.array_equal(timed["one_shot"]["final_list"], os_.stop_lists(traces, os_knob))


def _clean(sha):
    return lambda: {"git_sha": sha, "git_dirty": False, "git_dirty_paths": []}


def _digests(root: Path) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.fixture
def timed_ws(workspace, unit_targets, tmp_path, monkeypatch, data_root):
    """The unit workspace with clean, committed timed records in a fresh folder."""
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(workspace)
    monkeypatch.setattr(records, "code_state", _clean("abc1234"))
    monkeypatch.setattr(overhead, "uncommitted", lambda folders: [])
    run_timed(ws)
    return ws


def test_step_writes_only_its_folder(timed_ws, tmp_path, data_root):
    ws = timed_ws
    before = {**_digests(tmp_path), **_digests(Path(data_root))}
    out = run_overhead(ws, provisional=True)
    after = {**_digests(tmp_path), **_digests(Path(data_root))}
    folder = (ws.config.results_dir / "overhead").resolve()
    changed = [p for p in after if before.get(p) != after[p]]
    assert changed and all(Path(p).resolve().parent == folder for p in changed), changed
    assert all(p in after for p in before)  # nothing removed

    targets = ws.config.targets
    kinds = {}
    for r in out:
        kinds.setdefault(r["kind"], []).append(r)
        assert r["timing_label"] == PROVISIONAL
        assert not estimates_outside(r), estimates_outside(r)
    assert {(r["target"], r["arm"]) for r in kinds["overhead"]} == {
        (t, a) for t in targets for a in ARMS}
    assert {(r["target"], r["subset"], r["part"]) for r in kinds["overhead_split"]} == {
        (t, s, p) for t in targets for s in ("all", "first", "later") for p in PARTS}
    assert all(r["all_same_results"] for r in kinds["overhead_check"])
    t = targets[0]
    arms = {r["arm"]: r for r in kinds["overhead"] if r["target"] == t}
    assert len({a["dist_mean"] for name, a in arms.items() if name in SAME_WORK}) == 1
    timed_v1 = json.loads((ws.config.results_dir / "timed" / f"{t}_budget_beam.json")
                          .read_text())
    assert arms["v1"]["knobs"]["budget_beam"]["knob"] == timed_v1["knob"]
    assert arms["v1"]["dist_mean"] == pytest.approx(timed_v1["dist_mean"])
    assert arms["v1"]["instrumented"]["instrumented_matches_timed"]
    split = {r["part"]: r for r in kinds["overhead_split"]
             if r["target"] == t and r["subset"] == "all"}
    # the parts add up: resume + features + model = staged_total, per query
    total = sum(split[p]["us_per_query"][0] for p in ("resume", "features", "model"))
    assert total == pytest.approx(split["staged_total"]["us_per_query"][0])
    assert not split["one_shot_vs_v1"]["same_work"] and split["resume"]["same_work"]
    table = cli.format_table("overhead", out)
    assert "overhead: parts" in table and "x [" not in table.split("== overhead: parts")[0]


def test_refuses_a_knob_today_would_not_choose(timed_ws, tmp_path):
    ws = timed_ws
    path = ws.config.results_dir / "timed" / f"{ws.config.targets[0]}_budget_beam.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "knob": record["knob"] * 1.5}))
    before = _digests(tmp_path)
    with pytest.raises(OverheadRefused, match="today's calibration"):
        run_overhead(ws)
    assert _digests(tmp_path) == before


def test_refuses_without_committed_timed_records(timed_ws, monkeypatch):
    ws = timed_ws
    monkeypatch.setattr(overhead, "uncommitted", lambda folders: ["timed/x.json"])
    with pytest.raises(OverheadRefused, match="uncommitted"):
        run_overhead(ws)
    for path in (ws.config.results_dir / "timed").glob("*_one_shot.json"):
        path.unlink()
    monkeypatch.setattr(overhead, "uncommitted", lambda folders: [])
    with pytest.raises(OverheadRefused, match="no timed record"):
        run_overhead(ws)
    assert not (ws.config.results_dir / "overhead").exists()
