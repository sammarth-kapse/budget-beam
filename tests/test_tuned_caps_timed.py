"""Task T2: one_shot timed at the caps tuned_caps chose on half A, beside fixed ef, v1,
one_shot and one_shot_cap256, without touching quiet run 5's tuned records and timings."""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from budget_beam import cli, records
from budget_beam.config import data_dir
from budget_beam.experiments import tuned_caps, tuned_caps_timed
from budget_beam.experiments.pareto import VS_RULE_COSTS
from budget_beam.experiments.tuned_caps import run_tuned_caps
from budget_beam.experiments.tuned_caps_timed import (STEP, CapsRefused, chosen_rival,
                                                      run_tuned_caps_timed)
from conftest import UNIT_BRACKET, estimates_outside

PROTECTED = ("tuned/pareto", "tuned/disk", "tuned/pairs", "tuned/caps", "pareto")
PROTECTED_TIMINGS = ("tuned_timings.npz", "pareto_timings.npz")
FAKE_SPEEDUP = [1.234, 1.111, 1.357]
FAKE_PAIR = [1.0789, 0.9876, 1.1543]


def _clean(sha):
    return lambda: {"git_sha": sha, "git_dirty": False, "git_dirty_paths": []}


@pytest.fixture
def caps_ws(workspace, unit_targets, tmp_path, monkeypatch):
    """The unit workspace with committed (clean) tuned_caps records, its own data
    folder for timings, and a second target (0.5) below every curve."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path / "data"))
    ws = unit_targets(workspace)
    monkeypatch.setattr(ws.config, "curve_targets", tuple(ws.config.curve_targets) + (0.5,))
    monkeypatch.setattr(records, "code_state", _clean("abc1234"))
    monkeypatch.setattr(tuned_caps_timed, "uncommitted", lambda folders: [])
    run_tuned_caps(ws)
    return ws


def _choice_path(ws, target) -> Path:
    return ws.config.results_dir / "tuned" / "caps" / f"choice_{target}_one_shot.json"


def _set_choice(ws, target, cap, **fields) -> None:
    path = _choice_path(ws, target)
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "chosen_cap": cap, **fields}))


def _write(path: Path, **fields) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**fields, "git_sha": "c0ffee1"}))


def _digests(*roots) -> dict:
    files = [p for root in roots for p in ([root] if root.is_file() else sorted(root.rglob("*")))]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}


def _out_folder(ws) -> Path:
    return ws.config.results_dir / "tuned" / "caps_timed"


def test_chosen_rival():
    assert chosen_rival("none", (48,)) == ("one_shot", "timed")
    assert chosen_rival(256, (48,)) == ("one_shot_cap256", "timed")
    assert chosen_rival(48, (48, 64)) == ("one_shot_cap48", "timed")
    assert chosen_rival(512, (48, 64)) == (None, "not timed")
    assert chosen_rival(None, (48,)) == (None, "no cap reaches the target on half A")


def test_refuses_caps_that_tuned_caps_did_not_choose(caps_ws, monkeypatch):
    ws = caps_ws
    t, low = ws.config.curve_targets
    _set_choice(ws, t, 48)
    _set_choice(ws, low, None)
    planned = []
    monkeypatch.setattr(tuned_caps_timed, "plan_ladders", lambda *a, **k: planned.append(1))
    timings = data_dir() / ws.config.name / f"{STEP}_timings.npz"

    def refused(caps, match):
        with pytest.raises(CapsRefused, match=match):
            run_tuned_caps_timed(ws, caps=caps, bracket_max=UNIT_BRACKET)
        assert not _out_folder(ws).exists() and not timings.exists() and planned == []

    refused([64], "chose cap 64 for one_shot at no curve target")
    refused([48, 64], "chose cap 64")  # every cap must have been chosen
    refused([256], "other than 256 and none")
    refused([100], "not one of tuned_caps' caps")
    refused([], "names no cap")
    refused(None, "names no cap")
    refused([48, 48], "repeats")
    # the choice records must be committed, clean, of this config and of today's caps
    monkeypatch.setattr(tuned_caps_timed, "uncommitted", lambda folders: ["choice.json"])
    refused([48], "uncommitted changes")
    monkeypatch.setattr(tuned_caps_timed, "uncommitted", lambda folders: [])
    saved = _choice_path(ws, t).read_text()
    for fields, match in (({"git_dirty": True}, "dirty tree"),
                          ({"config": {"name": "another"}}, "another config"),
                          ({"caps": [64, 96, "none"]}, "other caps")):
        _set_choice(ws, t, 48, **fields)
        refused([48], match)
        _choice_path(ws, t).write_text(saved)
    _choice_path(ws, low).unlink()
    refused([48], "no choice record")


def test_tuned_caps_timed_records(caps_ws):
    ws = caps_ws
    cfg = ws.config
    targets = cfg.curve_targets
    t, low = targets
    _set_choice(ws, t, 48)
    _set_choice(ws, low, 512)  # chosen, but not given to --caps: "not timed"
    results = cfg.results_dir
    # committed records the table repeats, and every folder the step must not write
    for row, folder in (("budget_beam", "pareto"), ("one_shot", "pareto"),
                        ("one_shot_cap256", "tuned/pareto")):
        _write(results / folder / f"{t}_{row}.json", time_speedup=FAKE_SPEEDUP,
               baseline="hnswlib", time_speedup_vs_fixed=FAKE_SPEEDUP)
    for cost in VS_RULE_COSTS:
        _write(results / "tuned/pairs/pareto" / f"v1_vs_one_shot_cap256_{t}_{cost}.json",
               ratio=FAKE_PAIR, verdict="tie", timings_git_sha="9a60226")
    _write(results / "tuned/disk" / "curve_budget_beam.json", timings_id="quiet run 5")
    timings = data_dir() / cfg.name
    timings.mkdir(parents=True)
    for name in PROTECTED_TIMINGS:
        (timings / name).write_bytes(b"quiet run 5's timings")
    before = _digests(*(results / p for p in PROTECTED), timings)

    out = run_tuned_caps_timed(ws, caps=[48], bracket_max=UNIT_BRACKET)

    assert _digests(*(results / p for p in PROTECTED), timings) == {
        **before, **_digests(timings / f"{STEP}_timings.npz")}  # only its own file is new
    assert sorted(p.name for p in (results / "tuned").iterdir()) == [
        "caps", "caps_timed", "disk", "pairs", "pareto"]
    assert estimates_outside(out) == []
    rows = ["fixed", "one_shot", "budget_beam", "one_shot_cap256", "one_shot_cap48"]
    rivals = ["one_shot", "one_shot_cap256", "one_shot_cap48"]
    names = ({f"curve_{r}" for r in rows} | {f"{x}_{r}" for x in targets for r in rows} |
             {f"v1_vs_{r}_{x}_{c}" for r in rivals for x in targets for c in VS_RULE_COSTS} |
             {f"v1_vs_one_shot_chosen_{x}_{c}" for x in targets for c in VS_RULE_COSTS})
    assert {p.stem for p in _out_folder(ws).glob("*.json")} == names  # no oracle, no reference

    at = {(r["target"], r["policy"]): r for r in out if r["kind"] == STEP}
    assert set(at) == {(x, r) for x in targets for r in rows}
    for (x, name), r in at.items():
        assert r["live_matches_replay"] is True  # the new rows too
        assert r["baseline"] == "fixed" or not r["target_in_range"]
        if x == low:
            assert r["target_in_range"] is False and r["time_speedup"] is None
        elif name != "fixed" and r["target_in_range"]:
            assert r["p99_vs_fixed"] is not None and r["below_80_at_target"] is not None
            assert r["recall_p5_at_target"] is not None and r["draws_reaching_target"]
    cap48 = at[t, "one_shot_cap48"]
    assert (cap48["label"], cap48["variant_of"], cap48["change"]) == ("tuned", "one_shot",
                                                                      "cap48")
    assert cap48["chosen_on"] == "half_a" and cap48["chosen_at_targets"] == [t]
    assert cap48["max_list"] == 48 and cap48["choice_git_sha"] == "abc1234"
    assert at[t, "one_shot_cap256"]["change"] == "cap256"
    assert at[t, "one_shot"]["label"] == at[t, "budget_beam"]["label"] == "default"
    committed = at[t, "budget_beam"]["committed"]
    assert committed["found"] and committed["time_speedup"] == FAKE_SPEEDUP
    assert committed["baseline"] == "hnswlib" and committed["git_sha"] == "c0ffee1"
    assert at[low, "one_shot"]["committed"]["found"] is False

    pairs = {(r["rival"], r["target"], r["cost"]): r for r in out
             if r["kind"] == f"{STEP}_v1_vs"}
    assert set(pairs) == {(r, x, c) for r in rivals for x in targets for c in VS_RULE_COSTS}
    for (rival, x, cost), r in pairs.items():
        assert r["policy"] == "budget_beam" and r["against"] == rival
        assert r["target_in_range"] in (True, False) and r["against_in_range"] in (True, False)
        if x == low:
            assert r["ratio"] is None and r["rival_p99_over_v1"] is None
        if rival == "one_shot_cap256":
            assert r["committed"]["found"] is (x == t)
    assert pairs["one_shot_cap256", t, "seconds"]["committed"]["ratio"] == FAKE_PAIR

    chosen = {(r["target"], r["cost"]): r for r in out if r["kind"] == f"{STEP}_chosen"}
    assert set(chosen) == {(x, c) for x in targets for c in VS_RULE_COSTS}
    for cost in VS_RULE_COSTS:
        r, paired = chosen[t, cost], pairs["one_shot_cap48", t, cost]
        assert (r["chosen_cap"], r["rival"], r["status"]) == (48, "one_shot_cap48", "timed")
        assert r["ratio"] == paired["ratio"] and r["verdict"] == paired["verdict"]
        assert r["rival_p99_over_v1"] == paired["rival_p99_over_v1"]
        assert r["choice_record"] == str(_choice_path(ws, t))
        assert r["choice_git_sha"] == "abc1234"
        r = chosen[low, cost]
        assert (r["chosen_cap"], r["rival"], r["status"]) == (512, None, "not timed")
        assert r["ratio"] is None

    table = cli.format_table(STEP, out)
    for text in ("not timed", "out of range", "1.23x [1.11, 1.36]", "1.08x [0.99, 1.15]",
                 "one_shot_cap48", "missing: ", "rival_p99_over_v1", "chosen_at_targets"):
        assert text in table


def test_chosen_pairs_use_the_committed_choice_when_half_b_changes(caps_ws, monkeypatch):
    ws = caps_ws
    t, low = ws.config.curve_targets
    _set_choice(ws, t, 64)  # not what tuned_caps chose here: the record decides
    _set_choice(ws, low, None)
    for name in ("cap_choices", "choose", "counted_curve"):  # the cap is never chosen again
        monkeypatch.setattr(tuned_caps, name, lambda *a, **k: pytest.fail("re-chosen"))
    test = ws.test.subset(np.arange(len(ws.test)))  # a copy, with other half-B traces
    b = ws.half_b
    test.recall[b] *= 0.9
    test.list_recall[b] *= 0.9
    out = run_tuned_caps_timed(dataclasses.replace(ws, test=test), caps=[64],
                               bracket_max=UNIT_BRACKET)
    chosen = [r for r in out if r["kind"] == f"{STEP}_chosen"]
    assert {(r["target"], r["chosen_cap"], r["rival"], r["status"]) for r in chosen} == {
        (t, 64, "one_shot_cap64", "timed"),
        (low, None, None, "no cap reaches the target on half A")}
    assert all(r["choice_record"] == str(_choice_path(ws, r["target"])) for r in chosen)


def test_cli_needs_caps_and_reports_a_refusal(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "open_workspace", lambda cfg: workspace)
    monkeypatch.setattr(cli, "load_config", lambda path: workspace.config)
    argv = ["cli", "unused.yaml", "--steps", STEP]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2  # argparse: --caps is required for this step

    def refuse(ws, caps):
        raise CapsRefused(f"cap {caps} not chosen")
    monkeypatch.setitem(cli.STEPS, STEP, refuse)
    monkeypatch.setattr("sys.argv", argv + ["--caps", "64"])
    with pytest.raises(SystemExit, match="refused: tuned_caps_timed"):
        cli.main()
    assert not (workspace.config.results_dir / "tuned" / "caps_timed").exists()

    got = []
    record = dict(kind=f"{STEP}_chosen", target=0.95, cost="ndist", chosen_cap=512,
                  status="not timed", rival=None, ratio=None, verdict=None)
    monkeypatch.setitem(cli.STEPS, STEP, lambda ws, caps: got.append(caps) or [record])
    monkeypatch.setattr("sys.argv", argv + ["--caps", "48", "64", "128"])
    cli.main()
    assert got == [[48, 64, 128]]
    table = (workspace.config.results_dir / "tuned" / "caps_timed" / "table.txt").read_text()
    assert "not timed" in table
