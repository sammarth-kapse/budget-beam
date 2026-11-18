"""Task T2b: tuned_caps_timed --best times one_shot_best, the rule of the committed
tuned/best records, beside T2's rows; without --best the step is T2's."""
import json
from pathlib import Path

import pytest

from budget_beam import cli, records
from budget_beam.config import data_dir
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_choice as C
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import tuned_best as TB
from budget_beam.experiments import tuned_caps, tuned_caps_best as B
from budget_beam.experiments import tuned_caps_timed
from budget_beam.experiments.pareto import VS_RULE_COSTS
from budget_beam.experiments.tuned_caps import run_tuned_caps
from budget_beam.experiments.tuned_caps_timed import STEP, CapsRefused, run_tuned_caps_timed
from conftest import UNIT_BRACKET, estimates_outside

ROWS = (C.BASE, "label_final")
T2_ROWS = ["fixed", "one_shot", "budget_beam", "one_shot_cap256"]  # + one_shot_cap<L>
T2_RIVALS = ["one_shot", "one_shot_cap256"]


@pytest.fixture
def best_ws(workspace, unit_targets, tmp_path, monkeypatch):
    """The unit workspace (a bracketed target and 0.5, below every curve) with clean
    committed tuned_caps, rival_choice and tuned_best records."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path / "data"))
    ws = unit_targets(workspace)
    monkeypatch.setattr(ws.config, "curve_targets", tuple(ws.config.curve_targets) + (0.5,))
    monkeypatch.setattr(records, "code_state",
                        lambda: {"git_sha": "abc1234", "git_dirty": False, "git_dirty_paths": []})
    for module in (tuned_caps_timed, AF, TB, B):
        monkeypatch.setattr(module, "uncommitted", lambda folders: [])
    monkeypatch.setattr(C, "candidates_of", lambda: list(ROWS))
    monkeypatch.setattr(B, "BEST_TARGETS", ws.config.curve_targets)
    run_tuned_caps(ws)
    t = ws.config.curve_targets[0]
    _set_cap(ws, t)  # a cap --caps can time; at 0.5 no cap reaches
    AB.run_ablate(ws, ("v1", "one_shot", "label_final", C.CHOICE))
    reached = json.loads(_path(ws, "rival", t).read_text())["reached"]
    assert reached, "no rival_choice rule at the unit target"
    TB.run_tuned_best(ws)
    return ws


def _path(ws, kind, t) -> Path:
    r = ws.config.results_dir
    return {"caps": r / "tuned" / "caps" / f"choice_{t}_one_shot.json",
            "rival": r / "ablate" / "rival" / f"{C.CHOICE}_{t}.json",
            "best": r / "tuned" / "best" / f"choice_{t}_{TB.RIVAL}.json"}[kind]


def _edit(path: Path, **fields) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def _set_cap(ws, t) -> None:
    """Makes tuned_caps' choice at t the smallest cap it can time that reaches t on
    half A, with that cap's own half-A and half-B distances."""
    r = json.loads(_path(ws, "caps", t).read_text())
    c = next(c for c in r["candidates"] if c["reaches_a"] and c["reaches_b"] and
             c["cap"] not in (256, "none"))
    _edit(_path(ws, "caps", t), chosen_cap=c["cap"], dist_a_at_target=c["dist_a"],
          dist_b_at_target=c["dist_b"])


def _cap(ws) -> int:
    return json.loads(_path(ws, "caps", ws.config.curve_targets[0]).read_text())["chosen_cap"]


def _out(ws) -> Path:
    return ws.config.results_dir / "tuned" / "caps_timed"


def _timings(ws) -> Path:
    return data_dir() / ws.config.name / f"{STEP}_timings.npz"


def _names(ws) -> set:
    return {p.stem for p in _out(ws).glob("*.json")}


def _t2_rows(ws) -> list:
    return T2_ROWS + [f"one_shot_cap{_cap(ws)}"]


def _t2_names(ws) -> set:
    """The record names of T2 (0634c23) with --caps L."""
    targets, extra = ws.config.curve_targets, [f"one_shot_cap{_cap(ws)}"]
    rows, rivals = T2_ROWS + extra, T2_RIVALS + extra
    return ({f"curve_{r}" for r in rows} | {f"{x}_{r}" for x in targets for r in rows} |
            {f"v1_vs_{r}_{x}_{c}" for r in rivals for x in targets for c in VS_RULE_COSTS} |
            {f"v1_vs_one_shot_chosen_{x}_{c}" for x in targets for c in VS_RULE_COSTS})


def _force(ws, t) -> str:
    """Points rival_choice and tuned_best at a reaching default-grid candidate they did
    not choose; returns its row name."""
    r = json.loads(_path(ws, "rival", t).read_text())
    c = [c for c in r["candidates"] if c["reaches_a"] and c["cap"] != "none" and
         (c["row"], c["cap"]) != (r["chosen_row"], r["chosen_cap"])][-1]
    _edit(_path(ws, "rival", t), chosen_row=c["row"], chosen_cap=c["cap"],
          chosen_dist_a=c["dist_a"])
    _edit(_path(ws, "best", t), chosen_row=c["row"], chosen_cap=c["cap"])
    return B.best_row(c["row"], c["cap"])


def test_without_best_the_step_is_t2(best_ws, monkeypatch):
    ws = best_ws
    for name in ("best_rows", "best_pair_records", "read_best"):
        monkeypatch.setattr(B, name, lambda *a, **k: pytest.fail("--best code ran"))
    out = run_tuned_caps_timed(ws, caps=[_cap(ws)], bracket_max=UNIT_BRACKET)
    assert _names(ws) == _t2_names(ws)
    assert {r["policy"] for r in out if r["kind"] == STEP} == set(_t2_rows(ws))
    assert not any(r["kind"] == f"{STEP}_best" for r in out)


def test_best_rows_come_from_the_records(best_ws, monkeypatch):
    ws = best_ws
    targets = ws.config.curve_targets
    t, low = targets
    name = _force(ws, t)
    for module, fn in ((C.CapSweep, "choose"), (tuned_caps, "choose")):
        monkeypatch.setattr(module, fn, lambda *a, **k: pytest.fail("re-chosen"))
    out = run_tuned_caps_timed(ws, caps=[_cap(ws)], bracket_max=UNIT_BRACKET, best=True)
    assert estimates_outside(out) == []
    pairs = {(p, x, c) for p in B.PAIRS for x in targets for c in VS_RULE_COSTS}
    assert _names(ws) == _t2_names(ws) | {f"curve_{name}"} | {
        f"{x}_{name}" for x in targets} | {f"{p}_{x}_{c}" for p, x, c in pairs}
    row = next(r for r in out if r["kind"] == STEP and r["policy"] == name)
    assert (row["label"], row["variant_of"], row["chosen_on"]) == ("tuned", "one_shot",
                                                                   "half_a")
    assert row["chosen_in"] == "R1 of Nov 17" and row["chosen_at_targets"] == [t]
    assert row["choice_records"] == [str(_path(ws, "best", t))]
    assert row["source_records"] == [str(_path(ws, "rival", t))]
    assert row["live_matches_replay"] is True

    best = {(r["pair"], r["target"], r["cost"]): r for r in out if r["kind"] == f"{STEP}_best"}
    assert set(best) == pairs
    for (pair, x, cost), r in best.items():
        counted = json.loads((ws.config.results_dir / "tuned" / "best" /
                              f"{pair}_{x}_{'ndist' if cost == 'seconds' else cost}.json"
                              ).read_text())
        assert r["counted"]["ratio"] == counted["ratio"]  # copied, never recomputed
        if x == low:
            assert r["ratio"] is None and r["best_status"].startswith("no rule")
            continue
        assert r["best_status"] == "timed"
        if pair == B.PAIRS[0]:
            assert (r["policy"], r["rival"]) == ("budget_beam", name)
        else:
            assert (r["policy"], r["rival"]) == (name, f"one_shot_cap{_cap(ws)}")
        assert r["ratio"] is None or r["target_in_range"] and r["against_in_range"]
    table = cli.format_table(STEP, out)
    assert name in table and "counted_ratio" in table


def test_rules_on_another_grid_are_reported_not_timed(best_ws):
    ws = best_ws
    t = ws.config.curve_targets[0]
    rival = json.loads(_path(ws, "rival", t).read_text())
    _edit(_path(ws, "rival", t), chosen_row="at32", chosen_cap=64,
          rows=rival["rows"] + ["at32"])
    _edit(_path(ws, "best", t), chosen_row="at32", chosen_cap=64, grid="at32")
    out = run_tuned_caps_timed(ws, caps=[_cap(ws)], bracket_max=UNIT_BRACKET, best=True)
    assert {r["policy"] for r in out if r["kind"] == STEP} == set(_t2_rows(ws))  # nothing new timed
    at_t = [r for r in out if r["kind"] == f"{STEP}_best" and r["target"] == t]
    assert len(at_t) == 2 * len(VS_RULE_COSTS)  # the target is kept
    assert all(r["best_status"] == "not timed (grid at32)" and r["ratio"] is None
               for r in at_t)
    assert "not timed (grid at32)" in cli.format_table(STEP, out)


def test_refusals_write_nothing(best_ws, monkeypatch):
    ws = best_ws
    t = ws.config.curve_targets[0]
    planned = []
    monkeypatch.setattr(tuned_caps_timed, "plan_ladders", lambda *a, **k: planned.append(1))
    folder = ws.config.results_dir / "tuned" / "best"

    def refused(match):
        with pytest.raises(CapsRefused, match=match):
            run_tuned_caps_timed(ws, caps=[_cap(ws)], bracket_max=UNIT_BRACKET, best=True)
        assert not _out(ws).exists() and not _timings(ws).exists() and planned == []

    best = _path(ws, "best", t).read_text()
    runs = (folder / "runs.json").read_text()
    rival = _path(ws, "rival", t).read_text()
    cases = [(_path(ws, "best", t), dict(git_dirty=True), "dirty tree"),
             (_path(ws, "best", t), dict(config={"name": "another"}), "another config"),
             (_path(ws, "best", t), dict(one_shot_chosen_cap="elsewhere"), "another tuned_caps"),
             (_path(ws, "best", t), dict(chosen_cap=999), "names"),
             (folder / "runs.json", dict(n_runs=2), "exactly one run"),
             (folder / "runs.json", dict(runs=[{"run": 1, "records_written": False}]),
              "exactly one run"),
             (_path(ws, "rival", t), dict(git_dirty=True), "T1d's reader")]
    for path, fields, match in cases:
        _edit(path, **fields)
        refused(match)
        _path(ws, "best", t).write_text(best)
        (folder / "runs.json").write_text(runs)
        _path(ws, "rival", t).write_text(rival)
    # the half-A check of T1d's fit_rules
    _edit(_path(ws, "rival", t), chosen_dist_a=json.loads(rival)["chosen_dist_a"] * (1 + 1e-7))
    refused("half A")
    _path(ws, "rival", t).write_text(rival)
    monkeypatch.setattr(B, "uncommitted", lambda folders: ["runs.json"])
    refused("uncommitted")
    monkeypatch.setattr(B, "uncommitted", lambda folders: [])
    (folder / "runs.json").unlink()
    refused("no tuned_best record")
    for p in folder.iterdir():
        p.unlink()
    folder.rmdir()
    refused("no tuned_best records")


def test_plan_only_times_and_writes_nothing(best_ws, monkeypatch):
    ws = best_ws
    monkeypatch.setattr(tuned_caps_timed, "time_ladders",
                        lambda *a, **k: pytest.fail("timed"))
    for best in (False, True):
        assert run_tuned_caps_timed(ws, caps=[_cap(ws)], bracket_max=UNIT_BRACKET, best=best,
                                    plan_only=True) == []
    assert not _out(ws).exists() and not _timings(ws).exists()
