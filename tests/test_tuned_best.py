"""Task T1d: R1's strongest one-shot (rival_choice, half A) read once on half B."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from budget_beam import records
from budget_beam.config import data_dir
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_choice as C
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import tuned_best as TB
from budget_beam.experiments import tuned_caps_timed
from budget_beam.experiments.tuned_best import RIVAL, BestRefused, run_tuned_best
from budget_beam.experiments.tuned_caps import run_tuned_caps
from conftest import estimates_outside

ROWS = (C.BASE, "label_final", "at32")


@pytest.fixture
def best_ws(workspace, tmp_path, monkeypatch):
    """The unit workspace with clean committed tuned_caps and rival_choice records
    (the candidates cut to one_shot, label_final and at32), and its own data folder."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(records, "code_state",
                        lambda: {"git_sha": "abc1234", "git_dirty": False, "git_dirty_paths": []})
    for module in (tuned_caps_timed, AF, TB):
        monkeypatch.setattr(module, "uncommitted", lambda folders: [])
    monkeypatch.setattr(C, "candidates_of", lambda: list(ROWS))
    run_tuned_caps(workspace)
    AB.run_ablate(workspace, ("v1", "one_shot", "label_final", "at32", C.CHOICE))
    for folder in ("tuned/pairs", "tuned/pareto", "tuned/disk", "tuned/caps_timed"):
        path = workspace.config.results_dir / folder / "kept.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"kept": true}')
    return workspace


def _rival_path(ws, t) -> Path:
    return ws.config.results_dir / "ablate" / "rival" / f"{C.CHOICE}_{t}.json"


def _edit(ws, t, **fields) -> None:
    path = _rival_path(ws, t)
    path.write_text(json.dumps({**json.loads(path.read_text()), **fields}))


def _force(ws, t, row) -> tuple | None:
    """Points the record at a reaching candidate of `row` that it did not choose."""
    r = json.loads(_rival_path(ws, t).read_text())
    others = [c for c in r["candidates"] if c["row"] == row and c["reaches_a"]
              and (c["row"], c["cap"]) != (r["chosen_row"], r["chosen_cap"])]
    if not others:
        return None
    c = others[-1]
    _edit(ws, t, chosen_row=c["row"], chosen_cap=c["cap"], chosen_dist_a=c["dist_a"],
          reached=True)
    return c["row"], c["cap"]


def _digests(ws) -> dict:
    roots = [ws.config.results_dir / f for f in TB.PROTECTED] + \
        [data_dir() / ws.config.name / "ablate"]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for root in roots for p in sorted(root.rglob("*")) if p.is_file()}


def _best(ws) -> Path:
    return ws.config.results_dir / "tuned" / "best"


def test_rule_is_read_from_the_record_and_read_once_on_half_b(best_ws):
    ws = best_ws
    targets = ws.config.curve_targets
    forced = {t: _force(ws, t, "at32") for t in targets}
    _edit(ws, targets[-1], reached=False, chosen_row=None, chosen_cap=None,
          chosen_dist_a=None)
    forced[targets[-1]] = None
    assert any(forced.values()), "no target where at32 reaches on half A"
    before = _digests(ws)
    out = run_tuned_best(ws)
    assert _digests(ws) == before  # protected records and the ablate traces untouched
    assert not estimates_outside(out)
    choices = {r["target"]: r for r in out if r["kind"] == TB.STEP}
    pairs = {(r["target"], r["pair"], r["cost"]): r for r in out if r["kind"] == f"{TB.STEP}_vs"}
    assert sorted(choices) == sorted(targets) and len(pairs) == 4 * len(targets)
    picked = ws.half_b[: ws.config.timing["max_queries"]]
    plain = ws.test.subset(picked)
    for t, rec in choices.items():
        source = json.loads(_rival_path(ws, t).read_text())
        assert rec["label"] == "tuned" and rec["read_on"] == "half_b" and rec["run"] == 1
        assert rec["reading"] == "counted, read once" and rec["chosen_on"] == "half_a"
        assert (rec["chosen_row"], rec["chosen_cap"]) == (source["chosen_row"],
                                                          source["chosen_cap"])
        v1_pair = pairs[t, f"v1_vs_{RIVAL}", "ndist"]
        own_pair = pairs[t, f"{RIVAL}_vs_one_shot_chosen", "ndist"]
        if not source["reached"]:
            assert rec["dist_b_at_target"] is None and not rec["target_in_range"]
            assert v1_pair["ratio"] is None and own_pair["verdict"] is None
            continue
        if forced[t]:
            assert (rec["chosen_row"], rec["chosen_cap"]) == forced[t]
            path = Path(rec["half_b_traces"])
            assert path.exists() and path.parent.name == TB.STEP
            traces = TB.traced(ws, TB.grid_search(ws, "at32"), path, None, None)
            assert len(traces) == len(picked)
            assert np.array_equal(traces.work[:, 0, 0], plain.list_work[:, 32, 0])
        assert np.isclose(rec["dist_a_at_target"], source["chosen_dist_a"], rtol=1e-9)
        if v1_pair["ratio"] is not None:
            assert np.isclose(v1_pair["ratio"][0],
                              rec["dist_b_at_target"] / rec["v1_dist_b_at_target"])
        if own_pair["ratio"] is not None:
            assert np.isclose(own_pair["ratio"][0], rec["one_shot_chosen_dist_b_at_target"]
                              / rec["dist_b_at_target"])
        assert v1_pair["against_in_range"] == rec["target_in_range"]

    # A second run is refused and writes nothing; --again reads half B again, said so.
    stamps = {p: p.stat().st_mtime_ns for p in _best(ws).rglob("*.json")}
    with pytest.raises(BestRefused, match="--again"):
        run_tuned_best(ws)
    assert {p: p.stat().st_mtime_ns for p in _best(ws).rglob("*.json")} == stamps
    again = run_tuned_best(ws, again=True)
    runs = json.loads((_best(ws) / "runs.json").read_text())
    assert runs["n_runs"] == 2 and [r["again"] for r in runs["runs"]] == [False, True]
    assert all(r["records_written"] for r in runs["runs"])
    assert {r["run"] for r in again if "run" in r} == {2}
    assert _digests(ws) == before


def test_refusals_write_nothing(best_ws, monkeypatch):
    ws = best_ws
    targets = ws.config.curve_targets
    reached = [t for t in targets if json.loads(_rival_path(ws, t).read_text())["reached"]]
    assert reached
    t = reached[0]
    source = json.loads(_rival_path(ws, t).read_text())
    cases = [(dict(chosen_dist_a=source["chosen_dist_a"] * (1 + 1e-7)), "half A"),
             (dict(git_dirty=True), "dirty"),
             (dict(one_shot_tuned_cap="elsewhere"), "tuned_caps"),
             (dict(chosen_row="not_a_row"), "unknown one-shot row")]
    for fields, match in cases:
        _edit(ws, t, **fields)
        with pytest.raises(BestRefused, match=match):
            run_tuned_best(ws)
        _rival_path(ws, t).write_text(json.dumps(source))
    monkeypatch.setattr(TB, "uncommitted", lambda folders: ["rival_choice_0.9.json"])
    with pytest.raises(BestRefused, match="uncommitted"):
        run_tuned_best(ws)
    monkeypatch.setattr(TB, "uncommitted", lambda folders: [])
    _rival_path(ws, targets[0]).unlink()
    with pytest.raises(BestRefused, match="no rival_choice record"):
        run_tuned_best(ws)
    assert not _best(ws).exists() and not (data_dir() / ws.config.name / TB.STEP).exists()
