"""Task EB2 (DECISIONS 73): `ablate --ablate-rows v1` writes v1's records where there are
none, equal to the whole step's, so R1's filter run can follow on a new experiment."""
import json
import shutil
from pathlib import Path

import pytest

from budget_beam import records
from budget_beam.experiments import ablate as AB
from budget_beam.experiments import ablate_choice as C
from budget_beam.experiments import ablate_filter as AF
from budget_beam.experiments import tuned_caps_timed
from budget_beam.experiments import variants as V
from budget_beam.experiments.tuned_caps import run_tuned_caps

CHECK = f"checks/{AF.V1_FIRST}.json"


def _strip(r):
    return json.dumps({k: v for k, v in r.items() if k not in ("config", "date")},
                      sort_keys=True, default=float)


def _on_disk(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): _strip(json.loads(p.read_text()))
            for p in sorted(folder.rglob("*.json"))}


@pytest.fixture
def new_ws(workspace, tmp_path, monkeypatch):
    """The unit workspace as a new experiment: clean committed tuned_caps records, no
    variants or ablate records."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(records, "code_state",
                        lambda: {"git_sha": "abc1234", "git_dirty": False, "git_dirty_paths": []})
    monkeypatch.setattr(tuned_caps_timed, "uncommitted", lambda folders: [])
    monkeypatch.setattr(AF, "uncommitted", lambda folders: [])
    monkeypatch.setattr(V, "N_BOOT", 200)
    monkeypatch.setattr(V, "ROWS", ("v1", "one_shot"))
    monkeypatch.setattr(C, "candidates_of", lambda: [C.BASE, "q50"])
    run_tuned_caps(workspace)
    return workspace


def test_v1_alone_writes_the_whole_steps_v1_records_and_r1_follows(new_ws):
    ws = new_ws
    out = ws.config.results_dir / "ablate"
    targets = ws.config.curve_targets
    AB.run_ablate(ws, ("v1", "one_shot", C.CHOICE))  # the whole-step path
    whole = _on_disk(out)
    shutil.rmtree(out)

    AB.run_ablate(ws, only=["v1"])
    after = _on_disk(out)
    assert set(after) == {f"v1/{t}.json" for t in targets} | {CHECK}
    assert {k: v for k, v in after.items() if k != CHECK} == \
        {k: v for k, v in whole.items() if k.startswith("v1/")}
    check = json.loads((out / CHECK).read_text())
    assert check["equal"] and check["n_compared"] == 0 and check["rows_run"] == ["v1"]
    assert len(check["missing"]) == len(targets)  # no variants records here

    # R1's filter run now finds committed v1 records and checks against them
    AB.run_ablate(ws, only=[C.CHOICE])
    rival = {k: v for k, v in _on_disk(out).items() if k.startswith("rival/")}
    assert rival == {k: v for k, v in whole.items() if k.startswith("rival/")}
    assert len(rival) == len(targets)
    assert json.loads((out / "checks" / "filter_v1_match.json").read_text())["equal"]

    # refused, writing nothing, where v1 records exist or with other rows
    stamps = {p: p.stat().st_mtime_ns for p in out.rglob("*.json")}
    with pytest.raises(ValueError, match="already holds v1 records"):
        AB.run_ablate(ws, only=["v1"])
    with pytest.raises(ValueError, match="given alone"):
        AB.run_ablate(ws, only=["v1", "q50"])
    assert {p: p.stat().st_mtime_ns for p in out.rglob("*.json")} == stamps

    # with variants records, v1 is checked against them as the whole step checks it
    shutil.rmtree(out)
    V.run_variants(ws)
    AB.run_ablate(ws, only=["v1"])
    check = json.loads((out / CHECK).read_text())
    assert check["equal"] and check["n_compared"] > 0  # the targets variants reads
    assert check["n_compared"] + len(check["missing"]) == len(targets)


def test_v1_alone_never_runs_where_v1_has_records(new_ws, monkeypatch):
    """As on gist1m and the bge-small experiments: refused before anything is built."""
    ws = new_ws
    folder = ws.config.results_dir / "ablate" / "v1"
    folder.mkdir(parents=True)
    (folder / "0.95.json").write_text("{}")
    monkeypatch.setattr(AB.R, "Context", lambda *a, **k: pytest.fail("built a row"))
    with pytest.raises(ValueError, match="already holds v1 records"):
        AB.run_ablate(ws, only=["v1"])
    assert sorted(p.name for p in folder.parent.rglob("*.json")) == ["0.95.json"]
    assert "v1" in AB.filter_names()
