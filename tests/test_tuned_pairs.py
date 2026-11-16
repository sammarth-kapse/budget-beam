"""Task T1 part A: v1 against each tuned one-shot rival, written by a timed tuned run and
derived without timing from its saved timings, which are refused unless they reproduce
the committed records."""
import json
import shutil

import numpy as np
import pytest

from budget_beam import records
from budget_beam.experiments import tuned_pairs
from budget_beam.experiments.saved_timings import timings_path
from budget_beam.experiments.tuned import V1_RIVALS, run_tuned_disk, run_tuned_pareto
from budget_beam.experiments.tuned_pairs import TimingsRefused, run_tuned_pairs
from budget_beam.experiments.tuned_rows import BUDGET_BEAM_ROWS
from budget_beam.ssd import RECORD
from conftest import UNIT_BRACKET, estimates_outside

PROVENANCE = {"git_sha", "git_dirty", "git_dirty_paths", "date"}


def _clean(sha):
    return lambda: {"git_sha": sha, "git_dirty": False, "git_dirty_paths": []}


def _load(path):
    return json.loads(path.read_text())


def _refused(ws, condition, pairs):
    with pytest.raises(TimingsRefused, match="quiet machine") as err:
        run_tuned_pairs(ws, bracket_max=UNIT_BRACKET)
    assert err.value.condition.startswith(condition)
    assert not pairs.exists()  # nothing written


def test_tuned_pairs_derive_the_timed_records_and_refuse_otherwise(workspace, unit_targets,
                                                                   tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(workspace)
    monkeypatch.setattr(records, "code_state", _clean("abc1234"))
    RECORD.parent.mkdir(parents=True)
    RECORD.write_text(json.dumps({"t_read_ms_mean": 0.08, "cache_bypassed": True}))
    out = run_tuned_pareto(ws, bracket_max=UNIT_BRACKET) + run_tuned_disk(
        ws, bracket_max=UNIT_BRACKET)
    tuned = ws.config.results_dir / "tuned"
    targets = ws.config.curve_targets

    # a timed run writes the pairs: each tuned one-shot rival, and every rule at once
    v1 = [r for r in out if r["kind"].endswith("_v1_vs")]
    assert estimates_outside(v1) == []
    for view, costs in (("pareto", ("seconds", "ndist", "nexp")),
                        ("disk", ("disk", "seconds", "reads"))):
        names = {p.stem for p in (tuned / view).glob("v1_vs_*.json")}
        assert names == {f"v1_vs_{rival}_{t}_{c}" for t in targets for c in costs
                         for rival in V1_RIVALS + ("any_rule",)}
    for r in v1:
        assert r["policy"] == "budget_beam" and r["label"] == "default"
        if r["against"] == "any_rule":
            assert set(V1_RIVALS) | {"one_shot"} <= set(r["rules_compared"])
            assert not set(r["rules_compared"]) & (set(BUDGET_BEAM_ROWS) | {"fixed"})
            assert all("reference" not in name for name in r["rules_compared"])
            if r["ratio"] is not None:
                assert all(v is None or v[0] >= r["ratio"][0] - 1e-12
                           for v in r["vs_each_rule"].values())
        else:
            assert r["rival"] == r["against"] and r["rival_label"] == "tuned"
            assert r["against_in_range"] in (True, False)

    # derived later, at another commit, from the saved timings: the same records
    monkeypatch.setattr(records, "code_state", _clean("def5678"))
    monkeypatch.setattr(tuned_pairs, "uncommitted", lambda folders: [])
    timed = list(ws.config.results_dir.rglob("*.json"))
    before = {p: p.read_bytes() for p in timed}
    derived = run_tuned_pairs(ws, bracket_max=UNIT_BRACKET)
    assert {p: p.read_bytes() for p in timed} == before  # tuned/pareto, tuned/disk untouched
    pairs = tuned / "pairs"
    meta = json.loads(str(np.load(timings_path(ws.config, "tuned"))["meta"]))
    assert len(derived) == len(v1)
    for view in ("pareto", "disk"):
        made = sorted((pairs / view).glob("*.json"))
        assert {p.name for p in made} == {p.name for p in (tuned / view).glob("v1_vs_*.json")}
        for path in made:
            new, old = _load(path), _load(tuned / view / path.name)
            assert {k: v for k, v in old.items() if k not in PROVENANCE} == {
                k: new[k] for k in old if k not in PROVENANCE}
            assert new["timings_from"] == "tuned" and new["derived_without_timing"] is True
            assert new["timings_id"] == meta["timings_id"]
            assert new["timings_git_sha"] == "abc1234" and new["git_sha"] == "def5678"
            assert new["records_reproduced"] > 0
            if view == "disk":
                assert new["t_read_ms"] == 0.08 and new["sectors_per_node"] >= 1
    shutil.rmtree(pairs)

    # (a) a committed curve record names another timing run
    curve = tuned / "pareto" / "curve_budget_beam.json"
    saved = curve.read_text()
    curve.write_text(json.dumps({**json.loads(saved), "timings_id": "another"}))
    _refused(ws, "(a)", pairs)
    curve.write_text(saved)

    # (b) the ladder plan gives another ladder than the one timed
    path = timings_path(ws.config, "tuned")
    original = path.read_bytes()
    with np.load(path) as npz:
        arrays = {key: npz[key] for key in npz.files}
    arrays["one_shot_cap256.knobs"] = arrays["one_shot_cap256.knobs"] + 1e-3
    np.savez(path, **arrays)
    _refused(ws, "(b)", pairs)
    path.write_bytes(original)

    # (c) a committed record that the saved timings do not reproduce
    vs = tuned / "disk" / f"vs_rule_{targets[0]}_cap256_disk.json"
    saved = vs.read_text()
    record = json.loads(saved)
    record["ratio"] = [record["ratio"][0] * (1 + 1e-6)] + record["ratio"][1:]
    vs.write_text(json.dumps(record))
    _refused(ws, "(c)", pairs)
    vs.write_text(saved)

    # no saved timings at all
    path.unlink()
    _refused(ws, "(a)", pairs)
    path.write_bytes(original)
    assert run_tuned_pairs(ws, bracket_max=UNIT_BRACKET)  # all restored: accepted again
