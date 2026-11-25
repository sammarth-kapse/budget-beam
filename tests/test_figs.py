"""Task W1: every report script runs on the committed records, and every number in
report/numbers.json points to an existing record field holding that value."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from scripts.figs import all as figs_all  # noqa: E402
from scripts.figs import checks  # noqa: E402
from scripts.figs import common as C  # noqa: E402

NUMBERS = C.REPO / "report" / "numbers.json"


def _value(raw):
    if isinstance(raw, list) and len(raw) == 3:
        return C.ratio3(raw)
    return raw


def _same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=0, abs_tol=0)
    return a == b


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    out = tmp_path_factory.mktemp("report")
    old = C.OUT
    C.OUT = out
    try:
        outs = figs_all.run_all(skip_f1=True)
    finally:
        C.OUT = old
    return out, outs


def test_every_script_writes_its_files(made):
    out, outs = made
    ids = {o.ident for o in outs}
    assert ids == {m for m in ("F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11",
                               "T0", "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9",
                               "T9b", "T10", "T11", "T12", "T13")}
    for o in outs:
        assert o.files and all(Path(p).exists() and Path(p).stat().st_size > 0 for p in o.files)
        if o.kind == "figure":
            assert (out / "figs" / f"{o.ident}.pdf").exists()
            assert (out / "figs" / f"{o.ident}.png").exists()
        else:
            assert (out / "tables" / f"{o.ident}.md").exists()
            assert (out / "tables" / f"{o.ident}.tex").exists()
    for ident in ("F2", "F3", "F4", "F7", "F8", "F10", "F11"):
        assert (out / "slides" / f"{ident}.png").exists()


def test_committed_numbers_match_a_fresh_run(made):
    _, outs = made
    fresh = sorted((e for o in outs for e in o.numbers.entries), key=lambda e: e["key"])
    committed = json.loads(NUMBERS.read_text())
    assert [e["key"] for e in committed] == [e["key"] for e in fresh]
    assert json.dumps(committed, sort_keys=True) == json.dumps(
        json.loads(json.dumps(fresh, allow_nan=False)), sort_keys=True)


def test_committed_tables_match_a_fresh_run(made):
    out, _ = made
    for path in sorted((out / "tables").iterdir()):
        assert path.read_text() == (C.REPO / "report" / "tables" / path.name).read_text(), path.name


def test_every_number_points_to_its_record_field():
    entries = json.loads(NUMBERS.read_text())
    assert entries
    for e in entries:
        for key in ("key", "value", "interval", "verdict", "record", "field", "git_sha",
                    "committed_in"):
            assert key in e, (e["key"], key)
        inputs = e.get("inputs")
        if inputs:  # a derived value: every input must resolve
            for i in inputs:
                rec = C._load(i["record"])
                rec.at(i["field"])
                assert rec.committed_in == i["committed_in"]
            continue
        rec = C._load(e["record"])
        got = _value(rec.at(e["field"]))
        if isinstance(got, list):
            assert _same(got[0], e["value"]), e["key"]
            assert (None if got[1] is None else [got[1], got[2]]) == e["interval"], e["key"]
        else:
            assert _same(got, e["value"]) or got == e["value"], e["key"]
        assert rec.git_sha == e["git_sha"] and rec.committed_in == e["committed_in"], e["key"]


def test_refuses_missing_dirty_and_uncommitted(monkeypatch):
    with pytest.raises(C.RecordError, match="missing"):
        C.load("no_such_experiment", "pareto", "0.95_budget_beam.json")
    rel = "results/msmarco1m/pareto/0.95_budget_beam.json"
    last, _ = C._git_state()
    C._load.cache_clear()
    monkeypatch.setattr(C, "_git_state", lambda: (last, frozenset({rel})))
    with pytest.raises(C.RecordError, match="uncommitted"):
        C._load(rel)
    monkeypatch.setattr(C, "_git_state", lambda: ({}, frozenset()))
    with pytest.raises(C.RecordError, match="not committed"):
        C._load(rel)
    C._load.cache_clear()


def test_verdict_words():
    assert C.word("win", [1.04, 1.003, 1.07]) == "marginal win"
    assert C.word("win", [1.2, 1.15, 1.26]) == "win"
    assert C.rule_verdict([0.97, 0.80, 1.16]) == "tie"
    assert C.rule_verdict([0.98, None, None]) == "unknown"
    assert C.rule_verdict(None) == "out of range"
    assert C.fmt([1.3310, 1.2546, 1.3968]) == "1.33x [1.25, 1.40]"


def test_checks_hold_on_the_committed_records():
    bad = [r for r in checks.run() if not r[3]]
    assert not bad, bad


def test_shas_have_a_fixed_width():
    """git's own short form grows with the repository; printed shas must not."""
    assert C.short("d7382da2f00d") == "d7382da"
    assert C.short(None) is None
    for e in json.loads(NUMBERS.read_text()):
        for i in [e] + e.get("inputs", []):
            assert len(i["committed_in"]) == C.SHA_WIDTH, e["key"]
            assert i["git_sha"] is None or len(i["git_sha"]) == C.SHA_WIDTH, e["key"]
