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
from scripts.figs import t14_bgebase as T14  # noqa: E402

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
                               "T9b", "T10", "T11", "T12", "T13", "T14")}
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


def test_t14_numbers_equal_their_record_fields(made):
    """Every T14 number is a record field; every class follows the rule on the two record
    intervals; every tally counts the cells' verdicts."""
    _, outs = made
    out = next(o for o in outs if o.ident == "T14")
    entries = {e["key"]: e for e in out.numbers.entries}
    copied = [e for e in entries.values() if "inputs" not in e]
    assert copied
    for e in copied:
        got = _value(C._load(e["record"]).at(e["field"]))
        if isinstance(got, list):
            assert _same(got[0], e["value"]), e["key"]
            assert (None if got[1] is None else [got[1], got[2]]) == e["interval"], e["key"]
        else:
            assert got == e["value"], e["key"]
    for _, small, base in T14.GRAPHS:
        for t in C.HEADLINE:
            rs, rb = (C.ratio3(C.load(x, "pareto", f"{C.tkey(t)}_budget_beam.json")
                               .get("time_speedup")) for x in (small, base))
            assert entries[f"T14.{base}.{t}.class"]["verdict"] == T14.rule_class(rb, rs)
    for (kind, graph, emb), words in out.tallies.items():
        exp = dict((g, (s_, b)) for g, s_, b in T14.GRAPHS)[graph][EMB_INDEX[emb]]
        assert len(words) == len(C.TARGETS)
        for w in set(words):
            assert entries[f"T14.{exp}.tally_{kind}.{w.replace(' ', '_')}"]["value"] == \
                words.count(w)
        if kind == "tuned":
            assert words == [entries[f"T14.{exp}.{t}.tuned_cell"]["verdict"] for t in C.TARGETS]


EMB_INDEX = {"bge-small": 0, "bge-base": 1}


@pytest.mark.parametrize("base, small, want", [
    (None, [1.3, 1.2, 1.4], "gone"),                        # out of range
    ([1.0, 0.95, 1.05], [1.3, 1.2, 1.4], "gone"),            # holds 1
    ([1.1, 1.0, 1.2], [1.3, 1.2, 1.4], "gone"),              # lower end at 1
    ([0.9, 0.8, 0.99], [1.3, 1.2, 1.4], "reversed"),         # upper end below 1
    ([0.95, 0.9, 1.0], [1.3, 1.2, 1.4], "reversed"),         # upper end at 1
    ([1.6, 1.5, 1.7], [1.3, 1.2, 1.4], "larger"),            # lower end above small's upper
    ([1.5, 1.4, 1.6], [1.3, 1.2, 1.4], "holds"),             # lower end at small's upper
    ([1.3, 1.25, 1.35], [1.3, 1.2, 1.4], "holds"),
    ([1.15, 1.1, 1.21], [1.3, 1.2, 1.4], "holds"),           # upper end above small's lower
    ([1.15, 1.1, 1.2], [1.3, 1.2, 1.4], "smaller"),          # upper end at small's lower
    ([1.1, 1.05, 1.15], [1.3, 1.2, 1.4], "smaller"),
    ([1.1, 1.0000001, 1.15], [1.3, 1.2, 1.4], "smaller"),    # lower end just above 1
    ([1.2, None, None], [1.3, 1.2, 1.4], "no class (no interval)"),
    ([1.2, 1.1, 1.3], None, "no class (no bge-small interval)"),
    ([1.05, 1.01, 1.1], [0.9, 0.85, 0.95], "larger"),        # small reversed, base above 1
    ([0.97, 0.9, 1.05], [0.9, 0.85, 0.95], "gone"),          # above small's upper, holds 1
])
def test_t14_class_rule(base, small, want):
    assert T14.rule_class(base, small) == want
