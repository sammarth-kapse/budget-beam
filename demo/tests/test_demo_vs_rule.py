"""`targets[t].recorded.vs_rule` (task K1.5): the best-other-rule pair at every curve
target, copied from pareto/vs_rule_<t>_seconds.json, never computed."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from demo.load import REPO
from demo.recorded import clean, recorded, vs_rule

RESULTS = REPO / "results"
TARGETS = (0.9, 0.92, 0.95, 0.97, 0.98, 0.99)
EXPORTED = ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m", "msmarco1m_vamana_ssd")


def _experiments() -> list[str]:
    return sorted(p.parent.parent.name for p in RESULTS.glob("*/pareto/vs_rule_0.95_seconds.json"))


def _same(block: dict, record: dict) -> None:
    assert block["rival"] == record.get("rival")
    assert block["verdict"] == record.get("verdict")
    want = clean(record.get("ratio"))
    assert block["ratio"] == (None if want is None or want[0] is None else want)
    assert block["status"] == ("recorded" if record.get("rival") else "out of range")
    if block["status"] != "recorded":
        assert block["reason"]


@pytest.mark.parametrize("experiment", _experiments())
def test_vs_rule_equals_its_record_at_every_target(experiment):
    base = Path("results") / experiment
    for t in TARGETS:
        path = REPO / base / "pareto" / f"vs_rule_{t}_seconds.json"
        block = vs_rule(REPO, base, t)
        assert block["source"]["path"] == str(base / "pareto" / f"vs_rule_{t}_seconds.json")
        if not path.exists():
            assert block["status"] == "no record" and block["reason"]
            continue
        _same(block, json.loads(path.read_text()))


def test_ssd_at_099_is_a_tie_with_one_shot():
    block = recorded(REPO, "msmarco1m_vamana_ssd", 0.99, "msmarco1m_vamana")["vs_rule"]
    assert block["status"] == "recorded" and block["rival"] == "one_shot"
    assert [round(x, 2) for x in block["ratio"]] == [0.97, 0.80, 1.16]
    assert block["verdict"] == "tie"


def test_out_of_range_reasons():
    gone = vs_rule(REPO, Path("results/msmarco1m_vamana"), 0.9)
    assert gone["status"] == "out of range" and "Budget Beam does not reach" in gone["reason"]
    alone = vs_rule(REPO, Path("results/msmarco1m_vamana"), 0.92)
    assert alone["status"] == "out of range" and "no other rule reaches" in alone["reason"]
    missing = vs_rule(REPO, Path("results/no_such_experiment"), 0.95)
    assert missing["status"] == "no record"


def test_overview_keeps_the_headline_targets_only():
    from app.server.overview import TARGETS as HEADLINE, overview
    doc = overview(REPO)
    assert HEADLINE == (0.95, 0.97)
    for block in doc["experiments"] + doc["separate"]:
        assert [r["target"] for r in block["rows"]] == [0.95, 0.97]


def test_ssd_fixture_carries_the_field():
    fixture = json.loads((REPO / "demo/fixtures/export_msmarco1m_vamana_ssd_0.95.json").read_text())
    block = fixture["targets"]["0.95"]["recorded"]["vs_rule"]
    _same(block, json.loads((RESULTS / "msmarco1m_vamana_ssd/pareto/"
                             "vs_rule_0.95_seconds.json").read_text()))


@pytest.mark.parametrize("experiment", EXPORTED)
def test_real_exports_carry_the_field(experiment):
    path = Path(os.environ.get("BUDGET_BEAM_DATA", REPO / "data")) / "demo" / f"{experiment}.json"
    if not path.exists():
        pytest.skip(f"no export at {path}")
    doc = json.loads(path.read_text())
    for key, target in doc["targets"].items():
        record = RESULTS / experiment / "pareto" / f"vs_rule_{key}_seconds.json"
        block = target["recorded"]["vs_rule"]
        if record.exists():
            _same(block, json.loads(record.read_text()))
        else:
            assert block["status"] == "no record"
