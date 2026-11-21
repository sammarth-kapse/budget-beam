"""The recorded `loaded` rows (task B1, part A) are copies: every value equals its file,
every record file has one row, and what the records do not hold is null, "not recorded"."""
import json

from demo.load import REPO
from demo.loadrec import EXPERIMENTS, NOT_IN_RECORD, ROW_FIELDS, recorded
from demo.loadview import MEASURES
from demo.recorded import clean


def test_every_recorded_value_equals_its_file():
    doc = recorded(REPO)
    assert doc["schema"] == "bb.loadtest/1"
    assert doc["label"] == "recorded, quiet machine (quiet run 2, Nov 15)"
    assert [e["experiment"] for e in doc["experiments"]] == list(EXPERIMENTS)
    for exp in doc["experiments"]:
        files = sorted((REPO / "results" / exp["experiment"] / "loaded").glob("*.json"))
        assert len(exp["rows"]) == len(files) == 18
        assert {r["source"]["path"] for r in exp["rows"]} == \
            {str(f.relative_to(REPO)) for f in files}
        for row in exp["rows"]:
            record = json.loads((REPO / row["source"]["path"]).read_text())
            for f in ROW_FIELDS:
                assert row[f] == clean(record[f]), (row["source"]["path"], f)
            assert row["source"]["made_at"] == record["git_sha"]
            assert row["source"]["chip"] == record["chip"]
            assert row["source"]["date"] == record["date"]
            assert row["source"]["committed_in"] and row["source"]["changed"] is False
            for f in NOT_IN_RECORD:
                assert row[f] is None and row["reasons"][f] == "not recorded"
        for mid, points in exp["open_loop"]["series"].items():
            rows = [r for r in exp["rows"] if r["method"] == mid]
            assert [p["load"] for p in points] == sorted(r["load"] for r in rows)
            for p in points:
                (r,) = [r for r in rows if r["load"] == p["load"]]
                assert all(p[f] == r[f] for f in MEASURES)
        statuses = {m["id"]: m["status"] for m in exp["methods"]}
        assert statuses["one_shot"] == statuses["one_shot_chosen"] == "not run"
        assert exp["open_loop"]["series"]["one_shot"] == []
        assert exp["closed_loop"] is None and exp["closed_loop_reason"].startswith("not run")
        assert exp["capacity"]["fixed"]["median_per_s"] == exp["rows"][0]["fixed_capacity_per_s"]
