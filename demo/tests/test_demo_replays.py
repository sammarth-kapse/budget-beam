"""demo/replays.py: every test query gets the export's entry (same code, same counted
fields as the export's stored queries), its run count and label, and an index; a
counted field that differs from the export stops the run; nothing is written elsewhere."""
import json

import numpy as np
import pytest

from demo import replays
from demo.export import write as write_export

from .conftest import CONFIG

RUNS = 2


@pytest.fixture(scope="module")
def store(demo_doc, demo_ws, demo_data):
    write_export(demo_doc, CONFIG["name"])
    index = replays.build(demo_ws.config, runs=RUNS, progress=lambda text: None)
    return index, replays.folder(CONFIG["name"])


def test_every_test_query_has_the_export_entry_shape(store, demo_ws, demo_doc):
    index, folder = store
    rows = sorted(int(i) for i in demo_ws.half_b)
    assert index["test_indices"] == rows and index["n"] == len(rows)
    assert index["probe_runs"] == RUNS and "not a recorded result" in index["label"]
    assert json.loads((folder / "index.json").read_text())["test_indices"] == rows
    files = sorted(int(p.stem) for p in folder.glob("*.json") if p.stem != "index")
    assert files == rows
    keys = set(demo_doc["queries"][0])
    for i in rows[:25]:
        doc = json.loads((folder / f"{i}.json").read_text())
        assert set(doc) == keys | {"meta"} and doc["test_index"] == i
        assert doc["meta"]["probe_runs"] == RUNS and doc["meta"]["label"] == replays.LABEL
        assert doc["probe"]["path"]["runs"] == RUNS
        for key, rules in doc["rules"].items():
            for m, stop in rules.items():
                assert (stop is None) == (m not in doc["probe"]["targets"][key])


def test_stored_export_queries_are_equal_in_every_counted_field(store, demo_doc):
    index, folder = store
    assert index["export_check"]["equal"] == len(demo_doc["queries"]) > 0
    for q in demo_doc["queries"]:
        doc = json.loads((folder / f"{q['test_index']}.json").read_text())
        assert doc["meta"]["counted_check"] == "equal to the export's stored entry"
        for key in replays.COUNTED:
            assert doc[key] == q[key], key
        assert replays.counted_part(doc) == replays.counted_part(q)


def test_a_counted_difference_stops_the_run(demo_doc):
    q = demo_doc["queries"][0]
    other = json.loads(json.dumps(q))
    key = next(iter(other["rules"]))
    stop = next(s for s in other["rules"][key].values() if s is not None)
    stop["dist"] += 1
    with pytest.raises(RuntimeError, match="differ from the export"):
        replays.check_stored(other, q)
    replays.check_stored(json.loads(json.dumps(q)), q)  # equal entries pass


def test_estimate_writes_nothing(demo_ws, demo_data, tmp_path, monkeypatch):
    monkeypatch.setattr(replays, "folder", lambda name: tmp_path / "never")
    got = replays.build(demo_ws.config, runs=1, progress=lambda text: None, limit=3)
    assert got["n"] == 3 and not (tmp_path / "never").exists()
    assert np.isfinite(got["seconds_per_query"])
