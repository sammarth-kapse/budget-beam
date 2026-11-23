"""Task R1: a real-load run's summary copied into results/ is a copy (every value equal to
its run.json), written once, and never writes to the source folder."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from demo.load import REPO
from demo.realload_record import (LABEL, RecordRefused, copy_run, record_doc, table)

# Read at import, before any fixture points BUDGET_BEAM_DATA at a temporary folder.
REAL_DATA = Path(os.environ.get("BUDGET_BEAM_DATA", "data")).expanduser()
COMMITTED = (("msmarco1m", "20261121-104315"), ("gist1m", "20261121-121844"))
OWN = ("label", "source_label", "record")


def _run(folder: Path, status: str = "complete") -> dict:
    folder.mkdir(parents=True)
    run = {"schema": "bb.loadtest/1", "kind": "real_load", "status": status,
           "label": "this laptop, real load; not a committed quiet-machine record",
           "experiment": "synth", "run_id": "r1", "git_sha": "abc1234", "git_dirty": False,
           "chip": "Apple M1 Pro", "date": "2026-11-21", "quiet": True,
           "quiet_checks": [{"when": "start", "ok_to_start": True}],
           "how": {"workers": 2, "target": 0.97, "n_test_queries": 10},
           "methods": {"fixed": {"status": "run", "reason": None, "knob_calibration": 40.0,
                                 "knob": 40.0, "cap": None, "load_gain": 0.0}},
           "capacity": {"fixed": [{"repeat": 0, "per_s": 123.5, "quiet_check": 1}]},
           "runs": [{"n": 0, "kind": "open_loop", "method": "fixed", "load": 0.5,
                     "clients": None, "repeat": 0, "file": "requests_0.npz",
                     "measures": {"rate_per_s": 60.0, "latency_ms_p99": 1.25,
                                  "overloaded": False},
                     "latency_quantiles_ms": [0.1, 0.2, 0.3]}]}
    (folder / "run.json").write_text(json.dumps(run))
    (folder / "requests_0.npz").write_bytes(b"per-request data")
    return run


def _listing(folder: Path) -> dict:
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}


def _equal_to_source(doc: dict, run: dict, raw: bytes) -> None:
    assert {k: v for k, v in doc.items() if k not in OWN} == \
        {k: v for k, v in run.items() if k != "label"}
    assert doc["label"] == LABEL and doc["source_label"] == run["label"]
    assert doc["record"]["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert doc["record"]["made_at"] == run["git_sha"]
    assert doc["record"]["not_copied_files"] == sorted({r["file"] for r in run["runs"]})


def test_copy_equals_the_run_and_is_written_once(tmp_path):
    root, repo = tmp_path / "loadtest", tmp_path / "repo"
    run = _run(root / "synth" / "r1")
    before = _listing(root / "synth" / "r1")
    out = copy_run("synth", "r1", repo=repo, root=root)
    assert out == repo / "results" / "synth" / "realload"
    assert sorted(p.name for p in out.iterdir()) == ["run.json", "table.txt"]
    doc = json.loads((out / "run.json").read_text())
    _equal_to_source(doc, run, (root / "synth" / "r1" / "run.json").read_bytes())
    assert (out / "table.txt").read_text() == table(doc)
    assert "123.5" in table(doc) and "1.25" in table(doc)
    assert _listing(root / "synth" / "r1") == before  # the source is never written
    with pytest.raises(RecordRefused, match="exists"):
        copy_run("synth", "r1", repo=repo, root=root)


def test_incomplete_or_missing_runs_are_refused(tmp_path):
    root = tmp_path / "loadtest"
    _run(root / "synth" / "r1", status="running")
    with pytest.raises(RecordRefused, match="not complete"):
        copy_run("synth", "r1", repo=tmp_path / "repo", root=root)
    with pytest.raises(RecordRefused, match="no run.json"):
        copy_run("synth", "r2", repo=tmp_path / "repo", root=root)
    assert not (tmp_path / "repo").exists()


@pytest.mark.parametrize("exp,run_id", COMMITTED)
def test_committed_records_equal_their_runs(exp, run_id):
    out = REPO / "results" / exp / "realload"
    doc = json.loads((out / "run.json").read_text())
    assert (doc["experiment"], doc["run_id"]) == (exp, run_id)
    assert (doc["git_sha"], doc["git_dirty"], doc["chip"], doc["date"], doc["quiet"]) == \
        ("c220cf1", False, "Apple M1 Pro", "2026-11-21", True)
    assert doc["label"] == LABEL and doc["quiet_checks"]
    assert doc["record"]["source_folder"] == f"$BUDGET_BEAM_DATA/app/loadtest/{exp}/{run_id}"
    assert (out / "table.txt").read_text() == table(doc)
    source = REAL_DATA / "app" / "loadtest" / exp / run_id
    if not (source / "run.json").is_file():
        pytest.skip(f"source run not on this machine ({source})")
    raw = (source / "run.json").read_bytes()
    _equal_to_source(doc, json.loads(raw), raw)
    assert record_doc(source) == doc
