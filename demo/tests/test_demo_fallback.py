"""The fallback figure reads only the export's JSON and writes one PNG beside it."""
import json

import pytest

pytest.importorskip("matplotlib")

from demo.fallback import CAPTION, draw, main, recorded_lines  # noqa: E402
from demo.export import write  # noqa: E402


def test_fallback_draws_from_the_json_alone(demo_doc, tmp_path, monkeypatch):
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    write(demo_doc, "demo_unit")
    before = {p.name for p in (tmp_path / "demo").iterdir()}
    main(["--exp", "demo_unit", "--target", "0.95"])
    after = {p.name for p in (tmp_path / "demo").iterdir()}
    assert after - before == {"fallback_demo_unit_0.95.png"}
    assert (tmp_path / "demo" / "fallback_demo_unit_0.95.png").stat().st_size > 10_000


def test_fallback_draws_a_target_without_a_loss(demo_doc, tmp_path):
    doc = json.loads(json.dumps(demo_doc))
    doc["targets"]["0.95"]["picks"]["loss"] = None
    doc["targets"]["0.95"]["picks"]["typical"] = None
    assert draw(doc, "0.95", tmp_path / "x.png").exists()


def test_recorded_lines_copy_values_and_say_none(demo_doc):
    rec = {"rows": [
        {"method": "budget_beam", "status": "recorded", "time": {"ratio": [1.33, 1.25, 1.4],
         "verdict": "win"}, "sources": [{"found": True, "git_sha": "a", "committed_in": "b"}]},
        {"method": "one_shot_best", "tuned": True, "status": "not timed (grid at32)",
         "time": None, "dist": None, "counted": {"ratio": [1.1, 1.07, 1.15]},
         "sources": [{"found": True, "git_sha": "c", "committed_in": "d"}]},
        {"method": "patience", "status": "no record", "time": None, "dist": None,
         "sources": [{"found": False, "path": "x"}]}]}
    lines = recorded_lines(rec)
    assert "1.33x [1.25, 1.40]" in lines[0] and "made at a, committed in b" in lines[0]
    assert "not timed (grid at32)" in lines[1] and "1.10x [1.07, 1.15]" in lines[1]
    assert lines[2] == "patience: no record  [no record]"
    assert CAPTION.startswith("illustration: counted replays of held-out queries")
