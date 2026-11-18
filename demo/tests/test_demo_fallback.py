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
    assert draw(doc, "0.95", tmp_path / "x.png").exists()


def test_recorded_lines_copy_values_and_say_none():
    rec = {"pareto_budget_beam": {"path": "p", "time_speedup": [1.33, 1.25, 1.4],
                                  "baseline": "fixed", "git_sha": "a", "committed_in": "b"},
           "pareto_vs_rule_seconds": {"path": "none"},
           "tuned_pairs_v1_vs_one_shot_cap256_seconds": {"path": "none"},
           "caps_timed_v1_vs_one_shot_chosen_seconds": {"path": "none"},
           "caps_timed_v1_vs_one_shot_best_seconds": {
               "path": "q", "ratio": None, "best_row": "at32", "best_cap": 384,
               "best_status": "not timed (grid at32)", "git_sha": "c", "committed_in": "d"}}
    lines = recorded_lines(rec)
    assert "1.33x [1.25, 1.40]" in lines[0]
    assert lines[1] == "vs best other rule: none"
    assert "not timed (grid at32)" in lines[-1]
    assert CAPTION == "illustration: counted replays of held-out queries; not a reported result"
