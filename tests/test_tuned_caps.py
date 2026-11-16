"""Task T1 part B: one-shot and Budget Beam with the cap chosen per target on half A."""
import dataclasses

import numpy as np

from budget_beam import cli
from budget_beam.experiments.tuned_caps import CAPS, PAIRS, run_tuned_caps
from conftest import estimates_outside


def _choices(out):
    return {(r["target"], r["rule"]): r["chosen_cap"] for r in out if r["kind"] == "tuned_caps"}


def test_tuned_caps_records(workspace, unit_targets, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(workspace)
    out = run_tuned_caps(ws)
    assert estimates_outside(out) == []
    targets = ws.config.curve_targets
    choices = [r for r in out if r["kind"] == "tuned_caps"]
    assert {(r["target"], r["rule"]) for r in choices} == {
        (t, rule) for t in targets for rule in ("one_shot", "budget_beam")}
    for r in choices:
        assert len(r["candidates"]) == len(CAPS)  # exhaustive: every cap kept
        reached = [c for c in r["candidates"] if c["reaches_a"]]
        if reached:
            best = min(reached, key=lambda c: c["dist_a"])
            assert r["chosen_cap"] == best["cap"] and r["dist_a_at_target"] == best["dist_a"]
    pairs = [r for r in out if r["kind"] == "tuned_caps_vs"]
    assert {(r["target"], r["pair"], r["cost"]) for r in pairs} == {
        (t, p, c) for t in targets for p in PAIRS for c in ("ndist", "nexp")}
    chosen = _choices(out)
    for r in pairs:
        if r["pair"] == "v1_vs_one_shot_chosen":
            assert r["cap"] == "none" and r["rival_cap"] == chosen[r["target"], "one_shot"]
        if r["pair"] == "one_shot_chosen_vs_one_shot_cap256" and r["cap"] == 256:
            assert np.allclose(r["ratio"], 1.0)  # the same curve on both sides
    folder = ws.config.results_dir / "tuned" / "caps"
    assert len(list(folder.glob("*.json"))) == len(choices) + len(pairs)
    table = cli.format_table("tuned_caps", out)
    assert "chosen_cap" in table and "rival_cap" in table


def test_tuned_caps_choose_on_half_a_only(workspace, unit_targets, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = unit_targets(workspace)
    out = run_tuned_caps(ws)
    # other half-B traces: lower recall, other features, other list curves
    test = ws.test.subset(np.arange(len(ws.test)))  # a copy
    b = ws.half_b
    rng = np.random.default_rng(0)
    test.recall[b] *= 0.9
    test.list_recall[b] *= 0.9
    test.feats[b] += rng.normal(0, 1, test.feats[b].shape).astype(test.feats.dtype)
    other = run_tuned_caps(dataclasses.replace(ws, test=test))
    assert _choices(other) == _choices(out)
    dist_b = lambda rows: [r["dist_b_at_target"] for r in rows if r["kind"] == "tuned_caps"]  # noqa: E731
    assert dist_b(other) != dist_b(out)  # half B did change
