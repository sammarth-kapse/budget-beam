"""The loaded step compares Budget Beam and fixed ef at equal (or higher) recall."""
import numpy as np
import pytest

from budget_beam.experiments.loaded import RecallMismatch, matched_knob, run_loaded
from budget_beam.policies import BudgetBeam


def test_matched_knob_lowers_the_price_only_as_far_as_needed(workspace):
    traces_b = workspace.test.subset(workspace.half_b)
    spec = BudgetBeam(workspace.config.search, workspace.models)
    knobs, k = spec.knobs(), workspace.config.k
    rows = np.arange(len(traces_b))
    hits_at = lambda knob: np.rint(traces_b.recall[rows, spec.stops(traces_b, knob)] * k)
    start = knobs[60]
    plans = [np.arange(len(traces_b)), np.arange(0, len(traces_b), 3)]
    # A fixed baseline a little above Budget Beam at `start` on every plan.
    target = hits_at(knobs[90])
    knob = matched_knob(spec, traces_b, start, target, plans)
    assert knob <= start
    assert all(hits_at(knob)[p].sum() >= target[p].sum() for p in plans)
    earlier = knobs[np.flatnonzero(knobs == knob)[0] - 1]
    if earlier <= start:  # the previous, cheaper knob falls short somewhere
        assert any(hits_at(earlier)[p].sum() < target[p].sum() for p in plans)
    # already above the baseline: the calibrated knob is kept
    assert matched_knob(spec, traces_b, start, np.zeros(len(rows)), plans) == start
    with pytest.raises(RecallMismatch):
        matched_knob(spec, traces_b, start, np.full(len(rows), k + 1.0), plans)


def test_loaded_recall_is_at_least_fixed_at_every_level(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # 0.96: on this tiny graph fixed ef calibrated for 0.97 already returns every
    # true neighbour, which no Budget Beam price reaches (run_loaded refuses that).
    load = {"workers": 2, "levels": [0.5, 1.2], "seconds": 0.5, "seeds": 2,
            "target": 0.96, "load_gain": 0.5}
    monkeypatch.setattr(workspace.config, "load", load)
    records = run_loaded(workspace)
    by = {(r["load"], r["policy"]): r for r in records}
    for level in load["levels"]:
        fixed, ours = by[(level, "fixed")], by[(level, "budget_beam")]
        assert ours["recall_mean"] >= fixed["recall_mean"] - 1e-12
        assert ours["recall_gap_vs_fixed"] >= -1e-12 and fixed["recall_gap_vs_fixed"] == 0
        assert ours["knob_source"].startswith("half A")
        assert "recall_gap_vs_fixed" in by[(level, "budget_beam+load_control")]
