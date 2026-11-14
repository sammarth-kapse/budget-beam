"""Policies: the live loop and the offline replay must make the same decisions."""
import numpy as np
import pytest

from budget_beam import _core
from budget_beam.calibrate import calibrate, cheapest_knob

POLICIES = ["budget_beam", "recall_target", "one_shot", "patience"]


def _mid_knob(spec):
    knobs = spec.knobs()
    return knobs[len(knobs) // 2]


@pytest.mark.parametrize("name", POLICIES)
def test_live_loop_matches_replay(any_workspace, name):
    workspace = any_workspace
    spec = workspace.specs()[name]
    knob = _mid_knob(spec)
    live = _core.search(workspace.graph.core, workspace.bundle.test,
                        spec.schedule(knob), spec.build(knob), workspace.config.k, 2)
    assert np.array_equal(live["stop_stage"], spec.stops(workspace.test, knob))
    # and the live results are the traced results at that stage
    rows = np.arange(len(workspace.test))
    assert np.array_equal(live["ids"], workspace.test.ids[rows, live["stop_stage"]])


@pytest.mark.parametrize("name", POLICIES)
def test_vectorized_stops_match_cpp_replay(workspace, name):
    spec = workspace.specs()[name]
    knob = _mid_knob(spec)
    replayed = _core.replay(spec.build(knob), workspace.test.feats, workspace.test.work)
    assert np.array_equal(replayed, spec.stops(workspace.test, knob))


@pytest.mark.parametrize("name", ["fixed"] + POLICIES)
def test_knobs_run_from_cheap_to_thorough(workspace, name):
    spec = workspace.specs()[name]
    knobs = spec.knobs()
    work = [spec.outcome(workspace.test, k).ndist.mean() for k in knobs[:: max(1, len(knobs) // 12)]]
    assert np.all(np.diff(work) >= -1e-6)


def test_calibration_reaches_target_on_its_own_data(workspace):
    spec, traces = workspace.specs()["budget_beam"], workspace.test
    knob, ok = cheapest_knob(spec, traces, 0.9)
    assert ok and spec.outcome(traces, knob).recall.mean() >= 0.9
    cal = calibrate(spec, traces, 0.9)
    assert cal.margin >= 0 and cal.knob <= knob  # a margin can only lower the price


def test_tail_controls_match_live_loop(workspace):
    """Rising price and list-size cap: replay and live loop still agree."""
    from budget_beam.policies import BudgetBeam
    spec = BudgetBeam(workspace.config.search, workspace.models, price_growth=1.3,
                      max_list=256)
    knob = spec.knobs()[200]
    live = _core.search(workspace.graph.core, workspace.bundle.test, spec.schedule(knob),
                        spec.build(knob), workspace.config.k, 2)
    stops = spec.stops(workspace.test, knob)
    assert np.array_equal(live["stop_stage"], stops)
    assert stops.max() <= workspace.config.grid.index(256)


@pytest.mark.parametrize("cap", [None, 256])
def test_jump_matches_live_loop(workspace, cap):
    """Jumping skips policy calls but must stop exactly where replay says."""
    from budget_beam.policies import BudgetBeam
    spec = BudgetBeam(workspace.config.search, workspace.models, jump=True, max_list=cap)
    knob = spec.knobs()[200]
    live = _core.search(workspace.graph.core, workspace.bundle.test, spec.schedule(knob),
                        spec.build(knob), workspace.config.k, 2)
    assert np.array_equal(live["stop_stage"], spec.stops(workspace.test, knob))
    rows = np.arange(len(workspace.test))
    assert np.array_equal(live["ids"], workspace.test.ids[rows, live["stop_stage"]])
