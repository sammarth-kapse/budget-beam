"""Policies: the live loop and the offline replay must make the same decisions."""
import numpy as np
import pytest

from budget_beam import _core
from budget_beam.calibrate import calibrate, cheapest_knob
from budget_beam.policies import BudgetBeam, OneShot, OneShotStaged, Patience

STAGED = ["budget_beam", "recall_target", "one_shot_staged", "patience"]
ALL = ["fixed", "one_shot"] + STAGED


def _mid_knob(spec):
    knobs = spec.knobs()
    return knobs[len(knobs) // 2]


@pytest.mark.parametrize("name", STAGED)
def test_live_loop_matches_replay(any_k_workspace, name):
    workspace = any_k_workspace
    spec = workspace.specs()[name]
    knobs = spec.knobs()
    rows = np.arange(len(workspace.test))
    for knob in (knobs[len(knobs) // 4], knobs[len(knobs) // 2], knobs[3 * len(knobs) // 4]):
        live = _core.search(workspace.graph.core, workspace.bundle.test,
                            spec.schedule(knob), spec.build(knob), workspace.config.k, 2)
        assert np.array_equal(live["stop_stage"], spec.stops(workspace.test, knob))
        assert np.array_equal(live["final_list"], spec.stop_lists(workspace.test, knob))
        # and the live results are the traced results at that stage
        assert np.array_equal(live["ids"], workspace.test.ids[rows, live["stop_stage"]])


@pytest.mark.parametrize("offset", [-1.0, 0.0, 0.6, 2.0])
def test_one_shot_finishes_with_one_plain_search(any_k_workspace, offset):
    """One prediction, then a plain search to any list size: the live loop ends
    at the predicted size, with the work and answers of a fresh search there."""
    workspace = any_k_workspace
    spec, test = workspace.specs()["one_shot"], workspace.test
    k, grid = workspace.config.k, workspace.config.grid
    live = _core.search(workspace.graph.core, workspace.bundle.test, spec.schedule(offset),
                        spec.build(offset), k, 2)
    lists = spec.stop_lists(test, offset)
    assert np.array_equal(live["final_list"], lists)
    assert lists.min() >= grid[0] and lists.max() <= grid[-1]
    outcome = spec.outcome(test, offset)
    assert np.array_equal(live["work"][:, 0], outcome.ndist)
    assert np.array_equal(live["work"][:, 1], outcome.nexp)
    for size in np.unique(lists)[:: max(1, len(np.unique(lists)) // 6)]:
        rows = np.flatnonzero(lists == size)
        fresh = _core.search(workspace.graph.core, workspace.bundle.test[rows], [int(size)],
                             None, k, 2)
        assert np.array_equal(fresh["ids"], live["ids"][rows])


def test_one_shot_is_not_rounded_to_the_grid(workspace):
    spec = workspace.specs()["one_shot"]
    lists = np.concatenate([spec.stop_lists(workspace.test, knob) for knob in (0.0, 0.5, 1.0)])
    assert len(set(lists.tolist()) - set(workspace.config.grid)) > 10


def test_one_shot_staged_keeps_the_old_rule(workspace):
    """The kept variant rounds the same prediction up to a checkpoint."""
    plain, staged = workspace.specs()["one_shot"], workspace.specs()["one_shot_staged"]
    assert isinstance(plain, OneShot) and isinstance(staged, OneShotStaged)
    for knob in (-0.5, 0.0, 1.0):
        want = plain.stop_lists(workspace.test, knob)
        grid = np.asarray(workspace.config.grid)
        rounded = grid[np.minimum(np.searchsorted(grid, want, side="left"), len(grid) - 1)]
        assert np.array_equal(staged.stop_lists(workspace.test, knob), rounded)


def test_patience_whole_numbers_are_the_classic_rule(workspace):
    """A whole-number knob stops once the top-k is unchanged for that many checkpoints."""
    spec, test = Patience(workspace.config.search), workspace.test
    stable = test.feats[:, :, _core.feature_names().index("stable")]
    for n in (1, 2, 4):
        classic = stable >= n
        classic[:, -1] = True
        assert np.array_equal(spec.stops(test, float(n)), classic.argmax(1))


def test_patience_fractions_lie_between_whole_numbers(workspace):
    spec, test = Patience(workspace.config.search), workspace.test
    for n in (1, 2, 3):
        low, high = spec.stops(test, float(n)), spec.stops(test, float(n + 1))
        mid = spec.stops(test, n + 0.5)
        assert np.all(low <= mid) and np.all(mid <= high)
        assert (mid != low).any() and (mid != high).any()


@pytest.mark.parametrize("name", STAGED)
def test_vectorized_stops_match_cpp_replay(workspace, name):
    spec = workspace.specs()[name]
    knob = _mid_knob(spec)
    replayed = _core.replay(spec.build(knob), workspace.test.feats, workspace.test.work)
    assert np.array_equal(replayed, spec.stops(workspace.test, knob))


@pytest.mark.parametrize("name", ALL)
def test_knobs_run_from_cheap_to_thorough(workspace, name):
    spec = workspace.specs()[name]
    for knobs in (spec.knobs(), spec.ladder_knobs()):
        sample = knobs[:: max(1, len(knobs) // 12)]
        work = [spec.outcome(workspace.test, k).ndist.mean() for k in sample]
        assert np.all(np.diff(work) >= -1e-6)


def test_calibration_reaches_target_on_its_own_data(workspace):
    spec, traces = workspace.specs()["budget_beam"], workspace.test
    knob, ok = cheapest_knob(spec, traces, 0.9)
    assert ok and spec.outcome(traces, knob).recall.mean() >= 0.9
    cal = calibrate(spec, traces, 0.9)
    assert cal.margin >= 0 and cal.knob <= knob  # a margin can only lower the price


def test_tail_controls_match_live_loop(workspace):
    """Rising price and list-size cap: replay and live loop still agree."""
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
    spec = BudgetBeam(workspace.config.search, workspace.models, jump=True, max_list=cap)
    knob = spec.knobs()[200]
    live = _core.search(workspace.graph.core, workspace.bundle.test, spec.schedule(knob),
                        spec.build(knob), workspace.config.k, 2)
    assert np.array_equal(live["stop_stage"], spec.stops(workspace.test, knob))
    rows = np.arange(len(workspace.test))
    assert np.array_equal(live["ids"], workspace.test.ids[rows, live["stop_stage"]])


def test_budget_beam_ladder_ends_at_price_zero_which_never_stops_early(workspace):
    """Its curve reaches as far as the grid: every query ends at the last list size."""
    spec = workspace.specs()["budget_beam"]
    knobs = spec.ladder_knobs()
    assert knobs[-1] == 0.0 and knobs[-2] > 0 and 0.0 not in spec.knobs()
    stops = spec.stops(workspace.test, 0.0)
    assert np.all(stops == workspace.config.search.n_stages - 1)
    live = _core.search(workspace.graph.core, workspace.bundle.test, spec.schedule(0.0),
                        spec.build(0.0), workspace.config.k, 2)
    assert np.array_equal(live["stop_stage"], stops)
    plain = workspace.specs()["fixed"].outcome(workspace.test, workspace.config.grid[-1])
    assert np.array_equal(spec.outcome(workspace.test, 0.0).recall, plain.recall)
