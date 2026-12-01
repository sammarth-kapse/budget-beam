"""UI-3c: the run order of the live and probe timings. Each rule's repetitions run back to back
after one discarded warm-up, the rules' blocks rotate from call to call, the path runs after
the rules as one block per checkpoint (the plain search up to it), and every repetition
(warm-ups included) is still checked. The live timed loop (`time_methods`) has the same blocks."""
from __future__ import annotations

import numpy as np
import pytest

from demo.live import LiveMismatch, time_methods
from demo.probe import WARMUP, ProbeMismatch, block_order, probe

GRID = [16, 32, 64]
WORK = np.array([[10, 1], [20, 2], [40, 4]], dtype=np.uint32)
STOPS = {"a": {"stop": 16, "dist": 10, "calls": 0}, "b": {"stop": 32, "dist": 20, "calls": 0},
         "c": {"stop": 64, "dist": 40, "calls": 0}}
PLANS = {m: ("fixed", s["stop"], [s["stop"]], f"policy-{m}") for m, s in STOPS.items()}
WARM_S, RUN_S = 1.0, 1e-4  # a warm-up's seconds are huge, so any kept one would show
PATH = ["p0", "p1", "p2"]


def _name(schedule, policy) -> str:
    """A rule by its policy; the path (no policy) by its last checkpoint."""
    return f"p{len(schedule) - 1}" if policy is None else policy.removeprefix("policy-")


class RamSession:
    """Stands in for TimedSearch: answers each call as the checked search did, logs it.
    path_s: the seconds of each path checkpoint's kept runs (default: i + 1 times RUN_S)."""

    def __init__(self, wrong: str | None = None, wrong_at: int = 0, path_s=None, bad_path=False):
        self.log: list[str] = []
        self.wrong, self.wrong_at, self.bad_path = wrong, wrong_at, bad_path
        self.path_s = path_s or [RUN_S * (i + 1) for i in range(len(GRID))]

    def _seconds(self, name: str, default: float) -> float:
        first = not self.log or self.log[-1] != name
        self.log.append(name)
        return WARM_S if first else default

    def run_instrumented_stages(self, query, schedule, policy):
        name = _name(schedule, policy)
        nth = sum(1 for n in self.log if n == name)
        if name.startswith("p"):
            n = len(schedule)
            seconds = self._seconds(name, self.path_s[n - 1])
            work = WORK[:n].copy()
            if self.bad_path and n == 2:
                work[1, 0] += 1
            return {"stage": np.arange(n), "stage_work": work, "final_list": schedule[-1],
                    "ndist": int(work[-1, 0]), "seconds": seconds,
                    "stage_seconds": np.full(n, seconds)}
        seconds = self._seconds(name, RUN_S)
        stop = dict(STOPS[name])
        if name == self.wrong and nth == self.wrong_at:
            stop["stop"] += 1
        return {"stage": np.array([0]), "stage_work": WORK[:1].copy(), "final_list": stop["stop"],
                "ndist": stop["dist"], "seconds": seconds, "stage_seconds": np.array([seconds])}

    def run_pass(self, query, schedule, policy):
        """The timed loop: whole-query seconds only."""
        name = _name(schedule, policy)
        nth = sum(1 for n in self.log if n == name)
        seconds = self._seconds(name, RUN_S)
        s = dict(STOPS[name])
        if name == self.wrong and nth == self.wrong_at:
            s["dist"] += 1
        return {"final_list": np.array([s["stop"]]), "work": np.array([[s["dist"], 1]]),
                "seconds": np.array([seconds])}


class SsdSession:
    """Stands in for SsdTimedSearch (no clock at each checkpoint)."""

    def __init__(self):
        self.log: list[str] = []

    def run_instrumented_pass(self, query, schedule, policy):
        name = _name(schedule, policy)
        first = not self.log or self.log[-1] != name
        self.log.append(name)
        s = STOPS[name]
        return {"final_list": np.array([s["stop"]]), "work": np.array([[s["dist"], 1]]),
                "model_calls": np.array([0]), "seconds": np.array([WARM_S if first else RUN_S]),
                "feature_s": np.array([0.0]), "policy_s": np.array([0.0])}


def _blocks(log: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for name in log:
        if out and out[-1][0] == name:
            out[-1] = (name, out[-1][1] + 1)
        else:
            out.append((name, 1))
    return out


def test_each_rule_runs_back_to_back_after_a_warm_up_and_the_path_runs_last():
    runs = 4
    session = RamSession()
    got = probe(session, GRID, np.zeros(4), PLANS, STOPS, WORK, runs=runs, shift=1)
    # One block per rule, then one per path checkpoint: no repetition follows another rule's
    # or the path's except at a block start; the rules rotated by the shift; the path last.
    assert _blocks(session.log) == [(n, runs + WARMUP) for n in ["b", "c", "a", *PATH]]
    # The warm-ups are discarded: every kept repetition took its own seconds.
    for run in got["methods"].values():
        assert run["runs"] == runs
        assert run["total_us"] == run["p90_us"] == pytest.approx(RUN_S * 1e6)
    path = got["path"]
    assert path["list"] == GRID and path["stage"] == [0, 1, 2] and path["runs"] == runs
    # stage_us[i] is checkpoint i's own block's median total.
    assert path["stage_us"] == [pytest.approx(RUN_S * 1e6 * (i + 1)) for i in range(len(GRID))]
    assert path["total_us"] == pytest.approx(path["stage_us"][-1])
    assert "path_note" not in got


def test_a_path_that_is_not_monotone_is_kept_as_measured_and_named():
    measured = [3e-4, 2e-4, 4e-4]
    got = probe(RamSession(path_s=measured), GRID, np.zeros(4), PLANS, STOPS, WORK, runs=3, shift=0)
    assert got["path"]["stage_us"] == [pytest.approx(s * 1e6) for s in measured]
    assert got["path_note"] == "checkpoint times measured separately; not monotone at L 32"


def test_the_rules_blocks_rotate_from_call_to_call():
    orders = []
    for _ in range(3):
        session = RamSession()
        probe(session, GRID, np.zeros(4), PLANS, STOPS, WORK, runs=2)
        orders.append([name for name, _ in _blocks(session.log)])
    assert all(order[-3:] == PATH for order in orders)
    assert len({tuple(order[:3]) for order in orders}) == 3
    assert block_order(["a", "b", "c", "p"], 2, "p") == ["c", "a", "b", "p"]


@pytest.mark.parametrize("at", [0, 3])  # the warm-up, and a kept repetition
def test_a_wrong_stop_still_raises(at):
    with pytest.raises(ProbeMismatch, match="b: an instrumented run stopped elsewhere"):
        probe(RamSession(wrong="b", wrong_at=at), GRID, np.zeros(4), PLANS, STOPS, WORK, runs=4, shift=0)


def test_a_path_checkpoint_off_the_cached_trace_still_raises():
    with pytest.raises(ProbeMismatch, match=r"left the cached trace's path \(checkpoint 1\)"):
        probe(RamSession(bad_path=True), GRID, np.zeros(4), PLANS, STOPS, WORK, runs=2, shift=0)


def test_the_ssd_totals_follow_the_same_order():
    runs = 3
    session = SsdSession()
    got = probe(session, GRID, np.zeros(4), PLANS, STOPS, WORK, runs=runs, shift=2)
    assert _blocks(session.log) == [("c", runs + WARMUP), ("a", runs + WARMUP), ("b", runs + WARMUP)]
    assert got["path"] is None
    for run in got["methods"].values():
        assert run["runs"] == runs and run["total_us"] == pytest.approx(RUN_S * 1e6)


def test_the_live_timed_loop_runs_each_method_back_to_back_after_a_warm_up():
    runs = 5
    session = RamSession()
    got = time_methods(session, np.zeros(4), PLANS, STOPS, runs, shift=1)
    assert _blocks(session.log) == [(n, runs + WARMUP) for n in ["b", "c", "a"]]
    for t in got.values():
        assert t["runs"] == runs
        assert t["median_ms"] == t["p10_ms"] == t["p90_ms"] == pytest.approx(RUN_S * 1e3)
    orders = []
    for _ in range(3):
        session = RamSession()
        time_methods(session, np.zeros(4), PLANS, STOPS, 2)
        orders.append(tuple(name for name, _ in _blocks(session.log)))
    assert len(set(orders)) == 3


@pytest.mark.parametrize("at", [0, 3])
def test_the_live_timed_loop_still_raises_on_a_wrong_stop(at):
    with pytest.raises(LiveMismatch, match="c: a timed run stopped elsewhere"):
        time_methods(RamSession(wrong="c", wrong_at=at), np.zeros(4), PLANS, STOPS, 4, shift=0)
