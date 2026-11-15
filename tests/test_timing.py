"""Timed passes: rotated order, references in the same passes, the statistic."""
import numpy as np

from budget_beam import timing
from budget_beam.evaluate import Resamples, paired_time_ci, time_ratio_per_pass
from budget_beam.timing import KernelRun, ReferenceRun, pass_orders, time_runs


def test_pass_orders_rotate_every_pass():
    names = list("abcdef")
    orders = pass_orders(names, 5)
    assert orders[0] == names and all(sorted(o) == names for o in orders)
    assert len({o[0] for o in orders}) == 5            # a different run leads every pass
    for name in names:                                 # every run moves around the pass
        assert len({o.index(name) for o in orders}) >= 4
    assert pass_orders(["a"], 3) == [["a"]] * 3


class _FakeReference:
    """A whole-pass reference that logs when it is called."""
    name = "fake_reference"

    def __init__(self, log):
        self.log = log

    def time_pass(self, queries, k, list_size):
        self.log.append(("ref", len(queries)))
        n = len(queries)
        return {"ids": np.zeros((n, k), np.int32),
                "dists": np.full((n, k), np.inf, np.float32), "seconds": None,
                "total_s": 1e-3 * n}


def test_references_are_timed_in_the_same_passes(workspace, monkeypatch):
    log = []
    real = timing._kernel_pass

    def logged(session, queries, run):
        log.append((run.schedule[0], len(queries)))
        return real(session, queries, run)

    monkeypatch.setattr(timing, "_kernel_pass", logged)
    queries, kth = workspace.bundle.test[:60], workspace.bundle.kth_test[:60]
    runs = {"fixed32": KernelRun([32]), "fixed64": KernelRun([64]),
            "ref": ReferenceRun(_FakeReference(log), 32)}
    out = time_runs(workspace.graph, queries, kth, runs, 10, reps=3, warmup=5)
    timed = [entry for entry in log if entry[1] == 60]  # after the warm-up
    expected = [{"fixed32": (32, 60), "fixed64": (64, 60), "ref": ("ref", 60)}[name]
                for order in pass_orders(list(runs), 3) for name in order]
    assert timed == expected
    assert log[:3] == [(32, 5), (64, 5), ("ref", 5)]  # one warm-up of every run first

    fixed = out["fixed32"]
    assert fixed["pass_seconds"].shape == (3, 60)
    assert np.array_equal(fixed["seconds"], fixed["pass_seconds"].min(0))
    assert np.isclose(fixed["svc_s"], fixed["seconds"].mean())
    assert np.allclose(fixed["pass_means"], fixed["pass_seconds"].mean(1))
    ref = out["ref"]
    assert ref["seconds"] is None and np.allclose(ref["pass_means"], 1e-3)
    assert np.isclose(ref["svc_s"], 1e-3)

    rs = Resamples(60, 3, n_boot=100)
    ratio, lo, hi = paired_time_ci(out["fixed64"], fixed, rs)
    assert lo <= ratio <= hi and ratio > 1  # a deeper search is slower
    assert len(time_ratio_per_pass(out["fixed64"], fixed)) == 3
    assert paired_time_ci(ref, fixed, rs) is not None  # whole-pass rows get intervals too
