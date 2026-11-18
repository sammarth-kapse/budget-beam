"""The pile (bb/pile.h) against the pre-IMP-O2 pile (bb/pile_eager.h) and the
pile microbenchmark's logger (bb/pile_bench.h, task IMP-O2)."""
import numpy as np

from budget_beam import _core


def _dists(keys):
    return (keys >> np.uint64(32)).astype(np.uint32).view(np.float32)


def _count_in_pile(log, q_start, stage, limit):
    """Keys added and not taken by the end of `stage`, within `limit`. A taken
    entry can be evicted from the results and added again, so this counts adds
    minus takes rather than a set difference."""
    a0 = log.add_end[q_start - 1] if q_start else 0
    t0 = log.taken_end[q_start - 1] if q_start else 0
    added = _dists(log.keys[a0: log.add_end[stage]])
    gone = _dists(log.taken[t0: log.taken_end[stage]])
    return int((added <= limit).sum()) - int((gone <= limit).sum())


def test_pile_log_replays_the_search(any_workspace):
    """Both piles, replayed from a logged search, take what the search took, and
    count what a brute force over the logged contents counts."""
    ws = any_workspace
    grid = [int(g) for g in ws.config.grid]
    rng = np.random.default_rng(0)
    picked = ws.half_b[:60]
    stops = rng.integers(0, len(grid), len(picked))
    schedules = [grid[: s + 1] for s in stops]
    queries = ws.bundle.test[picked]
    for keep in (False, True):
        log = _core.pile_log(ws.graph.core, queries, schedules, ws.config.k, keep)
        assert len(log.query_end) == len(picked) and log.query_end[-1] == len(log.take_n)
        counts = {}
        for pile in ("eager", "current"):
            same, counts[pile] = _core.pile_replay_check(log, pile)
            assert same
        assert np.array_equal(counts["eager"], counts["current"])
        q_start = 0
        for end in log.query_end:
            for stage in range(q_start, end):
                limit = log.count_limit[stage]
                if limit < 0:
                    assert counts["current"][stage] == 0
                    continue
                assert counts["current"][stage] == _count_in_pile(log, q_start, stage, limit)
            q_start = end
        for mode in ("adds", "adds_seals", "full", "full_counts"):
            seconds, _ = _core.pile_replay(log, mode, "current")
            assert seconds >= 0
