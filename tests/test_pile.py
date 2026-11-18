"""The pile (bb/pile.h) against the pre-IMP-O2 pile (bb/pile_eager.h) and the
pile microbenchmark's logger (bb/pile_bench.h, task IMP-O2)."""
import numpy as np
import pytest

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


@pytest.mark.parametrize("seed", range(40))
def test_pile_returns_the_eager_piles_sequence(seed):
    """On random orders of adds, widens (takes of 0 to more than held), counts
    and clears, with tied distances, far batches no widen reaches for a while,
    and taken entries added again (as an evicted result is), the pile returns
    exactly what the pre-IMP-O2 pile returns, in the same order."""
    rng = np.random.default_rng(seed)
    piles = (_core.Pile(), _core.EagerPile())
    next_id, held_out = 0, []
    for _ in range(int(rng.integers(50, 120))):
        op = rng.random()
        if op < 0.02:
            for p in piles:
                p.clear()
            held_out = []
        elif op < 0.45:
            # a batch: near, far (often unreached) or a mix, with integer ties
            lo = float(rng.choice([0, 0, 20, 60]))
            n = int(rng.integers(0, 60))
            dists = (lo + rng.integers(0, 25, n)).astype(np.float32)
            readd = [held_out.pop(int(rng.integers(len(held_out))))
                     for _ in range(min(len(held_out), int(rng.integers(0, 4))))]
            batch = [(float(d), next_id + i) for i, d in enumerate(dists)] + readd
            next_id += n
            for i in rng.permutation(len(batch)):
                for p in piles:
                    p.add(*batch[i])
        elif op < 0.85:
            n = int(rng.choice([0, 0, 1, 2, 5, 8, 16, 40, 200]))
            got = [p.take(n) for p in piles]
            assert got[0] == got[1]
            held_out += got[0]
        else:
            limit = float(rng.integers(0, 90))
            assert piles[0].count_within(limit) == piles[1].count_within(limit)
        assert len(piles[0]) == len(piles[1])
    for limit in (0.0, 10.0, 30.0, 1e9):
        assert piles[0].count_within(limit) == piles[1].count_within(limit)
    got = [p.take(10 ** 6) for p in piles]
    assert got[0] == got[1] and got[0] == sorted(got[0])
