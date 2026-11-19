"""The queries the demo screen shows, each picked by a stated rule over every
half-B query.

Picks compare Budget Beam with fixed ef matched to its recall on those same
queries (`matched.py`). Ties are broken by test-query index, so a pick depends on
nothing but the stored per-query numbers. Random draws are seeded.
"""
from __future__ import annotations

import numpy as np

RULE_TEXT = {
    "typical": "median distance saving (matched fixed ef's distances minus Budget Beam's) "
               "over all half-B queries; lower median, ties by test index",
    "hard": "recall gained: of the queries where Budget Beam stops after matched fixed ef "
            "(a larger list size) and reaches higher recall, the median by extra distances "
            "(Budget Beam's minus matched fixed ef's); lower median, ties by test index; "
            "null if there is none",
    "hard_median": "median, by extra distances, of the queries where Budget Beam stops at a "
                   "larger list size than matched fixed ef (whatever its recall); lower "
                   "median, ties by test index; null if there is none",
    "loss": "median, by extra distances (Budget Beam's minus matched fixed ef's), of the "
            "queries where Budget Beam needs more distances than matched fixed ef or "
            "reaches lower recall; lower median, ties by test index; null if there is none",
    "easy": "smallest Budget Beam distances; ties by test index",
}
PICKS = tuple(RULE_TEXT)
RANDOM_RULE = ("uniform draws without replacement over all half-B queries "
               "(numpy default_rng(seed).choice), in draw order")


def lower_median(values: np.ndarray, index: np.ndarray, pool: np.ndarray) -> int | None:
    if not len(pool):
        return None
    order = pool[np.lexsort((index[pool], values[pool]))]
    return int(order[(len(order) - 1) // 2])


def smallest(values: np.ndarray, index: np.ndarray, pool: np.ndarray) -> int | None:
    if not len(pool):
        return None
    return int(pool[np.lexsort((index[pool], values[pool]))[0]])


def pools(matched: dict | None, bb: dict) -> dict[str, np.ndarray]:
    """Positions each pick's rule chooses among (None-matched picks have no pool)."""
    every = np.arange(len(bb["ndist"]))
    if matched is None:
        return {"easy": every}
    later = np.flatnonzero(bb["stop"] > matched["stop"])
    return {"typical": every,
            "hard": later[bb["recall"][later] > matched["recall"][later]],
            "hard_median": later,
            "loss": np.flatnonzero((bb["ndist"] > matched["ndist"])
                                   | (bb["recall"] < matched["recall"])),
            "easy": every}


def pick(matched: dict | None, bb: dict, test_index: np.ndarray) -> dict:
    """{pick: its rule, pool size and chosen query, or None}; without a match only
    `easy` is defined (the others compare with matched fixed ef)."""
    pool = pools(matched, bb)
    out: dict = {}
    for name in PICKS:
        if name not in pool:
            out[name] = None
            continue
        if name == "easy":
            position = smallest(bb["ndist"].astype(np.float64), test_index, pool[name])
        else:
            extra = (bb["ndist"] - matched["ndist"]).astype(np.int64)
            position = lower_median(-extra if name == "typical" else extra, test_index,
                                    pool[name])
        if position is None:
            out[name] = None
            continue
        entry = {"test_index": int(test_index[position]), "position": position,
                 "rule": RULE_TEXT[name], "pool": int(len(pool[name])),
                 "budget_beam_ndist": int(bb["ndist"][position]),
                 "budget_beam_recall": float(bb["recall"][position])}
        if matched is not None:
            entry.update(matched_ndist=int(matched["ndist"][position]),
                         matched_recall=float(matched["recall"][position]),
                         extra_ndist=int(bb["ndist"][position] - matched["ndist"][position]))
        out[name] = entry
    return out


def random_draws(test_index: np.ndarray, seed: int, n: int) -> list[int]:
    n = min(n, len(test_index))
    positions = np.random.default_rng(seed).choice(len(test_index), size=n, replace=False)
    return [int(test_index[p]) for p in positions]
