"""The queries the demo screen shows, each picked by a stated rule.

Ties are broken by test-query index, so a pick never depends on anything but
the exported numbers. Positions index the export's `queries` list.
"""
from __future__ import annotations

import numpy as np

RULE_TEXT = {
    "typical": "median distance saving (fixed ef's distances minus Budget Beam's) over all "
               "exported queries; lower median, ties by test index",
    "hard": "largest Budget Beam distances among queries where Budget Beam stops at a larger "
            "list size than fixed ef; ties by test index",
    "loss": "median, by extra distances (Budget Beam's minus fixed ef's), of the queries where "
            "Budget Beam needs more distances than fixed ef or reaches lower recall; lower "
            "median, ties by test index; null if there is none",
    "easy": "smallest Budget Beam distances; ties by test index",
}
MATCHED_RULE_TEXT = {
    "typical_matched": "median distance saving (matched fixed ef's distances minus Budget "
                       "Beam's) over all exported queries; lower median, ties by test index",
    "hard_median": "median, by extra distances (Budget Beam's minus matched fixed ef's), of "
                   "the queries where Budget Beam stops at a larger list size than matched "
                   "fixed ef; lower median, ties by test index; null if there is none",
    "loss_matched": "median, by extra distances (Budget Beam's minus matched fixed ef's), of "
                    "the queries where Budget Beam needs more distances than matched fixed "
                    "ef or reaches lower recall; lower median, ties by test index; null if "
                    "there is none",
}


def _lower_median(values: np.ndarray, index: np.ndarray, pool: np.ndarray) -> int | None:
    if not len(pool):
        return None
    order = pool[np.lexsort((index[pool], values[pool]))]
    return int(order[(len(order) - 1) // 2])


def _extreme(values: np.ndarray, index: np.ndarray, pool: np.ndarray,
             largest: bool) -> int | None:
    if not len(pool):
        return None
    key = -values[pool] if largest else values[pool]
    return int(pool[np.lexsort((index[pool], key))[0]])


def _described(chosen: dict, texts: dict, fixed: dict, bb: dict, test_index: np.ndarray,
               prefix: str) -> dict:
    out = {}
    for name, (position, pool) in chosen.items():
        if position is None:
            out[name] = None
            continue
        out[name] = {"position": position, "test_index": int(test_index[position]),
                     "rule": texts[name], "pool": int(pool),
                     f"{prefix}_ndist": int(fixed["ndist"][position]),
                     "budget_beam_ndist": int(bb["ndist"][position]),
                     "extra_ndist": int(bb["ndist"][position] - fixed["ndist"][position]),
                     f"{prefix}_recall": float(fixed["recall"][position]),
                     "budget_beam_recall": float(bb["recall"][position])}
    return out


def pick_matched(matched: dict | None, bb: dict, test_index: np.ndarray) -> dict:
    """Picks against fixed ef matched in recall (`matched.py`); all null without a match."""
    if matched is None:
        return {name: None for name in MATCHED_RULE_TEXT}
    every = np.arange(len(test_index))
    extra = bb["ndist"] - matched["ndist"]
    later = np.flatnonzero(bb["stop"] > matched["stop"])
    losses = np.flatnonzero((bb["ndist"] > matched["ndist"])
                            | (bb["recall"] < matched["recall"]))
    chosen = {"typical_matched": (_lower_median(-extra, test_index, every), len(every)),
              "hard_median": (_lower_median(extra, test_index, later), len(later)),
              "loss_matched": (_lower_median(extra, test_index, losses), len(losses))}
    return _described(chosen, MATCHED_RULE_TEXT, matched, bb, test_index, "matched")


def pick(fixed: dict, bb: dict, test_index: np.ndarray) -> dict:
    """fixed, bb: per-query arrays (stop, ndist, recall) of one target."""
    every = np.arange(len(test_index))
    saving = fixed["ndist"] - bb["ndist"]
    later = np.flatnonzero(bb["stop"] > fixed["stop"])
    losses = np.flatnonzero((bb["ndist"] > fixed["ndist"]) | (bb["recall"] < fixed["recall"]))
    chosen = {"typical": (_lower_median(saving, test_index, every), len(every)),
              "hard": (_extreme(bb["ndist"].astype(np.float64), test_index, later, True),
                       len(later)),
              "loss": (_lower_median(-saving, test_index, losses), len(losses)),
              "easy": (_extreme(bb["ndist"].astype(np.float64), test_index, every, False),
                       len(every))}
    return _described(chosen, RULE_TEXT, fixed, bb, test_index, "fixed")
