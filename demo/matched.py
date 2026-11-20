"""Fixed ef matched to Budget Beam's recall on the exported queries.

At frozen half-A knobs the exported queries' mean recalls differ between rules, so
the screen compares Budget Beam with the plain search whose list size gives at
least Budget Beam's mean recall on those same queries. This places a ladder point
by the reporting queries' recall, as pareto does with half B: sampling only, no
knob of Budget Beam changes. The stop itself comes from `run_rule`, which checks the
live search against the list curves.
"""
from __future__ import annotations

import numpy as np

from budget_beam.evaluate import paired_ratio_ci, summarize
from budget_beam.experiments.setup import Workspace
from budget_beam.policies import Outcome, PolicySpec
from budget_beam.traces import Traces

from .rules import run_rule
from .wording import MATCHED_NOTE

LABEL = ("fixed ef matched to Budget Beam's recall on these queries (sampling only, as "
         "pareto places ladder points by the test queries' recall)")
RULE = ("the smallest integer list size L (k to the last grid size) whose mean tie-aware "
        "recall over the exported queries is at least Budget Beam's mean recall over the "
        "same queries, compared as total hits (recall x k)")


def hits(recall: np.ndarray, k: int) -> np.ndarray:
    """Tie-aware recall@k as whole hits; refuses a value that is not a multiple of 1/k."""
    scaled = np.asarray(recall, np.float64) * k
    out = np.rint(scaled).astype(np.int64)
    if np.abs(scaled - out).max(initial=0.0) > 1e-4:
        raise ValueError("a recall is not a whole number of hits")
    return out


def list_hits(fixed: PolicySpec, traces: Traces, k: int, last: int) -> tuple[np.ndarray,
                                                                               np.ndarray]:
    """Total hits over the queries of a plain search at every list size k..last, from
    `FixedEf.outcome` (the list curves)."""
    sizes = np.arange(k, last + 1)
    total = np.array([hits(fixed.outcome(traces, int(size)).recall, k).sum()
                      for size in sizes])
    return sizes, total


def smallest_matching(sizes: np.ndarray, total: np.ndarray, needed: int) -> int | None:
    reach = np.flatnonzero(total >= needed)
    return int(sizes[reach[0]]) if len(reach) else None


def matched_fixed(ws: Workspace, fixed: PolicySpec, rows: np.ndarray, traces: Traces,
                  runs: dict, target: float, in_range: bool) -> tuple[dict, dict | None]:
    """The target's `fixed_matched` block and the per-query run at L_m (None if no list
    size reaches Budget Beam's recall)."""
    k, n = ws.config.k, len(rows)
    bb = runs["budget_beam"]
    needed = int(hits(bb["recall"], k).sum())
    sizes, total = list_hits(fixed, traces, k, ws.config.grid[-1])
    size = smallest_matching(sizes, total, needed)
    best = int(np.argmax(total))
    block = {"label": LABEL, "note": MATCHED_NOTE, "rule": RULE, "list_size": size,
             "status": "matched" if size is not None else "unreachable",
             "budget_beam_in_range": bool(in_range),
             "budget_beam_recall_mean": needed / (k * n),
             "max_recall_mean": int(total[best]) / (k * n), "max_at_list": int(sizes[best])}
    if size is None:
        return block, None
    run = run_rule(ws, fixed, size, rows, traces)
    run["calls"] = np.zeros(n, np.int64)
    below = size - 1 if size > k else None
    block.update({
        "recall_mean": int(total[size - k]) / (k * n),
        "recall_mean_one_smaller": (None if below is None
                                    else int(total[below - k]) / (k * n)),
        "aggregates": summarize(Outcome(run["recall"].astype(np.float32),
                                        run["ndist"].astype(np.float64),
                                        run["nexp"].astype(np.float64)), target),
        "dist_ratio_over": {name: list(paired_ratio_ci(run["ndist"].astype(np.float64),
                                                       other["ndist"].astype(np.float64)))
                            for name, other in runs.items() if name != "fixed"},
        "losses": int(losses(run, bb).sum())})
    block["aggregates"]["model_calls_mean"] = 0.0
    return block, run


def losses(matched: dict, bb: dict) -> np.ndarray:
    """Budget Beam needs more distances than matched fixed ef or reaches lower recall."""
    return (bb["ndist"] > matched["ndist"]) | (bb["recall"] < matched["recall"])
