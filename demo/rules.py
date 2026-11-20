"""Each rule's half-A knob and its stops on the drawn queries.

Stops come from two places that must agree: the untimed live search
(`_core.search`) and the offline replay of the cached traces (the policy's own
`stop_lists` / `outcome`). Any disagreement stops the export. Recall is
tie-aware recall from `metrics.py` on the live search's distances. No decision
is made here: Budget Beam's per-horizon numbers are the C++ policy's scores.
"""
from __future__ import annotations

import numpy as np

from budget_beam import _core
from budget_beam.experiments.offline import ORACLE_PRICES
from budget_beam.experiments.setup import Workspace
from budget_beam.metrics import tie_aware_recall
from budget_beam.policies import PolicySpec, oracle_outcome, oracle_stops
from budget_beam.traces import Traces

RULES = ("fixed", "budget_beam", "one_shot")


def specs(ws: Workspace) -> dict[str, PolicySpec]:
    available = ws.specs()
    missing = [name for name in RULES if name not in available]
    if missing:
        raise ValueError(f"the config's policies leave out {missing}")
    return {name: available[name] for name in RULES}


def run_rule(ws: Workspace, spec: PolicySpec, knob: float, rows: np.ndarray,
             traces: Traces, queries: np.ndarray | None = None,
             kth: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-query stop, work, model calls and recall of one rule at one knob. `queries`
    and `kth` replace the bundle's test rows for a typed query (Live Search's custom
    text); `traces` must then be that query's live traces."""
    if (queries is None) != (kth is None):
        raise ValueError("give both queries and kth, or neither")
    queries = np.ascontiguousarray(ws.bundle.test[rows] if queries is None else queries,
                                   np.float32)
    kth = ws.bundle.kth_test[rows] if kth is None else np.asarray(kth, np.float32)
    live = _core.search(ws.graph.core, queries, spec.schedule(knob), spec.build(knob),
                        ws.config.k, ws.config.threads)
    stop = spec.stop_lists(traces, knob)
    if not np.array_equal(live["final_list"], stop):
        raise RuntimeError(f"{spec.name} at {knob}: live search and replay stop apart")
    outcome = spec.outcome(traces, knob)
    recall = tie_aware_recall(live["dists"], kth).astype(np.float64)
    if not np.array_equal(recall.astype(np.float32), outcome.recall.astype(np.float32)):
        raise RuntimeError(f"{spec.name} at {knob}: live recall differs from the replay's")
    ndist, nexp = live["work"][:, 0].astype(np.int64), live["work"][:, 1].astype(np.int64)
    if not (np.array_equal(ndist, outcome.ndist) and np.array_equal(nexp, outcome.nexp)):
        raise RuntimeError(f"{spec.name} at {knob}: live work differs from the replay's")
    out = {"stop": stop.astype(np.int64), "ndist": ndist, "nexp": nexp, "recall": recall,
           "calls": spec.model_calls(traces, knob).astype(np.int64),
           # the checked live search's own top-k (core order), for Live Search's ranked hits
           "ids": np.asarray(live["ids"]), "dists": np.asarray(live["dists"])}
    # The list curve's work at the stop list size: a plain search there.
    row_ids = np.arange(len(rows))
    out["path_ndist"] = traces.list_work[row_ids, stop, 0].astype(np.int64)
    out["path_nexp"] = traces.list_work[row_ids, stop, 1].astype(np.int64)
    return out


def horizon_scores(ws: Workspace, traces: Traces) -> tuple[np.ndarray, np.ndarray]:
    """Budget Beam's predicted gain per unit of work at each horizon, (n, S, H), and the
    best one, (n, S), both from `_core.scores`.

    A policy given one horizon (and that horizon's work multipliers) scores exactly
    that horizon's ratio, clipped at 0 as the full policy's maximum is; the maximum of
    the per-horizon scores must equal the full policy's score bit for bit.
    """
    models, horizons = ws.models, ws.config.search.horizons
    bb = specs(ws)["budget_beam"]
    per = []
    for column, horizon in enumerate(horizons):
        mult = np.ascontiguousarray(models.work_mult[:, [column]], np.float32)
        policy = _core.BudgetBeamPolicy(models.gain.core, [int(horizon)], mult, 1.0, False,
                                        1.0, -1, models.gain_scale_free)
        per.append(_core.scores(policy, traces.feats, traces.work))
    per = np.stack(per, -1)
    best = _core.scores(bb.build(1.0), traces.feats, traces.work)
    if not np.array_equal(per.max(-1), best):
        raise RuntimeError("per-horizon scores do not give the policy's own score")
    return per, best


def oracle_price(traces_a: Traces, target: float) -> tuple[float, bool]:
    """The cheapest of the offline step's oracle prices (in distances) that reaches the
    target on half A, as a knob is chosen there."""
    for price in ORACLE_PRICES["ndist"]:
        if oracle_outcome(traces_a, price).recall.mean() >= target:
            return float(price), True
    return float(ORACLE_PRICES["ndist"][-1]), False


def oracle_rule(ws: Workspace, traces: Traces, price: float) -> dict[str, np.ndarray]:
    rows, stages = np.arange(len(traces)), oracle_stops(traces, price)
    return {"stop": np.asarray(ws.config.grid)[stages].astype(np.int64),
            "ndist": traces.ndist[rows, stages].astype(np.int64),
            "nexp": traces.nexp[rows, stages].astype(np.int64),
            # hits / k in float64, as tie_aware_recall gives the live searches' recall
            "recall": np.rint(traces.recall[rows, stages].astype(np.float64) * ws.config.k)
            / ws.config.k}
