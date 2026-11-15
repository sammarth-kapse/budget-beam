"""Where Budget Beam's gap to the oracle comes from (task M0), from traces only.

Every function here reads traces of half A, never half B: these numbers
choose what to build next, and choices made on the reporting half would leak
into the headline (docs/DECISIONS.md row 46).

Budget Beam continues at a checkpoint while, for some horizon h, the
predicted gain over its expected extra work, `ndist * (mult - 1)` with `mult`
the training population's average, is at least the price. Swapping in the true
gain, the query's own extra work, or both, gives rules that are not policies
(they see the future) but split the gap to the oracle into its parts: gain
prediction, work estimate, and looking at only four horizons. With every
horizon, true gain and own work, the rule is the oracle itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .evaluate import cost_at
from .policies import _first_true
from .traces import Traces

# Prices for the rules below: wide enough that the highest stops every query
# at the first checkpoint and price 0 runs every query to the end.
PRICES = np.r_[np.logspace(-1, -9, 1600), 0.0]
ORACLE_PRICES = np.r_[np.logspace(-2, -9, 1600), 0.0]
GROUPS = ("early", "right", "late")


def gain_inputs(traces: Traces, horizons, mult: np.ndarray) -> np.ndarray:
    """(n, S, H, F + 2) float32 inputs of the gain model, as the C++ policy builds them."""
    n, stages, feats = traces.feats.shape
    x = np.empty((n, stages, len(horizons), feats + 2), np.float32)
    x[..., :feats] = traces.feats[:, :, None, :]
    x[..., feats] = np.log2(np.asarray(horizons, np.float32))[None, None, :]
    x[..., feats + 1] = np.log(mult.astype(np.float32))[None, :, :]
    return x


def predicted_gain(forest, x: np.ndarray) -> np.ndarray:
    """(n, S, H) gain predictions, clipped at 0 as the policy clips them."""
    flat = forest.predict(x.reshape(-1, x.shape[-1]))
    return np.maximum(flat.reshape(x.shape[:-1]).astype(np.float32), np.float32(0))


def ahead(traces: Traces, horizons) -> np.ndarray:
    """(S, H) the stage h checkpoints ahead, capped at the last one."""
    stages = traces.recall.shape[1]
    return np.minimum(np.arange(stages)[:, None] + np.asarray(horizons)[None, :], stages - 1)


def true_gain(traces: Traces, horizons) -> np.ndarray:
    later = ahead(traces, horizons)
    return (traces.recall[:, later] - traces.recall[:, :, None]).astype(np.float32)


def expected_extra(traces: Traces, mult: np.ndarray) -> np.ndarray:
    """The extra work the policy charges: work so far times the population's multiplier."""
    ndist = traces.work[:, :, 0].astype(np.float32)
    return ndist[:, :, None] * (mult.astype(np.float32)[None] - np.float32(1)) + np.float32(1e-9)


def own_extra(traces: Traces, horizons) -> np.ndarray:
    """The query's own extra work to reach each horizon."""
    ndist = traces.work[:, :, 0].astype(np.float32)
    return ndist[:, ahead(traces, horizons)] - ndist[:, :, None] + np.float32(1e-9)


def scores(gain: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """(n, S) the best gain per unit of extra work over the horizons."""
    return (gain / extra).max(-1)


def stops(score: np.ndarray, price: float) -> np.ndarray:
    """Stop stage: the first checkpoint whose score is below the price (or the last)."""
    return _first_true(score < np.float32(price))


@dataclass
class Sweep:
    """A rule run at every price: mean recall and distances, and each price's stops."""
    prices: np.ndarray
    recall: np.ndarray
    ndist: np.ndarray
    stop: np.ndarray     # (prices, n)

    def at(self, target: float) -> float:
        return cost_at(self.recall, self.ndist, target)

    def first_reaching(self, target: float) -> int | None:
        """Index of the highest price whose mean recall reaches `target`."""
        hit = np.flatnonzero(self.recall >= target - 1e-12)
        return int(hit[0]) if len(hit) else None


def sweep_rule(traces: Traces, score: np.ndarray, prices=PRICES) -> Sweep:
    rows = np.arange(len(traces))
    stop = np.stack([stops(score, p) for p in prices])
    return Sweep(np.asarray(prices), traces.recall[rows, stop].mean(1),
                 traces.ndist[rows, stop].mean(1), stop)


def sweep_oracle(traces: Traces, prices=ORACLE_PRICES) -> Sweep:
    work = traces.ndist
    stop = np.stack([(traces.recall - p * work).argmax(1) for p in prices])
    rows = np.arange(len(traces))
    return Sweep(np.asarray(prices), traces.recall[rows, stop].mean(1),
                 traces.ndist[rows, stop].mean(1), stop)


def fixed_curve(traces: Traces, k: int, max_list: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean recall and distances of a plain search at every list size k..max_list."""
    lists = np.arange(k, max_list + 1)
    return traces.list_recall[:, lists].mean(0), traces.list_work[:, lists, 0].mean(0)


def oracle_share(w_fixed: float, w: float, w_oracle: float) -> float:
    return float((w_fixed - w) / (w_fixed - w_oracle)) if w_fixed > w_oracle else float("nan")


def stop_groups(traces: Traces, stop: np.ndarray, oracle_stop: np.ndarray,
                price: float) -> dict:
    """Queries stopped before, at, or after the oracle's checkpoint, and the work
    each group loses.

    A query's loss is its shortfall in the oracle's objective, recall minus
    price times distances, in distances (divided by the price). It is never
    negative, and over all queries it adds up to the rule's extra distances
    over the oracle's, plus the recall difference priced at the oracle's price
    (`mismatch`, small when both sit at the same mean recall).
    """
    rows, n = np.arange(len(traces)), len(traces)
    r, w = traces.recall[rows, stop].astype(np.float64), traces.ndist[rows, stop]
    ro, wo = traces.recall[rows, oracle_stop].astype(np.float64), traces.ndist[rows, oracle_stop]
    loss = ((ro - price * wo) - (r - price * w)) / price
    group = np.where(stop < oracle_stop, 0, np.where(stop == oracle_stop, 1, 2))
    out = {"loss_per_query": float(loss.mean()),
           "extra_dist_per_query": float((w - wo).mean()),
           "mismatch_per_query": float((ro - r).mean() / price),
           "dist_per_query": float(w.mean()), "oracle_dist_per_query": float(wo.mean()),
           "recall": float(r.mean()), "oracle_recall": float(ro.mean())}
    for g, name in enumerate(GROUPS):
        pick = group == g
        out.update({
            f"{name}_share": float(pick.mean()),
            f"{name}_loss_share": float(loss[pick].sum() / max(loss.sum(), 1e-300)),
            f"{name}_loss_per_query": float(loss[pick].sum() / n),
            f"{name}_extra_dist_per_query": float((w - wo)[pick].sum() / n),
            f"{name}_recall_diff_per_query": float((r - ro)[pick].sum() / n),
            f"{name}_stages_off": float(np.abs(stop - oracle_stop)[pick].mean()) if pick.any()
            else 0.0})
    return out


def loss_by_oracle_stop(traces: Traces, stop: np.ndarray, oracle_stop: np.ndarray,
                        price: float, edges=(0, 1, 4, 9, 19)) -> list[dict]:
    """The loss split by where the oracle stops (easy queries stop early)."""
    rows = np.arange(len(traces))
    loss = ((traces.recall[rows, oracle_stop] - price * traces.ndist[rows, oracle_stop]) -
            (traces.recall[rows, stop] - price * traces.ndist[rows, stop])) / price
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        pick = (oracle_stop >= lo) & (oracle_stop < hi)
        out.append({"oracle_stages": [lo, hi - 1], "share_of_queries": float(pick.mean()),
                    "share_of_loss": float(loss[pick].sum() / max(loss.sum(), 1e-300)),
                    "late_share": float((stop[pick] > oracle_stop[pick]).mean()) if pick.any()
                    else 0.0,
                    "early_share": float((stop[pick] < oracle_stop[pick]).mean()) if pick.any()
                    else 0.0})
    return out


def grid_oracle(traces: Traces, grid, prices=ORACLE_PRICES) -> Sweep:
    """The oracle on another checkpoint grid, from the list curves: by the order
    property a staged search paused at L has done exactly a plain search's work at L."""
    lists = np.asarray(grid)
    sub = Traces(feats=traces.feats[:, :0], ids=traces.ids[:, :0], dists=traces.dists[:, :0],
                 work=traces.list_work[:, lists], recall=traces.list_recall[:, lists])
    return sweep_oracle(sub, prices)


def calibration(pred: np.ndarray, actual: np.ndarray) -> dict:
    """Mean prediction and outcome, their ratio, and the correlation."""
    pred, actual = np.ravel(pred).astype(np.float64), np.ravel(actual).astype(np.float64)
    corr = float(np.corrcoef(pred, actual)[0, 1]) if pred.std() > 0 and actual.std() > 0 \
        else float("nan")
    return {"rows": int(len(pred)), "pred_mean": float(pred.mean()),
            "actual_mean": float(actual.mean()),
            "pred_over_actual": float(pred.mean() / actual.mean()) if actual.mean() > 0
            else float("nan"),
            "corr": corr, "rmse": float(np.sqrt(np.mean((pred - actual) ** 2)))}


def binned_calibration(pred: np.ndarray, actual: np.ndarray, bins: int = 10) -> list[dict]:
    """Outcome by bins of the prediction (equal counts; ties share a bin)."""
    pred, actual = np.ravel(pred).astype(np.float64), np.ravel(actual).astype(np.float64)
    order = np.argsort(pred, kind="stable")
    out = []
    for chunk in np.array_split(order, bins):
        out.append({"pred_mean": float(pred[chunk].mean()),
                    "actual_mean": float(actual[chunk].mean()),
                    "actual_zero_share": float((actual[chunk] <= 0).mean())})
    return out


def split_counts(forest, n_inputs: int) -> np.ndarray:
    """Share of the forest's splits on each input."""
    feature = np.asarray(forest.feature)
    counts = np.bincount(feature[feature >= 0], minlength=n_inputs).astype(float)
    return counts / counts.sum()


def permutation_importance(forest, x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Rise in the gain model's squared error when one input is shuffled across
    rows, as a multiple of its squared error with every input intact."""
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(x, np.float32)
    base = np.mean((np.maximum(forest.predict(x), 0) - y) ** 2)
    out = np.empty(x.shape[1])
    for j in range(x.shape[1]):
        shuffled = x.copy()
        shuffled[:, j] = shuffled[rng.permutation(len(x)), j]
        out[j] = np.mean((np.maximum(forest.predict(shuffled), 0) - y) ** 2) / base - 1
    return out


def node_scale(vectors: np.ndarray, adj: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Mean squared distance from each node to its bottom-layer neighbours (M2's scale)."""
    out = np.empty(len(nodes), np.float64)
    for i, node in enumerate(nodes):
        nbrs = adj[node]
        nbrs = nbrs[nbrs >= 0]
        diff = vectors[nbrs].astype(np.float64) - vectors[node].astype(np.float64)
        out[i] = np.einsum("ij,ij->i", diff, diff).mean() if len(nbrs) else np.nan
    return out


def ranks(a: np.ndarray) -> np.ndarray:
    """Ranks from 1, ties sharing their mean rank (predictions clipped at 0 tie often)."""
    a = np.ravel(a)
    _, inverse = np.unique(a, return_inverse=True)
    order = np.argsort(a, kind="stable")
    raw = np.empty(len(a))
    raw[order] = np.arange(1, len(a) + 1)
    return (np.bincount(inverse, raw) / np.bincount(inverse))[inverse]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a).astype(np.float64), np.ravel(b).astype(np.float64)
    keep = np.isfinite(a) & np.isfinite(b)
    ra, rb = ranks(a[keep]), ranks(b[keep])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def conditional_spearman(feature: np.ndarray, outcome: np.ndarray, pred: np.ndarray,
                         bins: int = 20) -> float:
    """Rank correlation of `feature` with `outcome` among rows with about the
    same prediction (equal-count bins of `pred`), averaged over bins by size.

    Near 0 for anything the model already uses; away from 0 for a signal it
    lacks. A plain correlation with the model's error does not show this: most
    true gains are 0, so the error is mostly minus the prediction itself."""
    feature, outcome, pred = (np.ravel(a).astype(np.float64) for a in (feature, outcome, pred))
    keep = np.isfinite(feature) & np.isfinite(outcome) & np.isfinite(pred)
    feature, outcome, pred = feature[keep], outcome[keep], pred[keep]
    total, weight = 0.0, 0
    for chunk in np.array_split(np.argsort(pred, kind="stable"), bins):
        rho = spearman(feature[chunk], outcome[chunk])
        if np.isfinite(rho):
            total, weight = total + rho * len(chunk), weight + len(chunk)
    return total / weight if weight else float("nan")


def plateaus(traces: Traces, max_horizon: int) -> dict:
    """Recall that arrives only after more than `max_horizon` checkpoints with
    no change: a rule that looks at most that far ahead sees no gain there
    even if it knows the true gain, so it stops unless its price is 0."""
    recall = traces.recall.astype(np.float64)
    n, stages = recall.shape
    long_gain = np.zeros(n)
    for q in range(n):
        last = 0
        for s in range(1, stages):
            if recall[q, s] > recall[q, s - 1]:
                if s - last > max_horizon:
                    long_gain[q] += recall[q, s] - recall[q, s - 1]
                last = s
    return {"max_horizon": int(max_horizon),
            "share_of_queries": float((long_gain > 0).mean()),
            "recall_per_query": float(long_gain.mean()),
            "final_recall": float(recall[:, -1].mean())}


def auc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """Chance that a random positive scores above a random negative (ties count half)."""
    score, positive = np.ravel(score), np.ravel(positive).astype(bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return None
    return float((ranks(score)[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
