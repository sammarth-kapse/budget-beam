"""Turns the authors' returned ids, counts and pass times into records.

Recall is ours (`metrics.tie_aware_recall`): the distances of the returned ids
are recomputed from our vectors and compared with our exact k-th distance.
Their own definition (share of our exact top-k ids returned, no ties) is kept
beside it, and must equal what their pipeline printed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.vecs import read_vecs
from ..evaluate import (BRACKET_MAX, Resamples, bracket_ok, interval, pass_spread,
                        recall_percentiles, recall_shares)
from ..metrics import tie_aware_recall
from . import matched

OURS = ("recall_target", "one_shot", "fixed")  # committed pareto rows shown beside


def returned_distances(ids: np.ndarray, queries: np.ndarray, base_path: Path) -> np.ndarray:
    """Squared L2 of every returned id, inf where the search returned none."""
    n, k = ids.shape
    valid = ids >= 0
    rows = read_vecs(base_path, np.where(valid, ids, 0).ravel()).reshape(n, k, -1)
    diff = rows - queries[:, None, :]
    dists = np.einsum("nkd,nkd->nk", diff, diff, dtype=np.float32)
    return np.where(valid, dists, np.inf).astype(np.float32)


def recalls(ids, queries, base_path, kth, gt) -> tuple[np.ndarray, np.ndarray]:
    """(tie-aware recall, share of the exact top-k ids returned) per query."""
    tie = tie_aware_recall(returned_distances(ids, queries, base_path), kth)
    found = np.array([len(np.intersect1d(row, truth)) for row, truth in zip(ids, gt)])
    return tie.astype(np.float64), found / gt.shape[1]


def ours_beside(results_dir: Path, target: float) -> dict:
    """Distances of our rules at exactly `target`, from the committed pareto records."""
    out = {}
    for policy in OURS:
        path = Path(results_dir) / "pareto" / f"{target}_{policy}.json"
        if not path.exists():
            out[policy] = {"record": str(path), "missing": True}
            continue
        r = json.loads(path.read_text())
        out[policy] = {"record": str(path), "git_sha": r.get("git_sha"),
                       "target_in_range": r.get("target_in_range"),
                       "dist_at_target": r.get("dist_at_target"),
                       "dist_speedup_vs_fixed": r.get("dist_speedup_vs_fixed")}
    return out


def plain_bracket_status(b: dict | None) -> dict:
    """The pareto rule: within 0.3 points on each side, or no efSearch gets closer."""
    if b is None:
        return {"plain_bracket": None, "plain_in_range": False, "bracket_ok": True,
                "bracket_knob_limit": False}
    ok = bracket_ok(b, BRACKET_MAX)
    return {"plain_bracket": b, "plain_in_range": True, "bracket_ok": ok or b["adjacent"],
            "bracket_knob_limit": not ok and b["adjacent"]}


def official_record(method: str, target: float, recall: np.ndarray, set_recall: np.ndarray,
                    ndist: np.ndarray, layer0: int, pass_seconds: np.ndarray,
                    plains: dict, plain_recall: np.ndarray, efs: np.ndarray,
                    rs: Resamples) -> dict:
    """One official method at one target, and its own plain HNSW at equal recall.

    plains: {"baseline": Curve, "faiss": Curve}, the two plain searches of the
    fork (their hnsw_baseline's search, the stock Faiss search) over one ladder.
    """
    n = len(recall)
    one = matched.one_point(recall, ndist, pass_seconds)
    level = float(recall.mean())
    b = matched.plain_bracket(plain_recall, efs, level)
    plain_ms = {name: matched.cost_at_level(c, level, "seconds") * 1e3
                for name, c in plains.items()}
    fastest = min(plain_ms, key=lambda name: (np.nan_to_num(plain_ms[name], nan=np.inf), name))
    speedups = {name: matched.matched_speedup(c, one, "seconds", rs)
                for name, c in plains.items()}
    return {
        "method": method, "target": target, "target_in_range": True, "n_queries": n,
        "n_passes": len(pass_seconds),
        "recall_mean": level, **recall_percentiles(recall), **recall_shares(recall, target),
        "meets_target": bool(level >= target - 1e-12),
        "recall_their_definition": float(set_recall.mean()),
        "dist_mean": float(ndist.mean()), "dist_layer0_mean": layer0 / n,
        "ms": float(pass_seconds.min() / n * 1e3),
        "pass_ms": [float(s / n * 1e3) for s in pass_seconds],
        "pass_spread": pass_spread(pass_seconds),
        "plain_recall_mean": level,
        **{f"plain_{k}": v for k, v in matched.plain_shares_at(plain_recall, level,
                                                                target).items()},
        "plain_dist_mean": matched.cost_at_level(plains["baseline"], level, "ndist"),
        "plain_ms": plain_ms["baseline"], "plain_faiss_ms": plain_ms["faiss"],
        **plain_bracket_status(b),
        "dist_speedup_vs_plain": matched.matched_speedup(plains["baseline"], one, "ndist", rs),
        "time_speedup_vs_plain_baseline": speedups["baseline"],
        "time_speedup_vs_plain_faiss": speedups["faiss"],
        "fastest_plain": fastest, "time_speedup_vs_plain": speedups[fastest],
        "time_speedup_per_pass": matched.per_pass_speedup(plains[fastest], one),
    }


def plain_record(target: float, plains: dict, plain_recall: np.ndarray, efs: np.ndarray,
                 rs: Resamples) -> dict:
    """Their plain HNSW at exactly the target (its distances sit beside our fixed ef's)."""
    base = plains["baseline"]
    b = matched.plain_bracket(plain_recall, efs, target)
    dist = matched.cost_at_level(base, target, "ndist")
    record = {"method": "plain_hnsw", "target": target, **plain_bracket_status(b),
              "dist_at_target": dist,
              "ms_at_target": matched.cost_at_level(base, target, "seconds") * 1e3,
              "faiss_ms_at_target": matched.cost_at_level(plains["faiss"], target,
                                                           "seconds") * 1e3,
              **{f"{k}_at_target": v for k, v in matched.plain_shares_at(
                  plain_recall, target, target).items()}}
    record["target_in_range"] = record["plain_in_range"]
    if np.isfinite(dist):
        draws = matched.cost_at_level(base, target, "ndist", rs)
        record["dist_at_target_interval"] = interval(dist, draws)
    return record
