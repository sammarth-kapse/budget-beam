"""Ranked top-k lists for Live Search: each method's own returned neighbours and the
exact reference, with the tie-aware hit marks of `metrics.py`.

Nothing here searches or decides: the ids and distances are the checked live search's
(`rules.run_rule`, `_core.search`), the exact reference is the bundle's ground truth
(`data/ground_truth.exact_topk` over every base row) or, for typed text, the same
function on the typed query. Called after the timed runs, never inside them.
"""
from __future__ import annotations

import numpy as np

from budget_beam.metrics import recall_limit

ORDER = "ascending squared L2 distance (float32, the core's), ties by id"
TIE_POLICY = ("a returned item is a hit when its distance is at most the exact k-th "
              "neighbour's distance x (1 + 1e-5) + 1e-6 (metrics.recall_limit), so items "
              "tied with the k-th exact neighbour count; recall@k = hits / k. "
              "in_exact_list marks ids in the stored exact list, which breaks distance "
              "ties by the exact search's own order. Exact vector neighbours are not "
              "judged passage relevance")


def ranked(ids: np.ndarray, dists: np.ndarray, kth: float, k: int,
           exact_ids: np.ndarray | None) -> dict:
    """One method's returned top-k, ranked by ORDER, each with its hit marks."""
    ids, dists = np.asarray(ids).ravel(), np.asarray(dists, np.float32).ravel()
    valid = (ids >= 0) & np.isfinite(dists)
    core_sorted = bool(np.all(np.diff(dists[valid]) >= 0))
    order = [i for i in np.lexsort((ids, dists)) if valid[i]]
    limit = float(recall_limit(np.array([kth]))[0])
    exact = set() if exact_ids is None else {int(i) for i in exact_ids}
    rows = [{"rank": r + 1, "id": int(ids[i]), "distance": float(dists[i]),
             "within_kth": bool(dists[i] <= limit),
             "in_exact_list": None if exact_ids is None else int(ids[i]) in exact}
            for r, i in enumerate(order)]
    hits = sum(row["within_kth"] for row in rows)
    return {"k": int(k), "returned": len(rows), "core_order_sorted": core_sorted,
            "hits": hits, "recall": hits / k, "list": rows}


def exact_reference(base: np.ndarray, query: np.ndarray, ids: np.ndarray, kth: float,
                    source: str) -> dict:
    """The exact k nearest base rows with their squared L2 distances, recomputed directly
    (outside any timing); refuses a list whose k-th distance is not `kth`."""
    q = np.asarray(query, np.float32).ravel()
    ids = np.asarray(ids).ravel()
    d = ((np.asarray(base[ids], np.float32) - q[None, :]) ** 2).sum(-1).astype(np.float32)
    order = np.lexsort((ids, d))
    top = float(d[order][-1])
    if abs(top - float(kth)) > 1e-5 * max(1.0, abs(float(kth))):
        raise ValueError(f"exact reference: k-th distance {top} is not the stored {kth}")
    return {"source": source, "k": int(len(ids)), "kth_distance": float(kth),
            "order": ORDER, "list": [{"rank": r + 1, "id": int(ids[i]),
                                      "distance": float(d[i])} for r, i in enumerate(order)]}


def attach_text(lists: dict, store, namespace: str) -> dict:
    """Adds text to every listed id that the text store has; reports what is missing."""
    if store is None:
        return {"status": "unavailable", "namespace": namespace,
                "reason": "no verified text for this corpus (GIST1M has none; for MS MARCO "
                          "build it with `python -m demo.text`)"}
    wanted = sorted({row["id"] for got in lists.values() if got
                     for row in got.get("list", [])})
    found = store.passages(wanted)
    for got in lists.values():
        for row in (got or {}).get("list", []):
            p = found.get(row["id"])
            row["passage"] = p
    missing = [i for i in wanted if i not in found]
    return {"status": "available" if not missing else "partial", "namespace": namespace,
            "missing_ids": missing, "verified": store.verification()}
