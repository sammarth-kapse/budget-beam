"""GIST1M's official 1,000 queries as a holdout file (task O, DECISIONS 67).

The gist1m bundle's train and test queries are samples of gist_learn.fvecs; the
official queries (gist_query.fvecs) only checked the import. No step has built,
trained or calibrated on them, so they are a holdout set for the `holdout` step.
They come from another file than the learn set, so unlike MS MARCO's fresh
queries they need not follow the training distribution.

The official ground truth is against gist_base.fvecs, so the bundle's base must
be that file row for row (checked). An official query equal by content to a
bundle train or test query is dropped and counted (the step refuses a shared
vector); repeats inside the official set are kept and counted (nothing leaks).
Our exact top-k against the base is checked against the official ground truth:
the share of queries whose top-k ids match as sets, and the tie-aware recall of
the official ids, which must reach MIN_OFFICIAL_RECALL as at import.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..metrics import tie_aware_recall
from .bundle import Bundle
from .gist import CHUNK_ROWS, FILES, MIN_OFFICIAL_RECALL
from .holdout import Holdout, make_holdout
from .vecs import count_vecs, read_vecs

SOURCE = "TEXMEX GIST1M (gist.tar.gz), gist_query.fvecs: the official query set"
DROP_RULE = ("every official query whose float32 vector equals, byte for byte, a bundle "
             "train or test query is dropped; repeats within the official set are kept")


def _digest(row: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(row).tobytes(), digest_size=16).digest()


def equal_rows(queries: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Mask of `queries` rows equal by content to some row of `others` (digest
    matches confirmed by value, as the bundle's content check does)."""
    seen: dict[bytes, list[int]] = {}
    for i, row in enumerate(np.asarray(others, np.float32)):
        seen.setdefault(_digest(row), []).append(i)
    return np.array([any(np.array_equal(q, others[j]) for j in seen.get(_digest(q), ()))
                     for q in np.asarray(queries, np.float32)], bool)


def rows_in_file(queries: np.ndarray, path: Path, chunk_rows: int = CHUNK_ROWS) -> int:
    """Queries equal to some row of a .fvecs file, read a chunk at a time."""
    hit = np.zeros(len(queries), bool)
    n = count_vecs(path)
    for start in range(0, n, chunk_rows):
        hit |= equal_rows(queries, read_vecs(path, np.arange(start, min(n, start + chunk_rows))))
    return int(hit.sum())


def base_mismatch(base: np.ndarray, path: Path, chunk_rows: int = CHUNK_ROWS) -> int:
    """Rows where the bundle's base differs from the .fvecs base file (-1: other length)."""
    n = count_vecs(path)
    if n != len(base):
        return -1
    bad = 0
    for start in range(0, n, chunk_rows):
        rows = np.arange(start, min(n, start + chunk_rows))
        bad += int((read_vecs(path, rows) != base[rows]).any(1).sum())
    return bad


def official_gt_check(base: np.ndarray, queries: np.ndarray, official_ids: np.ndarray,
                      gt: np.ndarray, kth: np.ndarray) -> dict:
    """Our exact top-k (`gt`, `kth`) against the official ground truth's first k ids."""
    k = gt.shape[1]
    official = np.asarray(official_ids)[:, :k]
    same = np.array([set(a.tolist()) == set(b.tolist()) for a, b in zip(official, gt)], bool)
    dists = ((base[official] - queries[:, None, :]) ** 2).sum(-1)
    recall = tie_aware_recall(dists, kth)
    return {"queries": int(len(queries)), "k": int(k),
            "ids_match_share": float(same.mean()) if len(same) else 0.0,
            "ids_match_queries": int(same.sum()),
            "tie_aware_recall_of_official_ids": float(recall.mean()) if len(same) else 0.0,
            "queries_below_full_recall": int((recall < 1).sum()),
            "required_recall": MIN_OFFICIAL_RECALL,
            "rule": "top-k id sets equal; tie-aware recall of the official ids against our "
                    "exact k-th distance"}


def official_holdout(folder: str | Path, bundle: Bundle, name: str, meta: dict) -> Holdout:
    """The holdout file of the official queries; refused (ValueError) if the base is
    not the official one or the official ground truth disagrees with exact search."""
    folder = Path(folder)
    missing = [f for f in FILES.values() if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(f"{folder} lacks {missing}; see docs/DATA.md")
    bad = base_mismatch(bundle.base, folder / FILES["base"])
    if bad:
        raise ValueError(f"{bundle.name}'s base is not {folder / FILES['base']} row for row "
                         f"({'another length' if bad < 0 else f'{bad} rows differ'}); the "
                         "official ground truth would not apply")
    queries = read_vecs(folder / FILES["query"])
    official = read_vecs(folder / FILES["groundtruth"])
    if len(official) != len(queries):
        raise ValueError(f"{len(queries)} official queries, {len(official)} ground-truth rows")
    in_train, in_test = equal_rows(queries, bundle.train), equal_rows(queries, bundle.test)
    keep = np.flatnonzero(~(in_train | in_test))
    distinct = len({_digest(q) for q in queries[keep]})
    info = {"source": SOURCE, "split": "query",
            "recipe": {"vectors": "as in gist_query.fvecs (float32, raw, not normalized)",
                       "ground_truth": "exact top-k against the bundle's base (squared L2)"},
            "seeds": None, "pool_rule": DROP_RULE,
            "dropped": {"n_official": int(len(queries)), "equal_to_train": int(in_train.sum()),
                        "equal_to_test": int(in_test.sum()),
                        "dropped": int(len(queries) - len(keep)), "kept": int(len(keep)),
                        "official_rows_dropped": np.flatnonzero(in_train | in_test).tolist()},
            "repeats_within_kept": {"kept": int(len(keep)), "distinct": int(distinct),
                                    "rule": "kept, counted (no leak between query sets)"},
            "kept_equal_to_a_learn_vector": rows_in_file(queries[keep], folder / FILES["learn"]),
            "base_check": {"file": FILES["base"], "rows": int(len(bundle.base)),
                           "rows_differing": 0},
            **meta}
    h = make_holdout(name, bundle, queries[keep], info, extra={"official_rows": keep})
    check = official_gt_check(bundle.base, h.queries, official[keep], h.gt, h.kth)
    if check["tie_aware_recall_of_official_ids"] < MIN_OFFICIAL_RECALL:
        raise ValueError(f"official ground truth disagrees with exact search (recall "
                         f"{check['tie_aware_recall_of_official_ids']:.4f}); nothing written")
    h.meta["official_gt_check"] = check
    return h
