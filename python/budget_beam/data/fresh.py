"""Fresh MS MARCO test queries (task F): the draw rules, without Hugging Face.

The msmarco1m bundle was built by scripts/embed_msmarco.py (the user's facts of
Nov 18 and the bundle's meta). To draw queries it never used, its query rows are
rebuilt exactly as that script drew them, and its recipe is checked by embedding
those rows again and comparing them with the bundle's train and test vectors.
scripts/fresh_msmarco_queries.py does the downloads and the embedding; this
module holds the parts a test can check on a synthetic pool.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

SAMPLE_SEED = 0         # embed_msmarco.py's numpy default_rng seed
POOL_SEED = 1           # the fresh draw's
RECIPE_COS = 0.9999     # a re-embedded row "matches" the bundle's at this cosine
RECIPE_SHARE = 0.99     # below this share of matching rows the recipe is not the bundle's
POOL_RULE = ("rows of the source's queries split not among the bundle's query rows, in "
             f"the order of numpy default_rng({POOL_SEED}).permutation of them (ascending "
             "row ids before the permutation); a row is kept when its normalised text "
             "(lower case, whitespace runs to one space, stripped) equals no bundle query's "
             "and no kept row's, until n rows are kept")


def normalise_text(text: str) -> str:
    return " ".join(text.lower().split())


def bundle_rows(n_corpus: int, n_queries: int, n_passages: int, n_query_rows: int,
                seed: int = SAMPLE_SEED) -> tuple[np.ndarray, np.ndarray]:
    """(passage_rows, query_rows) exactly as embed_msmarco.py draws them: one
    default_rng(seed), the passages first, then train + test query rows (train
    first, in draw order)."""
    rng = np.random.default_rng(seed)
    passage_rows = np.sort(rng.choice(n_corpus, n_passages, replace=False))
    query_rows = rng.choice(n_queries, n_query_rows, replace=False)
    return passage_rows, query_rows


def draw_pool(texts: Sequence[str], bundle_rows_: np.ndarray, n: int,
              seed: int = POOL_SEED) -> tuple[np.ndarray, dict]:
    """n rows by POOL_RULE, in draw order, and counts of what was skipped."""
    taken = np.zeros(len(texts), bool)
    taken[np.asarray(bundle_rows_, np.int64)] = True
    candidates = np.flatnonzero(~taken)
    order = np.random.default_rng(seed).permutation(candidates)
    in_bundle = {normalise_text(texts[int(i)]) for i in np.asarray(bundle_rows_, np.int64)}
    in_kept: set[str] = set()
    kept, same_as_bundle, same_as_kept = [], 0, 0
    for row in order:
        text = normalise_text(texts[int(row)])
        if text in in_bundle:
            same_as_bundle += 1
        elif text in in_kept:
            same_as_kept += 1
        else:
            in_kept.add(text)
            kept.append(int(row))
            if len(kept) == n:
                break
    if len(kept) < n:
        raise ValueError(f"only {len(kept)} rows satisfy the pool rule, {n} asked for")
    return np.asarray(kept, np.int64), {
        "candidates": int(len(candidates)),
        "walked": int(len(kept) + same_as_bundle + same_as_kept),
        "skipped_text_of_a_bundle_query": int(same_as_bundle),
        "skipped_text_of_a_kept_query": int(same_as_kept),
        "distinct_bundle_texts": int(len(in_bundle))}


def recipe_check(embedded: np.ndarray, bundle_queries: np.ndarray) -> dict:
    """Row-by-row cosine of the re-embedded bundle query rows against the bundle's
    train then test vectors; `ok` when at least RECIPE_SHARE of them reach RECIPE_COS.

    embed_msmarco.py cached its shards as float16, so `float16_exact_share` also
    counts rows whose float16 rounding equals the bundle's vector bit for bit."""
    a = np.asarray(embedded, np.float64)
    b = np.asarray(bundle_queries, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"re-embedded rows {a.shape} and bundle queries {b.shape} differ")
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1),
                                      1e-30)
    share = float((cos >= RECIPE_COS).mean())
    f16 = np.asarray(embedded, np.float32).astype(np.float16).astype(np.float32)
    return {"n": int(len(cos)), "cosine_threshold": RECIPE_COS,
            "required_share": RECIPE_SHARE, "share_at_threshold": share,
            "ok": share >= RECIPE_SHARE, "cos_min": float(cos.min()),
            "cos_p1": float(np.percentile(cos, 1)), "cos_median": float(np.median(cos)),
            "float16_exact_share": float((f16 == np.asarray(bundle_queries,
                                                            np.float32)).all(1).mean())}
