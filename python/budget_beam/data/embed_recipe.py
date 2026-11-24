"""The MS MARCO embedding recipe's rules, without Hugging Face (task EB1, DECISIONS 71).

scripts/embed_msmarco.py builds msmarco1m (bge-small) and, with another model, bundles
on the same rows. A bundle of another model is only comparable if its rows are
msmarco1m's and its shards came from that model and those texts, so the checks that
decide this live here, where a test can reach them on synthetic data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .subset import rows_digest

MODELS = {"bge-small": "BAAI/bge-small-en-v1.5", "bge-base": "BAAI/bge-base-en-v1.5",
          "bge-large": "BAAI/bge-large-en-v1.5"}
DEFAULT_MODEL = "bge-small"
REFERENCE = "msmarco1m"            # the bge-small bundle every other model is checked against
FRESH = "msmarco1m_fresh"          # its holdout file holds the query rows' digest
SOURCE = "BeIR/msmarco"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
REFERENCE_RECIPE = {"source": SOURCE, "model": MODELS[DEFAULT_MODEL],
                    "query_prefix": QUERY_PREFIX, "sample_seed": 0, "normalized": True}
SHARD = 50_000
SHARD_DTYPE = "float16"
CHECK_ROWS = 2_000
SPREAD_RULE = ("positions floor(i * n / m) for i = 0 .. m - 1 of the drawn passage sample "
               "(sorted corpus rows), m = min(2000, n)")
PROBE_TOTAL = 1_000_000 + 25_000   # passages + train and test queries of the full bundle


def bundle_name(model: str, name: str | None) -> str:
    """bge-small keeps its default name; any other model must be named, never msmarco1m."""
    if model == DEFAULT_MODEL:
        return name or REFERENCE
    if not name:
        raise ValueError(f"--model {model} needs an explicit --name (not {REFERENCE})")
    if name == REFERENCE:
        raise ValueError(f"--name {REFERENCE} is the bge-small bundle; name the "
                         f"{model} bundle otherwise")
    return name


def refuse_existing(folder: Path, name: str) -> None:
    for ext in ("npz", "json"):
        if (folder / f"{name}.{ext}").exists():
            raise FileExistsError(f"{folder / name}.{ext} exists; refusing to overwrite a "
                                  "bundle (move it away to rebuild)")


def texts_digest(texts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    return h.hexdigest()


def stamp(model: str, texts: list[str]) -> dict:
    return {"model": MODELS[model], "texts_digest": texts_digest(texts), "n": len(texts),
            "dtype": SHARD_DTYPE}


def check_shard(stamp_path: Path, model: str, texts: list[str]) -> None:
    """A cached shard is read only if its stamp names this model and these texts.

    Shards from before stamps (msmarco1m_shards) have none; they were bge-small's,
    so they are read for bge-small only."""
    if not stamp_path.exists():
        if model != DEFAULT_MODEL:
            raise ValueError(f"{stamp_path.with_suffix('.npy')} has no stamp, so it may be "
                             f"another model's; it is never read for {model} (delete the "
                             "shard folder to embed again)")
        return
    saved = json.loads(stamp_path.read_text())
    want = stamp(model, texts)
    wrong = {key: (saved.get(key), want[key]) for key in ("model", "texts_digest", "n")
             if saved.get(key) != want[key]}
    if wrong:
        raise ValueError(f"{stamp_path.with_suffix('.npy')} was embedded otherwise (have, "
                         f"want): {wrong}; delete the shard folder to embed again")


def spread_positions(n: int, m: int = CHECK_ROWS) -> np.ndarray:
    m = min(m, n)
    return (np.arange(m, dtype=np.int64) * n) // m


def query_rows_check(query_rows: np.ndarray, n_corpus: int, n_queries: int,
                     fresh_meta: dict) -> dict:
    """The drawn query rows against the ones msmarco1m_fresh.json recorded for msmarco1m."""
    rows = fresh_meta["bundle_rows"]
    have = {"query_rows_digest": rows_digest(query_rows), "n_corpus": int(n_corpus),
            "n_queries_source": int(n_queries), "n_query_rows": int(len(query_rows))}
    want = {key: rows[key] for key in have}
    return {"source": f"{FRESH}.json bundle_rows", "have": have, "want": want,
            "ok": have == want}


def check_reference_meta(meta: dict) -> None:
    wrong = {key: (meta.get(key), want) for key, want in REFERENCE_RECIPE.items()
             if meta.get(key) != want}
    if wrong:
        raise ValueError(f"{REFERENCE}.json does not name the bge-small recipe (have, "
                         f"want): {wrong}")


def probe_hours(n: int, seconds: float, total: int = PROBE_TOTAL) -> float:
    return total / (n / seconds) / 3600
