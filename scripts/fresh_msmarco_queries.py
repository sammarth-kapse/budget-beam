"""Fresh MS MARCO test queries for the `holdout` step (task F, DECISIONS 66).

    PYTHONPATH=python ./.venv/bin/python scripts/fresh_msmarco_queries.py --device mps

1. Rebuilds the bundle's query rows as scripts/embed_msmarco.py drew them
   (default_rng(0): passage rows first, then train + test query rows), embeds
   those texts with the bundle's recipe and compares them, row by row, with the
   bundle's train then test vectors. Below 99% of rows at cosine >= 0.9999 it
   stops and writes no queries: the bundle was not built this way.
2. Draws the pool queries with default_rng(1) among the other rows, never a
   bundle query's text or another drawn query's (lower case, whitespace
   normalised), and embeds them with the same recipe.
3. Writes $BUDGET_BEAM_DATA/<name>.npz and .json: exact top-10 ids and k-th
   distances against the bundle's base, the recipe check, the seeds, the bundle's
   digest, the pool row ids and the share of half A, half B and the fresh set
   whose nearest training query has cosine >= 0.98.

Embeddings are cached as float32 shards under $BUDGET_BEAM_DATA/<name>_shards/
(each with a digest of its texts), so an interrupted run resumes. Refuses to
overwrite an existing <name>.npz or .json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.data import Bundle
from budget_beam.data import fresh as F
from budget_beam.data.checks import query_split_check
from budget_beam.data.holdout import make_holdout
from budget_beam.data.subset import rows_digest
from budget_beam.records import code_state

SOURCE = "BeIR/msmarco"
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RECIPE = {"source": SOURCE, "model": MODEL, "query_prefix": QUERY_PREFIX, "sample_seed": 0,
          "normalized": True}
SHARD = 5_000


def _texts_digest(texts: list[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for t in texts:
        h.update(t.encode("utf-8") + b"\0")
    return h.hexdigest()


def embed(model, texts: list[str], cache: Path, batch: int) -> np.ndarray:
    """Unit-length float32 embeddings, shard by shard; a shard on disk is reused only
    if it was made from the same texts."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, start in enumerate(range(0, len(texts), SHARD)):
        chunk = texts[start:start + SHARD]
        path, stamp = cache / f"{i:04d}.npy", cache / f"{i:04d}.json"
        digest = _texts_digest(chunk)
        if path.exists():
            saved = json.loads(stamp.read_text()) if stamp.exists() else {}
            if saved.get("texts_digest") != digest:
                raise SystemExit(f"{path} was embedded from other texts; delete {cache} "
                                 "to embed again")
        else:
            vectors = model.encode(chunk, batch_size=batch, normalize_embeddings=True,
                                   show_progress_bar=True, convert_to_numpy=True)
            np.save(path, np.asarray(vectors, np.float32))
            stamp.write_text(json.dumps({"texts_digest": digest, "n": len(chunk),
                                         "model": MODEL, "dtype": "float32"}))
        parts.append(np.load(path))
    return np.concatenate(parts).astype(np.float32)


def check_meta(bundle: Bundle) -> None:
    """The bundle's meta must name this recipe (the user's facts of Nov 18)."""
    wrong = {key: (bundle.meta.get(key), want) for key, want in RECIPE.items()
             if bundle.meta.get(key) != want}
    if wrong:
        raise SystemExit(f"{bundle.name}.json does not name the recipe (have, want): {wrong}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", default="msmarco1m")
    parser.add_argument("--name", default="msmarco1m_fresh")
    parser.add_argument("--n", type=int, default=10_000, help="fresh queries to draw")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    folder = data_dir()
    for ext in ("npz", "json"):
        if (folder / f"{args.name}.{ext}").exists():
            raise SystemExit(f"{folder / args.name}.{ext} exists; it is written once (move "
                             "it away to rebuild)")
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    bundle = Bundle.load(folder, args.bundle)
    check_meta(bundle)
    corpus = load_dataset(SOURCE, "corpus", split="corpus")
    queries = load_dataset(SOURCE, "queries", split="queries")
    n_passages, n_train, n_test = int(bundle.meta["n_base"]), len(bundle.train), len(bundle.test)
    if n_passages != len(bundle.base):
        raise SystemExit(f"{args.bundle}: meta n_base {n_passages}, base {len(bundle.base)}")
    n_corpus = len(corpus)
    del corpus  # only its length enters the draw
    _, query_rows = F.bundle_rows(n_corpus, len(queries), n_passages, n_train + n_test)
    texts = list(queries["text"])
    ids = list(queries["_id"])
    model = SentenceTransformer(MODEL, device=args.device)
    shards = folder / f"{args.name}_shards"

    print(f"recipe check: re-embedding the bundle's {len(query_rows)} query rows")
    again = embed(model, [QUERY_PREFIX + texts[i] for i in query_rows], shards / "bundle_rows",
                  args.batch)
    check = F.recipe_check(again, np.concatenate([bundle.train, bundle.test]))
    print(f"recipe check: {check['share_at_threshold']:.4%} of rows at cosine >= "
          f"{F.RECIPE_COS} (min {check['cos_min']:.6f}; float16-exact "
          f"{check['float16_exact_share']:.2%})")
    if not check["ok"]:
        raise SystemExit(f"recipe check failed: below {F.RECIPE_SHARE:.0%} of rows match; the "
                         "bundle was not built this way, so no fresh queries are written")

    pool_rows, pool_counts = F.draw_pool(texts, query_rows, args.n)
    print(f"pool: {args.n} rows drawn ({pool_counts})")
    fresh = embed(model, [QUERY_PREFIX + texts[i] for i in pool_rows], shards / "pool",
                  args.batch)
    content = query_split_check({"train": bundle.train, "test": bundle.test, "fresh": fresh})
    if not content["disjoint"]:
        raise SystemExit(f"a fresh vector equals a bundle query vector: {content}")
    state = code_state()
    meta = {"source": SOURCE, "split": "queries",
            "recipe": {**RECIPE, "dtype": "float32", "embedded_with": "sentence-transformers "
                       "encode(normalize_embeddings=True)", "device": args.device,
                       "note": "embed_msmarco.py cached the bundle's shards as float16; "
                               "these vectors are float32"},
            "seeds": {"sample_seed": F.SAMPLE_SEED, "pool_seed": F.POOL_SEED},
            "bundle_rows": {"rule": "embed_msmarco.py: default_rng(0); passage rows, then "
                                    "train + test query rows", "n_corpus": n_corpus,
                            "n_queries_source": len(queries), "n_query_rows": len(query_rows),
                            "query_rows_digest": rows_digest(query_rows)},
            "recipe_check": check, "pool_rule": F.POOL_RULE, "pool_counts": pool_counts,
            "pool_rows": [int(r) for r in pool_rows], "content_check": content,
            "script": "scripts/fresh_msmarco_queries.py", "git_sha": state["git_sha"],
            "git_dirty": state["git_dirty"]}
    holdout = make_holdout(args.name, bundle, fresh, meta,
                           extra={"pool_rows": pool_rows,
                                  "pool_query_ids": np.asarray([ids[i] for i in pool_rows])})
    holdout.save(folder)
    near = holdout.meta["near_train"]["share"]
    print(f"saved {args.name}: {len(fresh)} queries -> {folder}; nearest training query at "
          f"cosine >= 0.98: half A {near['half_a']:.2%}, half B {near['half_b']:.2%}, "
          f"fresh {near['holdout']:.2%}")


if __name__ == "__main__":
    sys.exit(main())
