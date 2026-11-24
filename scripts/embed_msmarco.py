"""Builds an MS MARCO 1M bundle: sample passages and queries, embed, ground truth.

    ./.venv/bin/python scripts/embed_msmarco.py --passages 1000000 --device mps
    ./.venv/bin/python scripts/embed_msmarco.py --model bge-base --name msmarco1m_bgebase --device mps

The default (bge-small, BAAI/bge-small-en-v1.5) built msmarco1m. Another model
(bge-base, bge-large; DECISIONS 71) embeds the same rows and needs an explicit
--name other than msmarco1m. Before any full embedding its rows are checked against
msmarco1m: the drawn query rows' digest against msmarco1m_fresh.json, and 2,000
passage rows re-embedded with bge-small against msmarco1m's base; if either fails,
nothing is written. --probe N times N passages and writes nothing.

Shards (50,000 texts, float16) are cached under $BUDGET_BEAM_DATA/<name>_shards/, so
an interrupted run resumes; each new shard has a stamp (model, texts digest), and a
shard of another model or other texts stops the run. The script refuses to write
over an existing bundle.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.data import Bundle
from budget_beam.data import embed_recipe as R
from budget_beam.data.fresh import recipe_check
from budget_beam.data.subset import rows_digest

QUERY_PREFIX = R.QUERY_PREFIX
SHARD = R.SHARD


def embed(model, texts: list[str], cache: Path, batch: int, key: str) -> np.ndarray:
    """Embeds texts shard by shard, reusing shards on disk whose stamp matches."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, start in enumerate(range(0, len(texts), SHARD)):
        chunk = texts[start:start + SHARD]
        path, stamp = cache / f"{i:04d}.npy", cache / f"{i:04d}.json"
        if path.exists():
            R.check_shard(stamp, key, chunk)
        else:
            vectors = model.encode(chunk, batch_size=batch,
                                   normalize_embeddings=True, show_progress_bar=True)
            np.save(path, vectors.astype(np.float16))
            stamp.write_text(json.dumps(R.stamp(key, chunk)))
        parts.append(np.load(path))
    return np.concatenate(parts).astype(np.float32)


def row_checks(folder: Path, corpus, n_queries: int, passage_rows: np.ndarray,
               query_rows: np.ndarray, device: str, batch: int) -> dict:
    """This draw's rows are msmarco1m's: (a) query rows by digest, (b) passage rows by
    re-embedding a spread of them with bge-small. Raises before anything is written."""
    from sentence_transformers import SentenceTransformer

    fresh_path = folder / f"{R.FRESH}.json"
    if not fresh_path.exists():
        raise SystemExit(f"row check (a) needs {fresh_path}; nothing written")
    queries = R.query_rows_check(query_rows, len(corpus), n_queries,
                                 json.loads(fresh_path.read_text()))
    print(f"row check (a): query rows {'match' if queries['ok'] else 'DIFFER from'} "
          f"{R.FRESH}.json")
    if not queries["ok"]:
        raise SystemExit(f"row check (a) failed: {queries}; nothing written")

    meta = json.loads((folder / f"{R.REFERENCE}.json").read_text())
    try:
        R.check_reference_meta(meta)
    except ValueError as e:
        raise SystemExit(f"row check (b): {e}; nothing written")
    if int(meta["n_base"]) != len(passage_rows):
        raise SystemExit(f"row check (b): {R.REFERENCE} has {meta['n_base']} passages, this "
                         f"draw {len(passage_rows)}; nothing written")
    positions = R.spread_positions(len(passage_rows))
    with np.load(folder / f"{R.REFERENCE}.npz") as z:
        reference = np.asarray(z["base"][positions], np.float32)
    small = SentenceTransformer(R.MODELS[R.DEFAULT_MODEL], device=device)
    texts = corpus.select(passage_rows[positions])["text"]
    again = small.encode(texts, batch_size=batch, normalize_embeddings=True,
                         show_progress_bar=False)
    del small
    check = recipe_check(np.asarray(again, np.float32), reference)
    print(f"row check (b): {check['share_at_threshold']:.4%} of {check['n']} passage rows at "
          f"cosine >= {check['cosine_threshold']} (float16-exact "
          f"{check['float16_exact_share']:.2%})")
    passages = {"reference": R.REFERENCE, "rule": R.SPREAD_RULE, "n": int(len(positions)),
                "positions_digest": rows_digest(positions),
                "re_embedded_with": R.MODELS[R.DEFAULT_MODEL], **check}
    if not check["ok"]:
        raise SystemExit(f"row check (b) failed: {passages}; nothing written")
    return {"query_rows": queries, "passage_rows": passages}


def probe(model, corpus, passage_rows: np.ndarray, n: int, batch: int) -> None:
    """Times n passages spread over the sample; keeps nothing."""
    texts = corpus.select(passage_rows[R.spread_positions(len(passage_rows), n)])["text"]
    model.encode(texts[:batch], batch_size=batch, normalize_embeddings=True)  # warm up
    start = time.perf_counter()
    model.encode(texts, batch_size=batch, normalize_embeddings=True, show_progress_bar=True)
    seconds = time.perf_counter() - start
    print(f"probe: {len(texts)} passages in {seconds:.1f} s, {len(texts) / seconds:.1f} "
          f"passages/s; {R.PROBE_TOTAL:,} texts (1,000,000 passages + 25,000 queries) at "
          f"this rate: {R.probe_hours(len(texts), seconds):.2f} h (queries are shorter "
          "than passages, so this leans high); nothing written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passages", type=int, default=1_000_000)
    parser.add_argument("--train", type=int, default=20_000)
    parser.add_argument("--test", type=int, default=5_000)
    parser.add_argument("--model", default=R.DEFAULT_MODEL, choices=sorted(R.MODELS))
    parser.add_argument("--name", default=None,
                        help=f"bundle name (default {R.REFERENCE} for bge-small; required "
                             "for any other model)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--probe", type=int, nargs="?", const=R.CHECK_ROWS, default=None,
                        metavar="N", help="time N passages (default 2,000), write nothing")
    args = parser.parse_args()
    try:
        name = R.bundle_name(args.model, args.name)
        if args.probe is None:
            R.refuse_existing(data_dir(), name)
    except (ValueError, FileExistsError) as e:
        raise SystemExit(str(e))

    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    rng = np.random.default_rng(0)
    corpus = load_dataset("BeIR/msmarco", "corpus", split="corpus")
    queries = load_dataset("BeIR/msmarco", "queries", split="queries")
    passage_rows = np.sort(rng.choice(len(corpus), args.passages, replace=False))
    query_rows = rng.choice(len(queries), args.train + args.test, replace=False)

    if args.probe is not None:
        probe(SentenceTransformer(R.MODELS[args.model], device=args.device), corpus,
              passage_rows, args.probe, args.batch)
        return
    checks = None
    if args.model != R.DEFAULT_MODEL:
        checks = row_checks(data_dir(), corpus, len(queries), passage_rows, query_rows,
                            args.device, args.batch)

    model = SentenceTransformer(R.MODELS[args.model], device=args.device)
    cache = data_dir() / f"{name}_shards"
    base = embed(model, corpus.select(passage_rows)["text"], cache / "base", args.batch,
                 args.model)
    query_text = [QUERY_PREFIX + q for q in queries.select(query_rows)["text"]]
    q = embed(model, query_text, cache / "queries", args.batch, args.model)

    meta = {"source": "BeIR/msmarco", "model": R.MODELS[args.model],
            "query_prefix": QUERY_PREFIX, "sample_seed": 0, "normalized": True}
    if checks is not None:
        from budget_beam.records import code_state
        state = code_state()
        meta.update({
            "dim": int(base.shape[1]), "same_rows_as": R.REFERENCE,
            "dtype": "float32 widened from float16 shards (as msmarco1m)",
            "passage_rows_digest": rows_digest(passage_rows),
            "query_rows_digest": rows_digest(query_rows), "row_checks": checks,
            "device": args.device, "script": "scripts/embed_msmarco.py",
            "git_sha": state["git_sha"], "git_dirty": state["git_dirty"]})
    try:
        R.refuse_existing(data_dir(), name)  # again: embedding takes hours
    except FileExistsError as e:
        raise SystemExit(str(e))
    bundle = Bundle.from_vectors(name, base, q[: args.train], q[args.train:], meta=meta)
    bundle.save(data_dir())
    print(f"saved {name}: base {base.shape}, queries {q.shape} -> {data_dir()}")


if __name__ == "__main__":
    sys.exit(main())
