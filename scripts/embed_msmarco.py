"""Builds the MS MARCO 1M bundle: sample passages and queries, embed, ground truth.

    ./.venv/bin/python scripts/embed_msmarco.py --passages 1000000 --device mps

NOT YET RUN. The dataset ids and column names below are our best knowledge of
the BeIR/msmarco layout on Hugging Face; check them on first use.
Embedding 1M passages takes roughly an hour on an Apple GPU, longer on CPU.
Shards are cached, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

from budget_beam.config import data_dir
from budget_beam.data import Bundle

MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SHARD = 50_000


def embed(model, texts: list[str], cache: Path, batch: int) -> np.ndarray:
    """Embeds texts shard by shard, reusing shards already on disk."""
    cache.mkdir(parents=True, exist_ok=True)
    parts = []
    for i, start in enumerate(range(0, len(texts), SHARD)):
        path = cache / f"{i:04d}.npy"
        if not path.exists():
            vectors = model.encode(texts[start:start + SHARD], batch_size=batch,
                                   normalize_embeddings=True, show_progress_bar=True)
            np.save(path, vectors.astype(np.float16))
        parts.append(np.load(path))
    return np.concatenate(parts).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passages", type=int, default=1_000_000)
    parser.add_argument("--train", type=int, default=20_000)
    parser.add_argument("--test", type=int, default=5_000)
    parser.add_argument("--name", default="msmarco1m")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    corpus = load_dataset("BeIR/msmarco", "corpus", split="corpus")
    queries = load_dataset("BeIR/msmarco", "queries", split="queries")
    passage_rows = np.sort(rng.choice(len(corpus), args.passages, replace=False))
    query_rows = rng.choice(len(queries), args.train + args.test, replace=False)

    model = SentenceTransformer(MODEL, device=args.device)
    cache = data_dir() / f"{args.name}_shards"
    base = embed(model, corpus.select(passage_rows)["text"], cache / "base", args.batch)
    query_text = [QUERY_PREFIX + q for q in queries.select(query_rows)["text"]]
    q = embed(model, query_text, cache / "queries", args.batch)

    meta = {"source": "BeIR/msmarco", "model": MODEL, "query_prefix": QUERY_PREFIX,
            "sample_seed": 0, "normalized": True}
    bundle = Bundle.from_vectors(args.name, base, q[: args.train], q[args.train:], meta=meta)
    bundle.save(data_dir())
    print(f"saved {args.name}: base {base.shape}, queries {q.shape} -> {data_dir()}")


if __name__ == "__main__":
    main()
