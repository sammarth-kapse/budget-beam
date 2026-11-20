"""MS MARCO text for Live Search: query and passage text behind the bundle's rows.

    PYTHONPATH=python ./.venv/bin/python -m demo.text --bundle msmarco1m [--device mps]

Rebuilds the bundle's row draw exactly as scripts/embed_msmarco.py made it
(`data.fresh.bundle_rows`: default_rng(0), passage rows first, then train + test
query rows) from the BeIR/msmarco corpus and queries in the local Hugging Face cache
(offline; nothing is downloaded), checks the query-row digest against the one the
fresh-query step recorded after re-embedding all 25,000 query rows
($BUDGET_BEAM_DATA/<bundle>_fresh.json), then re-embeds a sample of query and passage
rows with the bundle's recipe and requires every one to match its stored vector
(cosine >= 0.9999). Writes $BUDGET_BEAM_DATA/demo/text/<bundle>.sqlite and nothing
else; refuses to overwrite it.

ID namespaces: `test_index` (row of the bundle's test queries; half B is the held-out
half), `base_row` (row of the bundle's base = the graph's node id), and the source's
own `query_id` / `passage_id` (BeIR/msmarco `_id`). They are never mixed.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
from pathlib import Path

import numpy as np

SOURCE = "BeIR/msmarco"
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
COS = 0.9999
SAMPLE = 256
BATCH = 50_000


def text_path(bundle: str) -> Path:
    from budget_beam.config import data_dir
    return data_dir() / "demo" / "text" / f"{bundle}.sqlite"


class TextStore:
    """Read-only lookups in a verified text file (None where the file is absent)."""

    def __init__(self, path: Path):
        self.path = path
        self.db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self.meta = {k: json.loads(v) for k, v in self.db.execute("select key, value from meta")}
        if not self.meta.get("verified", {}).get("ok"):
            raise ValueError(f"{path} is not marked verified")

    @classmethod
    def open(cls, bundle: str) -> "TextStore | None":
        path = text_path(bundle)
        return cls(path) if path.exists() else None

    def verification(self) -> dict:
        v = self.meta["verified"]
        return {"file": self.path.name, "query_rows_digest": self.meta["query_rows_digest"],
                "sample_cosine_min": {"queries": v["queries"]["cos_min"],
                                      "passages": v["passages"]["cos_min"]},
                "sample_sizes": {"queries": v["queries"]["n"], "passages": v["passages"]["n"]},
                "threshold": v["threshold"]}

    def query(self, test_index: int) -> dict | None:
        row = self.db.execute("select source_row, query_id, text from queries where split = "
                              "'test' and idx = ?", (int(test_index),)).fetchone()
        if row is None:
            return None
        return {"namespace": "msmarco query", "source": SOURCE, "source_row": row[0],
                "query_id": row[1], "text": row[2]}

    def queries(self, test_indices) -> dict[int, dict]:
        return {int(i): q for i in test_indices if (q := self.query(int(i))) is not None}

    def passages(self, base_rows) -> dict[int, dict]:
        out = {}
        for i in base_rows:
            row = self.db.execute("select source_row, passage_id, title, text from passages "
                                  "where base_row = ?", (int(i),)).fetchone()
            if row is not None:
                out[int(i)] = {"source_row": row[0], "passage_id": row[1], "title": row[2],
                               "text": row[3]}
        return out


def _cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bundle", default="msmarco1m")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args(argv)
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer

    from budget_beam.config import data_dir
    from budget_beam.data import Bundle
    from budget_beam.data import fresh as F
    from budget_beam.data.subset import rows_digest
    from budget_beam.records import code_state

    out = text_path(args.bundle)
    if out.exists():
        raise SystemExit(f"{out} exists; it is written once (move it away to rebuild)")
    folder = data_dir()
    bundle = Bundle.load(folder, args.bundle)
    recipe = {"source": SOURCE, "model": MODEL, "query_prefix": QUERY_PREFIX,
              "sample_seed": 0, "normalized": True}
    wrong = {k: (bundle.meta.get(k), v) for k, v in recipe.items() if bundle.meta.get(k) != v}
    if wrong:
        raise SystemExit(f"{args.bundle}.json does not name the recipe (have, want): {wrong}")
    fresh = json.loads((folder / f"{args.bundle}_fresh.json").read_text())["bundle_rows"]
    corpus = load_dataset(SOURCE, "corpus", split="corpus")
    queries = load_dataset(SOURCE, "queries", split="queries")
    if (len(corpus), len(queries)) != (fresh["n_corpus"], fresh["n_queries_source"]):
        raise SystemExit(f"source sizes {len(corpus)}, {len(queries)} are not the recorded "
                         f"{fresh['n_corpus']}, {fresh['n_queries_source']}")
    n_train, n_test = len(bundle.train), len(bundle.test)
    passage_rows, query_rows = F.bundle_rows(len(corpus), len(queries), len(bundle.base),
                                             n_train + n_test)
    digest = rows_digest(query_rows)
    if digest != fresh["query_rows_digest"]:
        raise SystemExit(f"query rows digest {digest} is not the recorded "
                         f"{fresh['query_rows_digest']}")

    # verify a sample against the stored vectors before writing anything
    rng = np.random.default_rng(12345)
    q_sample = np.sort(rng.choice(n_test, min(SAMPLE, n_test), replace=False))
    p_sample = np.sort(rng.choice(len(bundle.base), SAMPLE, replace=False))
    model = SentenceTransformer(MODEL, device=args.device)
    q_text = queries.select(query_rows[n_train + q_sample])["text"]
    p_text = corpus.select(passage_rows[p_sample])["text"]
    q_vec = model.encode([QUERY_PREFIX + t for t in q_text], normalize_embeddings=True,
                         convert_to_numpy=True)
    p_vec = model.encode(p_text, normalize_embeddings=True, convert_to_numpy=True)
    cq = _cosines(np.asarray(q_vec, np.float64), bundle.test[q_sample].astype(np.float64))
    cp = _cosines(np.asarray(p_vec, np.float64), bundle.base[p_sample].astype(np.float64))
    verified = {"threshold": COS, "seed": 12345,
                "queries": {"n": len(q_sample), "cos_min": float(cq.min()),
                            "share_at_threshold": float((cq >= COS).mean())},
                "passages": {"n": len(p_sample), "cos_min": float(cp.min()),
                             "share_at_threshold": float((cp >= COS).mean())},
                "embedded_with": f"sentence-transformers {MODEL}, normalize_embeddings=True, "
                                 f"device {args.device}; queries with the recipe prefix"}
    verified["ok"] = bool((cq >= COS).all() and (cp >= COS).all())
    print(f"sample check: queries min cosine {cq.min():.6f}, passages {cp.min():.6f}")
    if not verified["ok"]:
        raise SystemExit(f"text check failed ({verified}); nothing written")

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".sqlite.tmp")
    if tmp.exists():
        tmp.unlink()
    db = sqlite3.connect(tmp)
    db.executescript("""
        create table meta (key text primary key, value text);
        create table queries (split text, idx integer, source_row integer, query_id text,
                              text text, primary key (split, idx));
        create table passages (base_row integer primary key, source_row integer,
                               passage_id text, title text, text text);""")
    q_ids, q_texts = queries["_id"], queries["text"]
    rows = [("train" if j < n_train else "test", j if j < n_train else j - n_train, int(r),
             q_ids[int(r)], q_texts[int(r)]) for j, r in enumerate(query_rows)]
    db.executemany("insert into queries values (?, ?, ?, ?, ?)", rows)
    for start in range(0, len(passage_rows), BATCH):
        part = corpus.select(passage_rows[start:start + BATCH])
        db.executemany("insert into passages values (?, ?, ?, ?, ?)",
                       zip(range(start, start + len(part)),
                           (int(r) for r in passage_rows[start:start + BATCH]),
                           part["_id"], part["title"], part["text"]))
        print(f"passages {start + len(part)} / {len(passage_rows)}")
    state = code_state()
    meta = {"bundle": args.bundle, "source": SOURCE, "recipe": recipe,
            "n_corpus": len(corpus), "n_queries_source": len(queries),
            "rule": "data.fresh.bundle_rows (embed_msmarco.py's draw)",
            "query_rows_digest": digest, "verified": verified,
            "namespaces": {"test_index": "row of the bundle's test queries",
                           "base_row": "row of the bundle's base (graph node id)",
                           "query_id": "BeIR/msmarco queries _id",
                           "passage_id": "BeIR/msmarco corpus _id"},
            "git_sha": state["git_sha"], "git_dirty": state["git_dirty"],
            "command": f"PYTHONPATH=python ./.venv/bin/python -m demo.text --bundle "
                       f"{args.bundle} --device {args.device}"}
    db.executemany("insert into meta values (?, ?)",
                   [(k, json.dumps(v)) for k, v in meta.items()])
    db.commit()
    db.close()
    os.replace(tmp, out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
