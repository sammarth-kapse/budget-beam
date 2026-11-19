"""Task F: fresh MS MARCO queries (the draw rules, the recipe check, the holdout file)
and scripts/fresh_msmarco_queries.py end to end on a synthetic pool."""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from budget_beam.calibrate import split_ab
from budget_beam.data import Bundle, exact_topk
from budget_beam.data import fresh as F
from budget_beam.data.holdout import (NEAR_COS, Holdout, make_holdout, near_share,
                                      nearest_train_cosine)
from budget_beam.data.synthetic import make_bundle
from budget_beam.data.truth import bundle_digest

REPO = Path(__file__).resolve().parents[1]
# embed_msmarco.py's draw on a synthetic pool (50 passages, 40 queries, 10 + 12 rows),
# computed once with its own lines and stored.
STORED_PASSAGES = [0, 1, 3, 8, 11, 13, 21, 26, 34, 40]
STORED_QUERIES = [19, 30, 21, 13, 33, 8, 29, 0, 28, 1, 27, 25]
EMBED_LINES = (
    "rng = np.random.default_rng(0)",
    "passage_rows = np.sort(rng.choice(len(corpus), args.passages, replace=False))",
    "query_rows = rng.choice(len(queries), args.train + args.test, replace=False)")


def test_rebuilt_rows_equal_the_stored_row_list():
    source = (REPO / "scripts" / "embed_msmarco.py").read_text()
    assert all(line in source for line in EMBED_LINES)  # the draw being rebuilt
    passages, queries = F.bundle_rows(50, 40, 10, 12)
    assert passages.tolist() == STORED_PASSAGES and queries.tolist() == STORED_QUERIES
    rng = np.random.default_rng(0)  # the script's lines, verbatim
    assert np.array_equal(np.sort(rng.choice(50, 10, replace=False)), passages)
    assert np.array_equal(rng.choice(40, 12, replace=False), queries)


def _texts(n: int) -> list[str]:
    """Query texts with duplicates that differ only in case and whitespace."""
    rng = np.random.default_rng(3)
    base = [f"what is item {i % (n // 3)}" for i in range(n)]
    out = []
    for i, t in enumerate(base):
        if rng.random() < 0.5:
            t = t.upper() if i % 2 else f"  {t.replace(' ', '   ')}\t"
        out.append(t)
    return out


def test_a_drawn_query_is_never_a_bundle_query_by_row_or_text():
    texts = _texts(300)
    _, bundle_rows = F.bundle_rows(1000, len(texts), 100, 40)
    rows, counts = F.draw_pool(texts, bundle_rows, 30)
    assert len(rows) == 30 and len(set(rows.tolist())) == 30
    assert not set(rows.tolist()) & set(bundle_rows.tolist())
    bundle_text = {F.normalise_text(texts[i]) for i in bundle_rows}
    drawn = [F.normalise_text(texts[i]) for i in rows]
    assert not set(drawn) & bundle_text and len(set(drawn)) == len(drawn)
    assert counts["skipped_text_of_a_bundle_query"] > 0
    assert counts["walked"] == 30 + counts["skipped_text_of_a_bundle_query"] + \
        counts["skipped_text_of_a_kept_query"]
    # the rule: walk default_rng(1)'s permutation of the other rows (ascending first)
    order = np.random.default_rng(1).permutation(np.setdiff1d(np.arange(300), bundle_rows))
    want, seen = [], set(bundle_text)
    for r in order:
        if F.normalise_text(texts[r]) not in seen:
            seen.add(F.normalise_text(texts[r]))
            want.append(int(r))
    assert rows.tolist() == want[:30]
    with pytest.raises(ValueError, match="pool rule"):
        F.draw_pool(texts, bundle_rows, 10_000)


def test_recipe_check():
    rng = np.random.default_rng(0)
    q = rng.standard_normal((200, 16)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    stored = q.astype(np.float16).astype(np.float32)  # embed_msmarco.py's float16 shards
    check = F.recipe_check(q, stored)
    assert check["ok"] and check["share_at_threshold"] == 1.0
    assert check["float16_exact_share"] == 1.0
    swapped = stored.copy()
    swapped[:10] = stored[10:20]  # 95% of rows in place: below the 99% bar
    check = F.recipe_check(q, swapped)
    assert not check["ok"] and check["share_at_threshold"] == pytest.approx(0.95)
    with pytest.raises(ValueError):
        F.recipe_check(q[:10], stored)


def test_holdout_file_is_exact_written_once_and_tied_to_its_bundle(tmp_path):
    bundle = make_bundle(n_base=2000, n_train=300, n_test=100, dim=16, name="synth_h")
    other = make_bundle(n_base=200, n_train=30, n_test=10, dim=16, seed=4)
    h = make_holdout("synth_h_fresh", bundle, other.test, {"source": "test"},
                     extra={"pool_rows": np.arange(10)})
    ids, kth = exact_topk(bundle.base, other.test, 10)
    assert np.array_equal(h.gt, ids) and np.array_equal(h.kth, kth)
    assert h.meta["bundle_digest"] == bundle_digest(bundle) and h.meta["k"] == 10
    cos = nearest_train_cosine(bundle.train, other.test)
    u = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)  # noqa: E731
    assert np.allclose(cos, (u(other.test) @ u(bundle.train).T).max(1))
    half_a, half_b = split_ab(len(bundle.test))
    share = h.meta["near_train"]["share"]
    assert share["holdout"] == near_share(cos)
    assert share["half_a"] == float((nearest_train_cosine(bundle.train, bundle.test[half_a])
                                     >= NEAR_COS).mean())
    assert share["half_b"] == near_share(nearest_train_cosine(bundle.train,
                                                              bundle.test[half_b]))
    h.save(tmp_path)
    back = Holdout.load(tmp_path, "synth_h_fresh")
    assert back.digest() == h.digest() == json.loads(
        (tmp_path / "synth_h_fresh.json").read_text())["digest"]
    assert np.array_equal(back.extra["pool_rows"], np.arange(10))
    with pytest.raises(FileExistsError):
        h.save(tmp_path)


FAKE_DATASETS = """
import json, os
class _Split:
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, column): return [r[column] for r in self.rows]
def load_dataset(name, config, split):
    assert name == "BeIR/msmarco" and config == split
    return _Split(json.load(open(os.environ["FAKE_MSMARCO"]))[config])
"""
FAKE_ST = """
import hashlib
import numpy as np
def vector(text):
    seed = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")
    v = np.random.default_rng(seed).standard_normal(16)
    return (v / np.linalg.norm(v)).astype(np.float32)
class SentenceTransformer:
    def __init__(self, model, device="cpu"):
        assert model == "BAAI/bge-small-en-v1.5"
    def encode(self, texts, batch_size=1, normalize_embeddings=False, **kw):
        assert normalize_embeddings
        return np.stack([vector(t) for t in texts])
"""


def _fake_world(tmp_path: Path, swap_test: bool = False) -> dict:
    """A BeIR-shaped pool, stand-in libraries, and a bundle built by embed_msmarco.py's
    recipe on it (shards rounded to float16, as that script stored them)."""
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "datasets.py").write_text(textwrap.dedent(FAKE_DATASETS))
    (fake / "sentence_transformers.py").write_text(textwrap.dedent(FAKE_ST))
    texts = _texts(600)
    pool = {"corpus": [{"_id": f"p{i}", "text": f"passage {i}"} for i in range(400)],
            "queries": [{"_id": f"q{i}", "text": t} for i, t in enumerate(texts)]}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    spec = importlib.util.spec_from_file_location("_fake_st", fake / "sentence_transformers.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    vec = st.vector
    passages, queries = F.bundle_rows(400, 600, 300, 50)
    prefix = "Represent this sentence for searching relevant passages: "
    q = np.stack([vec(prefix + texts[i]) for i in queries]).astype(np.float16)
    base = np.stack([vec(f"passage {i}") for i in passages]).astype(np.float16)
    test = q[30:][::-1] if swap_test else q[30:]
    meta = {"source": "BeIR/msmarco", "model": "BAAI/bge-small-en-v1.5", "query_prefix": prefix,
            "sample_seed": 0, "normalized": True}
    data = tmp_path / "data"
    Bundle.from_vectors("msm", base, q[:30], test, meta=meta).save(data)
    env = {**os.environ, "BUDGET_BEAM_DATA": str(data), "FAKE_MSMARCO": str(tmp_path / "pool.json"),
           "PYTHONPATH": os.pathsep.join([str(fake), str(REPO / "python")])}
    cmd = [sys.executable, str(REPO / "scripts" / "fresh_msmarco_queries.py"), "--bundle", "msm",
           "--name", "msm_fresh", "--n", "40"]
    return {"env": env, "cmd": cmd, "data": data, "texts": texts, "query_rows": queries,
            "vector": vec, "prefix": prefix}


def test_script_end_to_end_on_a_synthetic_pool(tmp_path):
    w = _fake_world(tmp_path)
    run = subprocess.run(w["cmd"], env=w["env"], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr + run.stdout
    h = Holdout.load(w["data"], "msm_fresh")
    meta, rows = h.meta, h.extra["pool_rows"]
    assert meta["recipe_check"]["ok"] and meta["recipe_check"]["share_at_threshold"] == 1.0
    assert meta["recipe_check"]["float16_exact_share"] == 1.0
    assert meta["seeds"] == {"sample_seed": 0, "pool_seed": 1}
    assert meta["pool_rows"] == rows.tolist() and len(rows) == 40
    assert meta["bundle_rows"]["n_corpus"] == 400
    want, _ = F.draw_pool(w["texts"], w["query_rows"], 40)
    assert rows.tolist() == want.tolist()
    bundle = Bundle.load(w["data"], "msm")
    assert meta["bundle_digest"] == bundle_digest(bundle)
    fresh = np.stack([w["vector"](w["prefix"] + w["texts"][i]) for i in rows])
    assert np.array_equal(h.queries, fresh)  # float32, unit length
    assert np.allclose(np.linalg.norm(h.queries, axis=1), 1, atol=1e-6)
    ids, kth = exact_topk(bundle.base, fresh, 10)
    assert np.array_equal(h.gt, ids) and np.array_equal(h.kth, kth)
    assert set(meta["near_train"]["share"]) == {"half_a", "half_b", "holdout"}
    assert meta["content_check"]["disjoint"]
    again = subprocess.run(w["cmd"], env=w["env"], capture_output=True, text=True)
    assert again.returncode != 0 and "written once" in again.stderr


def test_script_stops_and_writes_nothing_when_the_recipe_check_fails(tmp_path):
    w = _fake_world(tmp_path, swap_test=True)  # test rows out of the bundle's order
    run = subprocess.run(w["cmd"], env=w["env"], capture_output=True, text=True)
    assert run.returncode != 0 and "recipe check failed" in run.stderr
    assert not (w["data"] / "msm_fresh.npz").exists()
    assert not (w["data"] / "msm_fresh.json").exists()
