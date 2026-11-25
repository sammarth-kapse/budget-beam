"""Task EB1 (DECISIONS 71): scripts/embed_msmarco.py with another model, on a synthetic
BeIR-shaped pool with stand-in datasets and sentence_transformers modules (no download,
no real model), and the six larger-embedding configs."""
import importlib.util
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import yaml

from budget_beam.data import Bundle, exact_topk
from budget_beam.data import embed_recipe as R
from budget_beam.data import fresh as F
from budget_beam.data.subset import rows_digest

REPO = Path(__file__).resolve().parents[1]
PREFIX = "Represent this sentence for searching relevant passages: "
N_CORPUS, N_QUERIES, N_PASSAGES, N_TRAIN, N_TEST = 400, 600, 300, 30, 20
DIMS = {"BAAI/bge-small-en-v1.5": 16, "BAAI/bge-base-en-v1.5": 24,
        "BAAI/bge-large-en-v1.5": 32}

FAKE_DATASETS = """
import json, os
class _Split:
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, column): return [r[column] for r in self.rows]
    def select(self, idx): return _Split([self.rows[int(i)] for i in idx])
def load_dataset(name, config, split):
    assert name == "BeIR/msmarco" and config == split
    return _Split(json.load(open(os.environ["FAKE_MSMARCO"]))[config])
"""
FAKE_ST = f"""
import hashlib, os
import numpy as np
DIMS = {DIMS!r}
def vector(model, text):
    key = (model + "|" + text).encode()
    seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
    v = np.random.default_rng(seed).standard_normal(DIMS[model])
    return (v / np.linalg.norm(v)).astype(np.float32)
class SentenceTransformer:
    def __init__(self, model, device="cpu"):
        assert model in DIMS
        self.model = model
    def encode(self, texts, batch_size=1, normalize_embeddings=False, **kw):
        assert normalize_embeddings
        with open(os.environ["FAKE_LOG"], "a") as log:
            log.write(f"{{self.model}} {{len(texts)}}\\n")
        return np.stack([vector(self.model, t) for t in texts])
"""


def _vector(path: Path):
    """The stand-in model's vector function, to compute what the script should write."""
    spec = importlib.util.spec_from_file_location("_fake_st_eb1", path)
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    return st.vector


@pytest.fixture
def world(tmp_path):
    """The pool, the stand-ins, and msmarco1m built by the bge-small recipe on it (float16
    shards widened), with msmarco1m_fresh.json's record of its query rows."""
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "datasets.py").write_text(textwrap.dedent(FAKE_DATASETS))
    (fake / "sentence_transformers.py").write_text(textwrap.dedent(FAKE_ST))
    vec = _vector(fake / "sentence_transformers.py")
    pool = {"corpus": [{"_id": f"p{i}", "text": f"passage {i}"} for i in range(N_CORPUS)],
            "queries": [{"_id": f"q{i}", "text": f"query {i}"} for i in range(N_QUERIES)]}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    passages, queries = F.bundle_rows(N_CORPUS, N_QUERIES, N_PASSAGES, N_TRAIN + N_TEST)
    small = R.MODELS["bge-small"]
    base = np.stack([vec(small, f"passage {i}") for i in passages]).astype(np.float16)
    q = np.stack([vec(small, PREFIX + f"query {i}") for i in queries]).astype(np.float16)
    data = tmp_path / "data"
    Bundle.from_vectors("msmarco1m", base, q[:N_TRAIN], q[N_TRAIN:],
                        meta=dict(R.REFERENCE_RECIPE)).save(data)
    (data / "msmarco1m_fresh.json").write_text(json.dumps({"bundle_rows": {
        "n_corpus": N_CORPUS, "n_queries_source": N_QUERIES,
        "n_query_rows": N_TRAIN + N_TEST, "query_rows_digest": rows_digest(queries)}}))
    env = {**os.environ, "BUDGET_BEAM_DATA": str(data), "FAKE_MSMARCO": str(tmp_path / "pool.json"),
           "FAKE_LOG": str(tmp_path / "encode.log"),
           "PYTHONPATH": os.pathsep.join([str(fake), str(REPO / "python")])}
    return {"env": env, "data": data, "vec": vec, "passages": passages, "queries": queries,
            "log": tmp_path / "encode.log"}


def run(world, *args):
    cmd = [sys.executable, str(REPO / "scripts" / "embed_msmarco.py"), "--passages",
           str(N_PASSAGES), "--train", str(N_TRAIN), "--test", str(N_TEST), *args]
    return subprocess.run(cmd, env=world["env"], capture_output=True, text=True)


def files(folder: Path) -> dict:
    return {p.relative_to(folder): p.stat().st_mtime_ns for p in folder.rglob("*")}


def expected(world, model: str):
    vec, name = world["vec"], R.MODELS[model]
    base = np.stack([vec(name, f"passage {i}") for i in world["passages"]])
    q = np.stack([vec(name, PREFIX + f"query {i}") for i in world["queries"]])
    widen = lambda a: a.astype(np.float16).astype(np.float32)  # noqa: E731
    return widen(base), widen(q)


def test_another_model_embeds_the_same_rows_and_records_its_checks(world):
    out = run(world, "--model", "bge-base", "--name", "msm_base")
    assert out.returncode == 0, out.stderr + out.stdout
    bundle = Bundle.load(world["data"], "msm_base")
    base, q = expected(world, "bge-base")
    assert np.array_equal(bundle.base, base) and bundle.base.shape[1] == 24
    assert np.array_equal(bundle.train, q[:N_TRAIN]) and np.array_equal(bundle.test, q[N_TRAIN:])
    ids, kth = exact_topk(base, q[N_TRAIN:], 10)
    assert np.array_equal(bundle.gt_test, ids) and np.array_equal(bundle.kth_test, kth)
    meta = bundle.meta
    # the draw is fresh.bundle_rows'
    assert meta["passage_rows_digest"] == rows_digest(world["passages"])
    assert meta["query_rows_digest"] == rows_digest(world["queries"])
    assert meta["model"] == "BAAI/bge-base-en-v1.5" and meta["dim"] == 24
    assert {k: meta[k] for k in ("source", "query_prefix", "sample_seed", "normalized")} == {
        k: R.REFERENCE_RECIPE[k] for k in ("source", "query_prefix", "sample_seed", "normalized")}
    assert "float16" in meta["dtype"] and meta["device"] == "cpu" and "git_sha" in meta
    checks = meta["row_checks"]
    assert checks["query_rows"]["ok"]
    rows = checks["passage_rows"]
    assert rows["ok"] and rows["share_at_threshold"] == 1.0 and rows["float16_exact_share"] == 1.0
    assert rows["n"] == N_PASSAGES and rows["rule"] == R.SPREAD_RULE
    assert rows["positions_digest"] == rows_digest(R.spread_positions(N_PASSAGES))
    stamp = json.loads((world["data"] / "msm_base_shards" / "base" / "0000.json").read_text())
    assert stamp["model"] == "BAAI/bge-base-en-v1.5" and stamp["dtype"] == "float16"
    assert stamp["n"] == N_PASSAGES


def test_spread_positions():
    assert R.spread_positions(10_000).tolist()[:3] == [0, 5, 10]
    assert len(R.spread_positions(1_000_000)) == 2000
    assert R.spread_positions(1_000_000)[-1] == 999_500
    assert R.spread_positions(300).tolist() == list(range(300))


@pytest.mark.parametrize("args", [("--model", "bge-base"),
                                  ("--model", "bge-large", "--name", "msmarco1m")])
def test_another_model_needs_its_own_name(world, args):
    before = files(world["data"])
    out = run(world, *args)
    assert out.returncode != 0 and "--name" in out.stderr
    assert files(world["data"]) == before


def test_overwrite_is_refused_for_every_model(world):
    before = files(world["data"])
    out = run(world)  # bge-small onto the existing msmarco1m
    assert out.returncode != 0 and "refusing to overwrite" in out.stderr
    assert files(world["data"]) == before
    assert run(world, "--model", "bge-base", "--name", "msm_base").returncode == 0
    written = files(world["data"])
    again = run(world, "--model", "bge-base", "--name", "msm_base")
    assert again.returncode != 0 and "refusing to overwrite" in again.stderr
    assert files(world["data"]) == written


def _plant_shard(world, name: str, stamp: dict | None):
    folder = world["data"] / f"{name}_shards" / "base"
    folder.mkdir(parents=True)
    np.save(folder / "0000.npy", np.zeros((N_PASSAGES, 24), np.float16))
    if stamp is not None:
        (folder / "0000.json").write_text(json.dumps(stamp))


def _texts():
    return [f"passage {i}" for i in F.bundle_rows(N_CORPUS, N_QUERIES, N_PASSAGES,
                                                   N_TRAIN + N_TEST)[0]]


@pytest.mark.parametrize("stamp", [
    R.stamp("bge-large", _texts()),                                   # another model
    R.stamp("bge-base", _texts()[::-1]),                              # other texts
    None])                                                            # unstamped (old)
def test_a_shard_of_another_model_or_texts_or_unstamped_stops_the_run(world, stamp):
    _plant_shard(world, "msm_base", stamp)
    out = run(world, "--model", "bge-base", "--name", "msm_base")
    assert out.returncode != 0
    assert ("no stamp" if stamp is None else "embedded otherwise") in out.stderr
    assert not (world["data"] / "msm_base.npz").exists()
    assert not (world["data"] / "msm_base.json").exists()


def test_failed_query_row_check_writes_nothing(world):
    path = world["data"] / "msmarco1m_fresh.json"
    meta = json.loads(path.read_text())
    meta["bundle_rows"]["query_rows_digest"] = rows_digest(world["queries"][::-1])
    path.write_text(json.dumps(meta))
    before = files(world["data"])
    out = run(world, "--model", "bge-base", "--name", "msm_base")
    assert out.returncode != 0 and "row check (a) failed" in out.stderr
    assert files(world["data"]) == before
    assert not world["log"].exists()  # nothing embedded


def test_failed_passage_row_check_writes_nothing(world):
    ref = Bundle.load(world["data"], "msmarco1m")
    for ext in ("npz", "json"):
        (world["data"] / f"msmarco1m.{ext}").unlink()
    Bundle.from_vectors("msmarco1m", ref.base[::-1], ref.train, ref.test,
                        meta=dict(R.REFERENCE_RECIPE)).save(world["data"])
    before = files(world["data"])
    out = run(world, "--model", "bge-large", "--name", "msm_large")
    assert out.returncode != 0 and "row check (b) failed" in out.stderr
    assert files(world["data"]) == before
    # only the bge-small check rows were embedded, never the chosen model
    assert world["log"].read_text().split() == ["BAAI/bge-small-en-v1.5", str(N_PASSAGES)]


def test_probe_writes_nothing(world):
    before = files(world["data"])
    out = run(world, "--model", "bge-base", "--name", "msm_base", "--probe", "50")
    assert out.returncode == 0, out.stderr
    assert "passages/s" in out.stdout and "1,025,000" in out.stdout
    assert files(world["data"]) == before
    assert R.probe_hours(1000, 10.0) == pytest.approx(1_025_000 / 100 / 3600)


def test_bge_small_default_path_is_unchanged(world):
    for ext in ("npz", "json"):
        (world["data"] / f"msmarco1m.{ext}").unlink()
    (world["data"] / "msmarco1m_fresh.json").unlink()  # the default path never reads it
    out = run(world)
    assert out.returncode == 0, out.stderr
    bundle = Bundle.load(world["data"], "msmarco1m")
    base, q = expected(world, "bge-small")
    assert np.array_equal(bundle.base, base)
    assert np.array_equal(bundle.train, q[:N_TRAIN]) and np.array_equal(bundle.test, q[N_TRAIN:])
    assert bundle.meta == {"n_base": N_PASSAGES, "dim": 16, "k": 10, **R.REFERENCE_RECIPE}
    assert world["log"].read_text().split() == ["BAAI/bge-small-en-v1.5", str(N_PASSAGES),
                                                "BAAI/bge-small-en-v1.5",
                                                str(N_TRAIN + N_TEST)]


def test_bge_small_reads_unstamped_old_shards(world):
    for ext in ("npz", "json"):
        (world["data"] / f"msmarco1m.{ext}").unlink()
    old = world["data"] / "msmarco1m_shards"
    base, q = expected(world, "bge-small")
    (old / "base").mkdir(parents=True)
    (old / "queries").mkdir()
    np.save(old / "base" / "0000.npy", base.astype(np.float16))
    np.save(old / "queries" / "0000.npy", q.astype(np.float16))
    out = run(world)
    assert out.returncode == 0, out.stderr
    assert not world["log"].exists()  # both shards read as they are, nothing embedded
    assert np.array_equal(Bundle.load(world["data"], "msmarco1m").base, base)


CONFIGS = {"msmarco1m": "", "msmarco1m_nsg": "_nsg", "msmarco1m_vamana": "_vamana"}


@pytest.mark.parametrize("tag", ["bgebase", "bgelarge"])
@pytest.mark.parametrize("source", sorted(CONFIGS))
def test_config_differs_from_its_source_only_in_name_dataset_and_references(tag, source):
    src = yaml.safe_load(open(REPO / "configs" / f"{source}.yaml"))
    name = f"msmarco1m_{tag}{CONFIGS[source]}"
    cfg = yaml.safe_load(open(REPO / "configs" / f"{name}.yaml"))
    assert "holdout" not in cfg and "holdout" in src
    hnsw_large = source == "msmarco1m"  # both HNSW configs: Faiss only (DECISIONS 71, 72)
    want = {"name": name, "dataset": {**src["dataset"], "name": f"msmarco1m_{tag}"}}
    if hnsw_large:
        assert "references" not in src
        want["references"] = ["faiss_hnsw_reference"]
    for key in set(src) | set(cfg):
        if key == "holdout":
            continue
        assert cfg.get(key) == want.get(key, src.get(key)), (name, key)
    assert set(cfg) == set(src) - {"holdout"} | ({"references"} if hnsw_large else set())
