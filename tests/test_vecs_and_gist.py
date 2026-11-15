""".fvecs / .ivecs files, the bundle export (B0) and the GIST1M loader (D1)."""
import inspect
from pathlib import Path

import numpy as np
import pytest

from budget_beam.data import Bundle, exact_topk
from budget_beam.data import vecs
from budget_beam.data.checks import query_split_check
from budget_beam.data.gist import FILES, import_gist, repeated_rows, sample_query_rows
from budget_beam.experiments.setup import load_config


def test_vecs_round_trip_in_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(vecs, "_CHUNK_ROWS", 7)  # several chunks, a ragged last one
    rng = np.random.default_rng(0)
    floats = rng.standard_normal((30, 5)).astype(np.float32)
    ints = rng.integers(-5, 10**6, (30, 4)).astype(np.int32)
    vecs.write_vecs(tmp_path / "a.fvecs", floats)
    vecs.write_vecs(tmp_path / "a.ivecs", ints)

    assert (tmp_path / "a.fvecs").stat().st_size == 30 * (1 + 5) * 4
    assert vecs.count_vecs(tmp_path / "a.fvecs") == 30
    assert np.array_equal(vecs.read_vecs(tmp_path / "a.fvecs"), floats)
    assert np.array_equal(vecs.read_vecs(tmp_path / "a.ivecs"), ints)
    rows = np.array([12, 3, 29])
    assert np.array_equal(vecs.read_vecs(tmp_path / "a.fvecs", rows), floats[rows])
    # TEXMEX layout, byte for byte: int32 dimension, then the values.
    raw = np.fromfile(tmp_path / "a.fvecs", "<i4").reshape(30, 6)
    assert np.all(raw[:, 0] == 5) and np.array_equal(raw[:, 1:].view("<f4"), floats)


def test_vecs_rejects_bad_files(tmp_path):
    vecs.write_vecs(tmp_path / "a.fvecs", np.ones((4, 3), np.float32))
    with (tmp_path / "a.fvecs").open("ab") as f:
        f.write(b"\0\0\0\0")
    with pytest.raises(ValueError, match="whole number"):
        vecs.read_vecs(tmp_path / "a.fvecs")
    raw = np.ones((4, 4), "<i4")
    raw[2, 0] = 7  # a row that claims another dimension
    raw.tofile(tmp_path / "b.ivecs")
    with pytest.raises(ValueError, match="dimension"):
        vecs.read_vecs(tmp_path / "b.ivecs")
    with pytest.raises(ValueError, match="fvecs or .ivecs"):
        vecs.write_vecs(tmp_path / "c.bin", np.ones((2, 2), np.float32))


def test_bundle_export_reads_back(workspace, tmp_path):
    bundle = workspace.bundle
    paths = bundle.export_vecs(tmp_path)
    assert sorted(p.name for p in paths) == sorted(
        f"{bundle.name}_{s}" for s in ("base.fvecs", "train.fvecs", "test.fvecs",
                                       "gt_train.ivecs", "gt_test.ivecs"))
    for field in ("base", "train", "test", "gt_train", "gt_test"):
        suffix = "ivecs" if field.startswith("gt") else "fvecs"
        again = vecs.read_vecs(tmp_path / f"{bundle.name}_{field}.{suffix}")
        assert again.dtype == getattr(bundle, field).dtype
        assert np.array_equal(again, getattr(bundle, field))


def _fake_gist(folder, n_base=3000, n_learn=900, n_query=50, dim=24, seed=0):
    """A small folder in the TEXMEX GIST layout, with exact official ground truth."""
    rng = np.random.default_rng(seed)
    base = rng.random((n_base, dim), dtype=np.float32)  # raw, not unit length
    learn = rng.random((n_learn, dim), dtype=np.float32)
    query = rng.random((n_query, dim), dtype=np.float32)
    gt, _ = exact_topk(base, query, 100)
    for key, array in {"base": base, "learn": learn, "query": query,
                       "groundtruth": gt}.items():
        vecs.write_vecs(folder / FILES[key], array)
    return base, learn


def test_gist_import(tmp_path):
    base, learn = _fake_gist(tmp_path)
    bundle = import_gist(tmp_path, "gist_fake", n_train=400, n_test=100, seed=3)

    assert np.array_equal(bundle.base, base)
    assert bundle.train.shape == (400, 24) and bundle.test.shape == (100, 24)
    train_rows, test_rows = sample_query_rows(len(learn), 400, 100, seed=3)
    assert not set(train_rows) & set(test_rows)
    assert np.array_equal(bundle.train, learn[train_rows])
    assert np.array_equal(bundle.test, learn[test_rows])
    assert not np.allclose(np.linalg.norm(bundle.base, axis=1), 1.0)  # left as they are

    ids, kth = exact_topk(base, bundle.test, 10)
    assert np.array_equal(bundle.gt_test, ids) and np.array_equal(bundle.kth_test, kth)
    assert bundle.meta["official_gt_check"] == {"queries": 50, "recall": 1.0}
    assert bundle.meta["sample_seed"] == 3 and bundle.meta["normalized"] is False

    bundle.save(tmp_path)
    assert np.array_equal(Bundle.load(tmp_path, "gist_fake").train, bundle.train)


def test_gist_import_drops_repeated_learn_vectors(tmp_path):
    """Every copy of a learn vector that occurs more than once is dropped before
    sampling, so no vector can land in two query sets."""
    _, learn = _fake_gist(tmp_path)
    learn[17] = learn[300] = learn[5]
    learn[41] = learn[40]
    vecs.write_vecs(tmp_path / FILES["learn"], learn)
    repeated = [5, 17, 40, 41, 300]
    assert repeated_rows(tmp_path / FILES["learn"], chunk_rows=64).tolist() == repeated
    assert repeated_rows(tmp_path / FILES["learn"]).tolist() == repeated

    # 895 distinct rows: asking for all of them uses every one, and no copy
    bundle = import_gist(tmp_path, "gist_dup", n_train=700, n_test=195, seed=1)
    assert bundle.train.shape == (700, 24) and bundle.test.shape == (195, 24)
    assert bundle.meta["learn_repeated_rows_dropped"] == 5
    train_rows, test_rows = sample_query_rows(len(learn), 700, 195, 1, np.array(repeated))
    assert not set(repeated) & (set(train_rows) | set(test_rows))
    assert np.array_equal(bundle.train, learn[train_rows])
    assert np.array_equal(bundle.test, learn[test_rows])
    half = len(bundle.test) // 2
    assert query_split_check({"train": bundle.train, "half_a": bundle.test[:half],
                              "half_b": bundle.test[half:]})["disjoint"]
    with pytest.raises(ValueError, match="896 queries from 895 distinct"):
        import_gist(tmp_path, "gist_dup", n_train=700, n_test=196)
    defaults = inspect.signature(import_gist).parameters
    assert (defaults["n_train"].default, defaults["n_test"].default) == (20_000, 5_000)


def test_gist_import_refuses_misread_files(tmp_path):
    _fake_gist(tmp_path)
    wrong = vecs.read_vecs(tmp_path / FILES["groundtruth"])[::-1]  # rows of other queries
    vecs.write_vecs(tmp_path / FILES["groundtruth"], np.ascontiguousarray(wrong))
    with pytest.raises(ValueError, match="official ground truth"):
        import_gist(tmp_path, "gist_fake", n_train=400, n_test=100)
    with pytest.raises(ValueError, match="asked for"):
        sample_query_rows(900, 800, 200)


def test_gist_config_is_the_default_hnsw_setup():
    cfg = load_config(Path(__file__).parents[1] / "configs" / "gist1m.yaml")
    assert cfg.graph_spec == ("hnsw", {"m": 16, "ef_construction": 200})
    assert cfg.cost == "distance" and cfg.budget_beam == {} and cfg.model == {}
    assert cfg.dataset == {"name": "gist1m", "source": "bundle"}
    assert cfg.k == 10 and tuple(cfg.targets) == (0.95, 0.97)
