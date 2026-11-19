"""Task O: GIST1M's official queries as a holdout file (data/gist_official.py and
scripts/gist1m_official_queries.py), on synthetic .fvecs files."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from budget_beam import records
from budget_beam.data import exact_topk
from budget_beam.data import gist_official as GO
from budget_beam.data.gist import FILES
from budget_beam.data.holdout import Holdout, nearest_train_cosine
from budget_beam.data.synthetic import make_bundle
from budget_beam.data.vecs import write_vecs
from budget_beam.experiments import holdout_inputs as HI
from budget_beam.experiments.setup import load_config

REPO = Path(__file__).resolve().parents[1]
TRAIN_ROW, TEST_ROW, REPEAT, LEARN_ONLY = 3, 7, (8, 9), 11


def _raw(folder: Path, bundle, seed: int = 5, n: int = 50) -> np.ndarray:
    """The four TEXMEX files for `bundle`: one official query equal to a train query,
    one to a test query, one repeated, one equal to a learn vector outside the bundle."""
    rng = np.random.default_rng(seed)
    dim = bundle.base.shape[1]
    extra = rng.standard_normal((20, dim)).astype(np.float32)
    q = (bundle.test[:n] + 0.05 * rng.standard_normal((n, dim))).astype(np.float32)
    q[TRAIN_ROW], q[TEST_ROW] = bundle.train[5], bundle.test[2]
    q[REPEAT[1]] = q[REPEAT[0]]
    q[LEARN_ONLY] = extra[4]
    folder.mkdir(parents=True, exist_ok=True)
    write_vecs(folder / FILES["base"], bundle.base)
    write_vecs(folder / FILES["learn"], np.vstack([bundle.train, bundle.test, extra]))
    write_vecs(folder / FILES["query"], q)
    write_vecs(folder / FILES["groundtruth"], exact_topk(bundle.base, q, 20)[0])
    return q


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_base=2000, n_train=300, n_test=100, dim=16, name="synth_g")


def test_official_holdout_drops_shared_queries_and_checks_the_ground_truth(bundle, tmp_path):
    q = _raw(tmp_path, bundle)
    h = GO.official_holdout(tmp_path, bundle, "synth_g_official", {"script": "test"})
    keep = np.setdiff1d(np.arange(len(q)), [TRAIN_ROW, TEST_ROW])
    assert np.array_equal(h.extra["official_rows"], keep)
    assert np.array_equal(h.queries, q[keep])
    ids, kth = exact_topk(bundle.base, q[keep], 10)
    assert np.array_equal(h.gt, ids) and np.array_equal(h.kth, kth)
    assert np.allclose(h.nearest_train_cos, nearest_train_cosine(bundle.train, q[keep]))
    m = h.meta
    assert m["dropped"] == {"n_official": 50, "equal_to_train": 1, "equal_to_test": 1,
                            "dropped": 2, "kept": 48,
                            "official_rows_dropped": [TRAIN_ROW, TEST_ROW]}
    assert m["repeats_within_kept"]["distinct"] == 47
    assert m["kept_equal_to_a_learn_vector"] == 1
    assert m["official_gt_check"]["ids_match_share"] == 1.0
    assert m["official_gt_check"]["tie_aware_recall_of_official_ids"] == 1.0
    assert m["bundle"] == "synth_g" and m["k"] == 10 and m["script"] == "test"
    assert m["near_train"]["n"]["holdout"] == 48


def test_refuses_another_base_or_a_wrong_ground_truth(bundle, tmp_path):
    q = _raw(tmp_path, bundle)
    other = bundle.base.copy()
    other[17] += 1
    write_vecs(tmp_path / FILES["base"], other)
    with pytest.raises(ValueError, match="1 rows differ"):
        GO.official_holdout(tmp_path, bundle, "x", {})
    write_vecs(tmp_path / FILES["base"], bundle.base)
    wrong = exact_topk(bundle.base, q, 20)[0][::-1]  # each query gets another's answers
    write_vecs(tmp_path / FILES["groundtruth"], wrong)
    with pytest.raises(ValueError, match="disagrees"):
        GO.official_holdout(tmp_path, bundle, "x", {})
    (tmp_path / FILES["learn"]).unlink()
    with pytest.raises(FileNotFoundError):
        GO.official_holdout(tmp_path, bundle, "x", {})


def test_script_writes_the_file_once(bundle, tmp_path):
    bundle.save(tmp_path)
    _raw(tmp_path / "raw" / "gist", bundle)
    env = {**os.environ, "BUDGET_BEAM_DATA": str(tmp_path),
           "PYTHONPATH": str(REPO / "python")}
    cmd = [sys.executable, str(REPO / "scripts" / "gist1m_official_queries.py"),
           "--bundle", "synth_g", "--name", "synth_g_official"]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True).stdout
    assert "48 of 50 official queries" in out and "ids match on 100.00%" in out
    h = Holdout.load(tmp_path, "synth_g_official")
    assert h.meta["digest"] == h.digest() and h.meta["script"].endswith("queries.py")
    again = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert again.returncode != 0 and "written once" in again.stderr


def test_the_holdout_step_accepts_the_file(workspace, tmp_path, monkeypatch):
    """load_checked reads an official-style file of the unit bundle and copies its checks."""
    raw = tmp_path / "raw"
    _raw(raw, workspace.bundle)
    h = GO.official_holdout(raw, workspace.bundle, "unit_official", {})
    monkeypatch.setenv("BUDGET_BEAM_DATA", str(tmp_path))
    h.save(tmp_path)
    monkeypatch.setattr(workspace.config, "holdout", {"name": "unit_official"})
    got, check = HI.load_checked(workspace)
    assert got.digest() == h.digest() and check["content_check"]["disjoint"]
    meta = check["file_meta"]
    assert meta["dropped"]["dropped"] == 2 and meta["official_gt_check"]["ids_match_share"] == 1
    assert meta["recipe_check"] is None  # MS MARCO's key, absent here


def test_gist1m_config_names_the_file_outside_records():
    cfg = load_config(REPO / "configs" / "gist1m.yaml")
    assert cfg.holdout == {"name": "gist1m_official"}
    resolved = records.resolved(cfg)
    assert "holdout" not in resolved
    committed = REPO / "results" / "gist1m" / "tuned" / "caps" / "choice_0.95_one_shot.json"
    if committed.exists():
        assert json.loads(committed.read_text())["config"] == resolved
