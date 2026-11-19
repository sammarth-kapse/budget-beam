"""Task K-cens: the `censored` step counts one_shot's censored need labels."""
import dataclasses
import json

import numpy as np
import pytest

from budget_beam import cli
from budget_beam.experiments import censored as CE
from budget_beam.experiments.setup import open_bundle_workspace
from budget_beam.model.train import needed_log2_list
from budget_beam.traces import Traces


def _traces(recall: np.ndarray) -> Traces:
    n, s = recall.shape
    return Traces(feats=np.zeros((n, s, 3), np.float32), ids=np.zeros((n, s, 2), np.int32),
                  dists=np.zeros((n, s, 2), np.float32), work=np.zeros((n, s, 2), np.uint32),
                  recall=recall.astype(np.float32))


def test_counts_queries_never_at_recall_one():
    grid = (16, 32, 64)
    recall = np.array([[0.5, 1.0, 1.0],    # perfect at 32
                       [0.9, 0.9, 0.9],    # censored
                       [1.0, 1.0, 1.0],    # perfect at 16
                       [0.2, 0.5, 0.99],   # censored
                       [0.0, 0.0, 1.0]])   # perfect at the last size
    out = CE.censored_labels(_traces(recall), grid)
    assert out == {"n_train": 5, "n_censored": 2, "share_censored": 0.4,
                   "last_list_size": 64, "censored_label": 128,
                   "train_recall_at_last_mean": pytest.approx(recall[:, -1].mean())}
    labels = 2 ** needed_log2_list(_traces(recall), list(grid))
    assert labels.tolist() == [32, 128, 16, 128, 64]


def test_step_on_the_unit_workspace(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = open_bundle_workspace(workspace.config)  # the bundle only, as the CLI opens it
    records = CE.run_censored(ws)
    path = tmp_path / "results" / "unit" / "censored" / "one_shot_label.json"
    saved = json.loads(path.read_text())
    want = CE.censored_labels(workspace.train, workspace.config.grid)
    assert {key: saved[key] for key in want} == want == {key: records[0][key] for key in want}
    assert saved["k"] == workspace.config.k and saved["n_train"] == len(workspace.train)
    assert saved["timed"] is False and saved["traces_sha256"]
    perfect = (workspace.train.recall >= 1).any(1)
    assert saved["n_censored"] == int((~perfect).sum())
    assert "censored" in cli.format_table(CE.STEP, records)


def test_refuses_without_cached_traces(workspace, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ws = open_bundle_workspace(workspace.config)
    ws.config = dataclasses.replace(workspace.config, name="unit_never_traced")
    with pytest.raises(CE.CensoredRefused, match="no cached training traces"):
        CE.run_censored(ws)
    assert not (tmp_path / "results").exists()
