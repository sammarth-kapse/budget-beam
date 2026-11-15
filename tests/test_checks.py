"""Training, calibration and reporting queries must be disjoint by content."""
import numpy as np
import pytest

from budget_beam.calibrate import split_ab
from budget_beam.data import Bundle
from budget_beam.data.checks import LeakError, query_split_check
from budget_beam.experiments.setup import ExperimentConfig, open_workspace


def test_split_check_compares_vectors_not_row_numbers():
    rng = np.random.default_rng(0)
    train, a, b = (rng.standard_normal((n, 8)).astype(np.float32) for n in (30, 10, 10))
    check = query_split_check({"train": train, "half_a": a, "half_b": b})
    assert check["disjoint"] and check["rows"] == {"train": 30, "half_a": 10, "half_b": 10}
    b[3] = train[7]   # the same query vector under another row number
    a[0] = a[1] = b[5]
    check = query_split_check({"train": train, "half_a": a, "half_b": b})
    assert not check["disjoint"]
    assert check["shared_rows"] == {"train_vs_half_a": 0, "train_vs_half_b": 1,
                                    "half_a_vs_half_b": 2}


def test_unit_workspace_records_a_disjoint_split(workspace):
    check = workspace.split_check
    assert check["disjoint"] and check["rows"]["half_a"] == len(workspace.half_a)


def test_a_leaking_bundle_is_refused_at_load(data_root, tmp_path):
    rng = np.random.default_rng(1)
    base = rng.standard_normal((500, 8)).astype(np.float32)
    train = rng.standard_normal((40, 8)).astype(np.float32)
    test = rng.standard_normal((20, 8)).astype(np.float32)
    _, half_b = split_ab(len(test))
    test[half_b[0]] = train[3]  # a reporting query that the model was trained on
    Bundle.from_vectors("leaky", base, train, test).save(tmp_path)
    import os
    os.environ["BUDGET_BEAM_DATA"] = str(tmp_path)
    try:
        cfg = ExperimentConfig(name="leaky", dataset={"name": "leaky", "source": "bundle"})
        with pytest.raises(LeakError, match="train_vs_half_b"):
            open_workspace(cfg)
    finally:
        os.environ["BUDGET_BEAM_DATA"] = data_root
    assert not (tmp_path / "leaky" / "graph.npz").exists()  # refused before any build
