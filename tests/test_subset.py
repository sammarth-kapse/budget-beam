"""Task E3: corpus-size subsets are nested, keep the queries and get exact ground truth."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from budget_beam.calibrate import split_ab
from budget_beam.data import Bundle, exact_topk
from budget_beam.data.checks import query_split_check
from budget_beam.data.subset import rows_digest, subset_bundle, subset_rows
from budget_beam.data.synthetic import make_bundle

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source():
    return make_bundle(n_base=3000, n_train=300, n_test=200, dim=16, name="synth_src")


def test_subsets_are_nested_and_not_a_prefix(source):
    small, large = (subset_bundle(source, n, f"s{n}") for n in (750, 1500))
    rows_small, rows_large = subset_rows(3000, 750), subset_rows(3000, 1500)
    assert np.array_equal(rows_large[:750], rows_small)
    assert np.array_equal(large.base[:750], small.base)
    assert np.array_equal(small.base, source.base[rows_small])
    assert not np.array_equal(rows_small, np.arange(750))
    assert len(np.unique(rows_large)) == 1500
    assert small.meta["subset_rows_digest"] == rows_digest(rows_small)
    assert small.meta["subset_n"] == 750 and small.meta["subset_seed"] == 0
    assert small.meta["subset_of"] == "synth_src"
    other = subset_bundle(source, 750, "s750b", seed=1)
    assert other.meta["subset_rows_digest"] != small.meta["subset_rows_digest"]


def test_subset_keeps_the_queries_and_recomputes_exact_ground_truth(source):
    sub = subset_bundle(source, 1000, "s1000")
    assert np.array_equal(sub.train, source.train) and np.array_equal(sub.test, source.test)
    for split in ("train", "test"):
        ids, kth = exact_topk(sub.base, sub.queries(split), 10)
        assert np.array_equal(getattr(sub, f"gt_{split}"), ids)
        assert np.array_equal(sub.kth(split), kth)
    # the subset's answers are its own rows, not the source's
    assert not np.array_equal(sub.gt_test, source.gt_test)
    half_a, half_b = split_ab(len(sub.test))
    check = query_split_check({"train": sub.train, "half_a": sub.test[half_a],
                               "half_b": sub.test[half_b]})
    assert check["disjoint"]


def test_subset_rows_refuse_bad_sizes():
    with pytest.raises(ValueError):
        subset_rows(100, 101)
    with pytest.raises(ValueError):
        subset_rows(100, 0)


def test_script_writes_once_and_refuses_to_overwrite(source, tmp_path):
    source.save(tmp_path)
    env = {**os.environ, "BUDGET_BEAM_DATA": str(tmp_path),
           "PYTHONPATH": str(REPO / "python")}
    cmd = [sys.executable, str(REPO / "scripts" / "subset_bundle.py"), "synth_src", "500",
           "--name", "synth_sub"]
    first = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    written = Bundle.load(tmp_path, "synth_sub")
    assert np.array_equal(written.base, source.base[subset_rows(3000, 500)])
    before = (tmp_path / "synth_sub.npz").stat().st_mtime_ns
    again = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert again.returncode != 0 and "refusing to overwrite" in again.stderr
    assert (tmp_path / "synth_sub.npz").stat().st_mtime_ns == before
