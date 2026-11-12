"""A tiny end-to-end workspace shared by the tests (built once per session)."""
import os

import pytest

from budget_beam.experiments.setup import ExperimentConfig, open_workspace


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    os.environ["BUDGET_BEAM_DATA"] = str(tmp_path_factory.mktemp("data"))
    config = ExperimentConfig(
        name="unit",
        dataset=dict(name="synth_unit", source="synthetic", n_base=6000, n_train=1200,
                     n_test=600, dim=32),
        timing=dict(reps=1, max_queries=300), threads=2)
    return open_workspace(config)
