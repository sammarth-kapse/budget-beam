"""A tiny synthetic experiment and its demo export, built once per session."""
import os

import pytest
import yaml

from budget_beam.experiments.setup import ExperimentConfig, open_workspace

from demo.export import build

CONFIG = dict(name="demo_unit",
              dataset=dict(name="synth_demo_unit", source="synthetic", n_base=6000,
                           n_train=1200, n_test=600, dim=32),
              timing=dict(reps=2, max_queries=300), threads=1)


@pytest.fixture(scope="session")
def demo_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo_data")
    os.environ["BUDGET_BEAM_DATA"] = str(root)
    return root


@pytest.fixture(scope="session")
def demo_ws(demo_data):
    return open_workspace(ExperimentConfig(**CONFIG))


@pytest.fixture(scope="session")
def demo_doc(demo_ws):
    return build(demo_ws.config, progress=lambda text: None)


@pytest.fixture(scope="session")
def config_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("demo_config") / "demo_unit.yaml"
    path.write_text(yaml.safe_dump(CONFIG))
    return path
