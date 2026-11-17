"""Tiny end-to-end workspaces shared by the tests (built once per session).

Built on one thread, so every session gets the same graphs, traces and models:
a multi-threaded build gave a different tiny graph each session, and on some of
them one knob step jumped by more than the loosened bracket (flaky tests).
"""
import dataclasses
import os

import pytest

from budget_beam.experiments.setup import ExperimentConfig, open_workspace


@pytest.fixture(scope="session")
def data_root(tmp_path_factory):
    os.environ["BUDGET_BEAM_DATA"] = str(tmp_path_factory.mktemp("data"))
    return os.environ["BUDGET_BEAM_DATA"]


@pytest.fixture(scope="session")
def workspace(data_root):
    config = ExperimentConfig(
        name="unit",
        dataset=dict(name="synth_unit", source="synthetic", n_base=6000, n_train=1200,
                     n_test=600, dim=32),
        timing=dict(reps=2, max_queries=300), threads=1)
    return open_workspace(config)


@pytest.fixture(scope="session")
def nsg_workspace(data_root):
    # Two clusters: NSG's sparse edges strand a single-entry search between the
    # many tight clusters of synth_unit, which real text embeddings do not do.
    config = ExperimentConfig(
        name="unit_nsg",
        dataset=dict(name="synth_unit_nsg", source="synthetic", n_base=6000, n_train=1200,
                     n_test=600, dim=32, n_clusters=2),
        graph=dict(kind="nsg", r=32), timing=dict(reps=2, max_queries=300), threads=1)
    return open_workspace(config)


@pytest.fixture(scope="session")
def vamana_workspace(data_root):
    config = ExperimentConfig(
        name="unit_vamana",
        dataset=dict(name="synth_unit", source="synthetic", n_base=6000, n_train=1200,
                     n_test=600, dim=32),
        graph=dict(kind="vamana", r=64, build_l=100, alpha=1.2),
        timing=dict(reps=2, max_queries=300), threads=1)
    return open_workspace(config)


WORKSPACES = {"hnsw": "workspace", "nsg": "nsg_workspace", "vamana": "vamana_workspace"}


@pytest.fixture(params=list(WORKSPACES))
def any_workspace(request):
    """The kernel invariants must hold on every graph kind."""
    return request.getfixturevalue(WORKSPACES[request.param])


# Task K's grid rule (DECISIONS 54): k = 1 keeps the default grid, k = 100
# starts at L = 100 and keeps the default grid's sizes above 100.
K100_GRID = (100, 128, 160, 192, 256, 320, 384, 512, 640, 768, 1024)
_K_WORKSPACES = {}


def k_workspace(request, kind: str, k: int):
    """The unit workspace of `kind` at k, searching its graph (`graph_from`)."""
    source = request.getfixturevalue(WORKSPACES[kind])
    if k == source.config.k:
        return source
    if (kind, k) not in _K_WORKSPACES:
        source.references()  # as on real data, the source holds its reference files
        cfg = source.config
        config = dataclasses.replace(cfg, name=f"{cfg.name}_k{k}", k=k, graph_from=cfg.name,
                                     grid=K100_GRID if k == 100 else cfg.grid)
        _K_WORKSPACES[kind, k] = open_workspace(config)
    return _K_WORKSPACES[kind, k]


@pytest.fixture(params=[(kind, k) for k in (1, 10, 100) for kind in WORKSPACES],
                ids=lambda p: f"{p[0]}-k{p[1]}")
def any_k_workspace(request):
    """The kernel invariants must hold on every graph kind at k = 1, 10 and 100."""
    return k_workspace(request, *request.param)


# Per graph kind, targets every unit curve spans on the steep part of fixed
# ef's curve (so the every-integer-ef window stays small), and a looser
# bracket guard: on these tiny synthetic graphs one knob step can move mean
# recall by up to a point. Real runs keep the 0.3-point guard
# (tests/test_pareto.py checks that it fires).
UNIT_TARGETS = {"hnsw": (0.962,), "nsg": (0.95, 0.97), "vamana": (0.98,)}
UNIT_BRACKET = 0.01


@pytest.fixture
def unit_targets(monkeypatch):
    """Sets a workspace's targets (calibrated and curve views) to the ones its
    unit curves can bracket."""
    def apply(workspace):
        targets = UNIT_TARGETS[workspace.graph.kind]
        monkeypatch.setattr(workspace.config, "targets", targets)
        monkeypatch.setattr(workspace.config, "curve_targets", targets)
        return workspace
    return apply


def estimates_outside(value, path="") -> list[str]:
    """Every (estimate, low, high) triple in a record whose estimate lies
    outside its interval, by path. Unbounded intervals (None ends) pass."""
    if isinstance(value, dict):
        return [p for key, v in value.items() if key != "config"
                for p in estimates_outside(v, f"{path}.{key}")]
    if isinstance(value, (list, tuple)):
        if len(value) == 3 and isinstance(value[0], float) and (
                value[1] is None or isinstance(value[1], float)):
            point, lo, hi = value
            if lo is None or (hi is not None and lo <= point <= hi):
                return []
            return [f"{path}: {value}"]
        return [p for i, v in enumerate(value) for p in estimates_outside(v, f"{path}[{i}]")]
    return []
