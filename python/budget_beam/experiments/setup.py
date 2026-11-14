"""Experiment config and the cached build steps every experiment starts from."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .. import _core
from ..calibrate import split_ab
from ..config import DEFAULT_GRID, DEFAULT_HORIZONS, SearchConfig, data_dir
from ..data import Bundle
from ..data.synthetic import make_bundle
from ..index import GraphIndex, build_hnsw
from ..model import Models, train_models
from ..policies import BudgetBeam, FixedEf, OneShot, Patience, PolicySpec, RecallTarget
from ..traces import Traces, collect


@dataclass
class ExperimentConfig:
    name: str
    dataset: dict                       # {"name": ..., "source": "synthetic" | "bundle", ...}
    graph: dict = field(default_factory=lambda: {"m": 16, "ef_construction": 200})
    k: int = 10
    grid: tuple = DEFAULT_GRID
    horizons: tuple = DEFAULT_HORIZONS
    targets: tuple = (0.95, 0.97)
    policies: tuple = ("fixed", "one_shot", "recall_target", "patience", "budget_beam")
    backend: str = "auto"
    model: dict = field(default_factory=dict)  # GBDT overrides, e.g. n_estimators
    cost: str = "time"                         # what the price charges: "time" or "distance"
    budget_beam: dict = field(default_factory=dict)  # e.g. {max_list: 256}
    threads: int = 0
    timing: dict = field(default_factory=lambda: {"reps": 3, "max_queries": 2500})
    # workers: use (performance cores - 1); one core drives the arrivals.
    load: dict = field(default_factory=lambda: {
        "workers": 4, "levels": [0.5, 0.8, 0.95, 1.2, 1.5, 1.8], "seconds": 15,
        "seeds": 3, "target": 0.97, "load_gain": 0.0})

    @property
    def search(self) -> SearchConfig:
        return SearchConfig(self.k, tuple(self.grid), tuple(self.horizons))

    @property
    def results_dir(self) -> Path:
        return Path("results") / self.name


def load_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig(**yaml.safe_load(Path(path).read_text()))


@dataclass
class Workspace:
    """Everything an experiment needs, loaded or built once."""
    config: ExperimentConfig
    bundle: Bundle
    graph: GraphIndex
    train: Traces
    test: Traces
    models: Models
    half_a: np.ndarray   # test-query indices used for calibration
    half_b: np.ndarray   # test-query indices used for reporting

    def specs(self) -> dict[str, PolicySpec]:
        s, m = self.config.search, self.models
        available = {"fixed": FixedEf(s), "one_shot": OneShot(s, m),
                     "recall_target": RecallTarget(s, m), "patience": Patience(s),
                     "budget_beam": BudgetBeam(s, m, **self.config.budget_beam)}
        return {name: available[name] for name in self.config.policies}

    def hnsw_reference(self):
        """hnswlib's own index over the same graph, for the reference baseline."""
        return _core.HnswIndex.load(self.bundle.base.shape[1], str(_hnsw_path(self.config)))


def _hnsw_path(cfg: ExperimentConfig) -> Path:
    return data_dir() / cfg.name / "hnswlib.bin"


def _load_or_make_bundle(cfg: ExperimentConfig) -> Bundle:
    ds = dict(cfg.dataset)
    name, source = ds.pop("name"), ds.pop("source")
    if (data_dir() / f"{name}.npz").exists():
        return Bundle.load(data_dir(), name)
    if source != "synthetic":
        raise FileNotFoundError(
            f"dataset bundle {name!r} not found in {data_dir()}; see docs/DATA.md")
    bundle = make_bundle(name=name, **ds)
    bundle.save(data_dir())
    return bundle


def open_workspace(cfg: ExperimentConfig) -> Workspace:
    """Builds whatever is missing (graph, traces, models) and caches it on disk."""
    folder = data_dir() / cfg.name
    bundle = _load_or_make_bundle(cfg)

    if (folder / "graph.npz").exists():
        graph = GraphIndex.load(folder, "graph", bundle.base)
    else:
        graph, reference = build_hnsw(bundle.base, threads=cfg.threads,
                                      return_reference=True, **cfg.graph)
        graph.save(folder, "graph")
        reference.save(str(_hnsw_path(cfg)))

    traces = {}
    for split in ("train", "test"):
        path = folder / f"traces_{split}.npz"
        if path.exists():
            traces[split] = Traces.load(path)
        else:
            traces[split] = collect(graph, bundle.queries(split), bundle.kth(split),
                                    cfg.search, cfg.threads,
                                    fixed_curves=split == "test")
            traces[split].save(path)

    tag = "_".join([cfg.cost] + [f"{key}{value}" for key, value in sorted(cfg.model.items())])
    model_path = folder / f"models_{tag}.npz"
    if model_path.exists():
        models = Models.load(model_path)
    else:
        models = train_models(traces["train"], cfg.search, cfg.backend, cfg.cost, **cfg.model)
        models.save(model_path)

    half_a, half_b = split_ab(len(traces["test"]))
    return Workspace(cfg, bundle, graph, traces["train"], traces["test"], models,
                     half_a, half_b)
