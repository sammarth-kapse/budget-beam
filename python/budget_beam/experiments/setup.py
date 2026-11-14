"""Experiment config and the cached build steps every experiment starts from."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..calibrate import split_ab
from ..config import DEFAULT_GRID, DEFAULT_HORIZONS, SearchConfig, data_dir
from ..data import Bundle
from ..data.synthetic import make_bundle
from ..index import (FaissNsgReference, GraphIndex, HnswReference, build_hnsw, build_nsg,
                     build_vamana)
from ..model import Models, train_models
from ..policies import BudgetBeam, FixedEf, OneShot, Patience, PolicySpec, RecallTarget
from ..traces import Traces, collect

# kind -> (builder, the library's own search used as the reference row, or None)
GRAPH_KINDS = {"hnsw": (build_hnsw, HnswReference),
               "nsg": (build_nsg, FaissNsgReference),
               "vamana": (build_vamana, None)}


@dataclass
class ExperimentConfig:
    name: str
    dataset: dict                       # {"name": ..., "source": "synthetic" | "bundle", ...}
    # {"kind": "hnsw" | "nsg" | "vamana", builder parameters...}; kind defaults to hnsw.
    # Give each graph its own experiment name so caches stay apart.
    graph: dict = field(default_factory=lambda: {"m": 16, "ef_construction": 200})
    k: int = 10
    grid: tuple = DEFAULT_GRID
    horizons: tuple = DEFAULT_HORIZONS
    targets: tuple = (0.95, 0.97)
    policies: tuple = ("fixed", "one_shot", "recall_target", "patience", "budget_beam")
    backend: str = "auto"
    model: dict = field(default_factory=dict)  # GBDT overrides, e.g. n_estimators
    cost: str = "distance"                     # what the price charges: "time" or "distance"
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

    @property
    def graph_spec(self) -> tuple[str, dict]:
        """(kind, builder parameters) from the graph section."""
        params = dict(self.graph)
        kind = params.pop("kind", "hnsw")
        if kind not in GRAPH_KINDS:
            raise ValueError(f"unknown graph kind {kind!r}; choose from {sorted(GRAPH_KINDS)}")
        return kind, params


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

    def reference(self):
        """The graph library's own search over this graph, or None if the kind has none.

        A kind that has a reference must have it on disk: a missing file is an
        error, not a skipped check.
        """
        kind, _ = self.config.graph_spec
        ref_cls = GRAPH_KINDS[kind][1]
        if ref_cls is None:
            return None
        return ref_cls.load(data_dir() / self.config.name, self.bundle.base.shape[1])


def _build_graph(cfg: ExperimentConfig, vectors: np.ndarray, folder: Path) -> GraphIndex:
    """Builds the configured graph and saves it with its reference.

    The library's index (a second copy of the vectors) is dropped on return,
    so it is not held in memory while traces are collected.
    """
    kind, params = cfg.graph_spec
    builder = GRAPH_KINDS[kind][0]
    graph, reference = builder(vectors, threads=cfg.threads, return_reference=True, **params)
    graph.save(folder, "graph")
    if reference is not None:
        reference.save(folder)
    return graph


def _check_cached_graph(cfg: ExperimentConfig, graph: GraphIndex, folder: Path) -> None:
    """Refuses a cached graph built with other settings than the config asks for."""
    kind, params = cfg.graph_spec
    saved = {"kind": graph.kind, **graph.meta}
    wrong = {key: {"cached": saved.get(key), "config": value}
             for key, value in {"kind": kind, **params}.items() if saved.get(key) != value}
    if wrong:
        raise ValueError(f"{folder} holds a graph built with other settings {wrong}; "
                         "give each graph its own experiment name (e.g. msmarco1m_nsg)")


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
        _check_cached_graph(cfg, graph, folder)
    else:
        graph = _build_graph(cfg, bundle.base, folder)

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
