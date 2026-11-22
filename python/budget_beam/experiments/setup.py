"""Experiment config and the cached build steps every experiment starts from."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from ..calibrate import split_ab
from ..config import DEFAULT_GRID, DEFAULT_HORIZONS, SearchConfig, data_dir
from ..data import Bundle
from ..data.checks import query_split_check, require_disjoint
from ..data.synthetic import make_bundle
from ..data.truth import at_k, require_k
from ..index import (FaissHnswReference, FaissNsgReference, GraphIndex, HnswReference,
                     build_hnsw, build_nsg, build_vamana)
from ..model import Models, train_models
from ..policies import (BudgetBeam, FixedEf, OneShot, OneShotStaged, Patience, PolicySpec,
                        RecallTarget)
from ..records import write_record
from ..timing import DEFAULT_REPS
from ..traces import Traces, collect, list_curves
from .graph_import import load_imported_graph
from .graph_source import check_cached_traces, load_source_graph, load_source_reference
from .storage import open_ssd


def _never_built(*args, **kwargs):
    raise RuntimeError("a faiss_hnsw graph is imported (graph_import), never built")

# kind -> (builder, the libraries' own searches used as reference rows). The
# first reference is the graph builder's own index, saved with the graph; any
# other is built from the vectors when first needed.
GRAPH_KINDS = {"hnsw": (build_hnsw, (HnswReference, FaissHnswReference)),
               "nsg": (build_nsg, (FaissNsgReference,)),
               "vamana": (build_vamana, ()),
               # Another codebase's saved Faiss HNSW index, read with graph_import (task G).
               "faiss_hnsw": (_never_built, ())}

DEFAULT_TIMING = {"reps": DEFAULT_REPS, "max_queries": 2500}
# Targets of the equal-recall views (pareto, disk); the calibrated views use `targets`.
CURVE_TARGETS = (0.90, 0.92, 0.95, 0.97, 0.98, 0.99)
# workers: use (performance cores - 1); one core drives the arrivals.
DEFAULT_LOAD = {"workers": 4, "levels": [0.5, 0.8, 0.95, 1.2, 1.5, 1.8], "seconds": 15,
                "seeds": 3, "target": 0.97, "load_gain": 0.0}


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
    curve_targets: tuple = CURVE_TARGETS
    policies: tuple = ("fixed", "one_shot", "one_shot_staged", "recall_target", "patience",
                       "budget_beam")
    backend: str = "auto"
    model: dict = field(default_factory=dict)  # GBDT overrides, e.g. n_estimators
    cost: str = "distance"                     # what the price charges: "time" or "distance"
    budget_beam: dict = field(default_factory=dict)  # e.g. {max_list: 256}
    threads: int = 0
    timing: dict = field(default_factory=dict)  # merged over DEFAULT_TIMING
    load: dict = field(default_factory=dict)    # merged over DEFAULT_LOAD
    # Reference rows to time, by name; None = every one the graph kind has.
    references: tuple | None = None
    # Another experiment whose graph and reference files are loaded read-only
    # (DECISIONS 54); traces, models and records stay under this name. Left out
    # of records while unset, so the records of every other config are unchanged.
    graph_from: str | None = field(default=None, metadata={"omit_if_none": True})
    # A saved Faiss IndexHNSWFlat file, relative to the data directory, whose graph
    # is imported read-only (graph kind faiss_hnsw, task G); left out of records
    # while unset, like graph_from.
    graph_import: str | None = field(default=None, metadata={"omit_if_none": True})
    # The holdout query file the `holdout` step reads ({name: <file in the data
    # directory>}, DECISIONS 66). No other step reads it, so it is never written
    # into records' config (committed records keep comparing equal); the holdout
    # records name the file and its digest themselves.
    holdout: dict | None = field(default=None, metadata={"omit_from_config": True})
    # "ssd": timed passes read every expansion's node record from an SSD file
    # (task K1-a, experiments/storage.py); needs graph_from, whose traces and models
    # are reused read-only. Left out of records while unset, like graph_from.
    storage: str | None = field(default=None, metadata={"omit_if_none": True})

    def __post_init__(self):
        self.timing = {**DEFAULT_TIMING, **self.timing}
        self.load = {**DEFAULT_LOAD, **self.load}
        self.search  # refuses a k outside 1..MAX_K or a grid starting below k
        if self.graph_from == self.name:
            raise ValueError(f"graph_from names the experiment itself ({self.name})")
        imported = self.graph_spec[0] == "faiss_hnsw"
        if imported != (self.graph_import is not None):
            raise ValueError("graph kind faiss_hnsw and graph_import go together: the graph "
                             "is read from that file and never built")
        if self.graph_import and self.graph_from:
            raise ValueError("graph_import and graph_from both name a graph; give one")
        if self.storage not in (None, "ssd"):
            raise ValueError(f"storage is ssd or unset, got {self.storage!r}")
        if self.storage == "ssd" and not self.graph_from:
            raise ValueError("storage: ssd searches another experiment's graph; give graph_from")
        if self.holdout is not None and (set(self.holdout) != {"name"} or
                                         not isinstance(self.holdout["name"], str)):
            raise ValueError(f"holdout takes {{name: <holdout file>}}, got {self.holdout}")

    @property
    def search(self) -> SearchConfig:
        return SearchConfig(self.k, tuple(self.grid), tuple(self.horizons))

    @property
    def results_dir(self) -> Path:
        return Path("results") / self.name

    @property
    def graph_folder(self) -> Path:
        """Where the graph and reference files live; never written when graph_from is set."""
        return data_dir() / (self.graph_from or self.name)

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
    split_check: dict = field(default_factory=dict)  # train / A / B disjoint by content
    _references: list | None = field(default=None, repr=False)
    storage: dict | None = None  # storage: ssd only (experiments/storage.py), in every record

    def specs(self) -> dict[str, PolicySpec]:
        s, m = self.config.search, self.models
        available = {"fixed": FixedEf(s), "one_shot": OneShot(s, m),
                     "one_shot_staged": OneShotStaged(s, m),
                     "recall_target": RecallTarget(s, m), "patience": Patience(s),
                     "budget_beam": BudgetBeam(s, m, **self.config.budget_beam)}
        return {name: available[name] for name in self.config.policies}

    def references(self) -> list:
        """The graph libraries' own searches for this graph kind (loaded once).

        The builder's own index must be on disk: a missing file is an error,
        not a skipped check. Faiss HNSW is built from the vectors if missing.
        """
        if self._references is None:
            kind, params = self.config.graph_spec
            wanted = self.config.references
            folder = self.config.graph_folder
            refs = []
            for cls in GRAPH_KINDS[kind][1]:
                if wanted is not None and cls.name not in wanted:
                    continue
                if cls is FaissHnswReference and self.config.graph_from:
                    refs.append(load_source_reference(cls, self.config, self.bundle.base))
                elif cls is FaissHnswReference:
                    refs.append(cls.load_or_build(folder, self.bundle.base,
                                                  params.get("m", 16),
                                                  params.get("ef_construction", 200),
                                                  self.config.threads))
                else:
                    refs.append(cls.load(folder, self.bundle.base.shape[1]))
            self._references = refs
        return self._references

    def __post_init__(self):
        require_k(self.bundle, self.config.k)

    def record(self, folder: Path, name: str, **fields) -> Path:
        """Writes a result record with this run's resolved config and data checks."""
        if self.storage is not None:
            fields = {"storage": self.storage, **fields}
        return write_record(folder, name, config=self.config, query_split=self.split_check,
                            **fields)


@dataclass
class BundleWorkspace:
    """The bundle and its checked halves only, for steps that run other codebases
    (`baselines`): no graph, traces or models are built or loaded."""
    config: ExperimentConfig
    bundle: Bundle | None
    half_a: np.ndarray
    half_b: np.ndarray
    split_check: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.bundle is not None:
            require_k(self.bundle, self.config.k)

    def release_bundle(self) -> None:
        """Drops the vectors once exported, so other processes can use the memory."""
        self.bundle = None

    def record(self, folder: Path, name: str, **fields) -> Path:
        return write_record(folder, name, config=self.config, query_split=self.split_check,
                            **fields)


def open_bundle_workspace(cfg: ExperimentConfig) -> BundleWorkspace:
    bundle = _load_or_make_bundle(cfg)
    half_a, half_b = split_ab(len(bundle.test))
    return BundleWorkspace(cfg, bundle, half_a, half_b, _check_split(bundle, half_a, half_b))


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
    """The dataset bundle with exact ground truth at the config's k."""
    ds = dict(cfg.dataset)
    name, source = ds.pop("name"), ds.pop("source")
    if (data_dir() / f"{name}.npz").exists():
        bundle = Bundle.load(data_dir(), name)
    elif source != "synthetic":
        raise FileNotFoundError(
            f"dataset bundle {name!r} not found in {data_dir()}; see docs/DATA.md")
    else:
        bundle = make_bundle(name=name, **ds)
        bundle.save(data_dir())
    return at_k(bundle, cfg.k)


def _check_split(bundle: Bundle, half_a: np.ndarray, half_b: np.ndarray) -> dict:
    """Train, half A and half B must share no query vector; refuses the bundle if they do."""
    check = query_split_check({"train": bundle.train, "half_a": bundle.test[half_a],
                               "half_b": bundle.test[half_b]})
    rows = check["rows"]
    print(f"{bundle.name}: train / half A / half B queries "
          f"({rows['train']} / {rows['half_a']} / {rows['half_b']}) are "
          f"{'disjoint' if check['disjoint'] else 'NOT disjoint'} by content")
    require_disjoint(check, bundle.name)
    return check


def check_cached_models(models: Models, search: SearchConfig, path) -> None:
    """Refuses cached models whose work multipliers are for other horizons: the
    file's name does not hold the horizons, so a config that changes them would
    otherwise reuse a gain model fitted for others."""
    cols = models.work_mult.shape[1] if models.work_mult.ndim == 2 else None
    if cols != len(search.horizons):
        raise ValueError(f"{path} has work multipliers of shape {models.work_mult.shape}; the "
                         f"config has {len(search.horizons)} horizons {search.horizons}: give "
                         "the experiment its own name")


def models_path(cfg: ExperimentConfig) -> Path:
    """The cached models of this config (cost and GBDT overrides name the file)."""
    tag = "_".join([cfg.cost] + [f"{key}{value}" for key, value in sorted(cfg.model.items())])
    return data_dir() / cfg.name / f"models_{tag}.npz"


def open_workspace(cfg: ExperimentConfig) -> Workspace:
    """Builds whatever is missing (graph, traces, models) and caches it on disk."""
    folder = data_dir() / cfg.name
    bundle = _load_or_make_bundle(cfg)
    half_a, half_b = split_ab(len(bundle.test))
    split_check = _check_split(bundle, half_a, half_b)

    if cfg.graph_from:
        graph = load_source_graph(cfg, bundle)
        _check_cached_graph(cfg, graph, cfg.graph_folder)
    elif cfg.graph_import:
        graph = load_imported_graph(cfg, bundle)
        _check_cached_graph(cfg, graph, folder)
    elif (folder / "graph.npz").exists():
        graph = GraphIndex.load(folder, "graph", bundle.base)
        _check_cached_graph(cfg, graph, folder)
    else:
        graph = _build_graph(cfg, bundle.base, folder)

    if cfg.storage == "ssd":  # the source's traces and models, read-only (task K1-a)
        graph, traces, models, storage = open_ssd(cfg, bundle, graph)
        return Workspace(cfg, bundle, graph, traces["train"], traces["test"], models, half_a,
                         half_b, split_check, storage=storage)

    traces = {}
    for split in ("train", "test"):
        path = folder / f"traces_{split}.npz"
        if path.exists():
            traces[split] = Traces.load(path)
            check_cached_traces(traces[split], cfg.search, path)
        else:
            traces[split] = collect(graph, bundle.queries(split), bundle.kth(split),
                                    cfg.search, cfg.threads, with_lists=split == "test")
            traces[split].save(path)
    test = traces["test"]
    if test.list_recall is None or test.list_recall.shape[1] != cfg.grid[-1] + 1:
        # Older caches lack list curves; they come from one search per query.
        test.list_recall, test.list_work = list_curves(
            graph, bundle.test, bundle.kth_test, cfg.k, cfg.grid[-1], cfg.threads)
        test.save(folder / "traces_test.npz")

    model_path = models_path(cfg)
    if model_path.exists():
        models = Models.load(model_path)
        check_cached_models(models, cfg.search, model_path)
    else:
        models = train_models(traces["train"], cfg.search, cfg.backend, cfg.cost, **cfg.model)
        models.save(model_path)

    return Workspace(cfg, bundle, graph, traces["train"], test, models, half_a, half_b,
                     split_check)
