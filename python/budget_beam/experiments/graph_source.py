"""A graph borrowed from another experiment (`graph_from`, DECISIONS 54).

The k = 1 and k = 100 experiments must search the very graph their k = 10
experiment searched, so the effect of k is not mixed with a rebuilt graph.
Its graph and reference files are loaded read-only from that experiment's
cache folder: nothing there is built, rebuilt or written. Traces, models,
timings and records stay under the new experiment's name.

The graph files do not say which vectors they were built on, so the source's
own test traces are checked against this bundle: the distances it stored for
its last-stage results must be the distances between this bundle's test
queries and base vectors.
"""
from __future__ import annotations

import numpy as np

from ..config import SearchConfig
from ..data import Bundle
from ..index import GraphIndex
from ..traces import Traces

PROBE_QUERIES = 32


def _source_folder(cfg):
    folder = cfg.graph_folder
    if not (folder / "graph.npz").exists():
        raise FileNotFoundError(f"graph_from: {folder} has no graph.npz; run experiment "
                                f"{cfg.graph_from!r} first (it is never built from here)")
    return folder


def check_same_vectors(folder, bundle: Bundle) -> None:
    """Refuses a source whose test traces were not made on this bundle's vectors."""
    path = folder / "traces_test.npz"
    if not path.exists():
        raise FileNotFoundError(f"graph_from: {path} is missing; it is needed to check that "
                                "the source graph was built on this bundle")
    with np.load(path) as z:
        ids, dists = z["ids"][:PROBE_QUERIES, -1], z["dists"][:PROBE_QUERIES, -1]
    found = ids >= 0  # a stage that holds fewer than k results pads with -1
    if (len(ids) > len(bundle.test) or not found.any()
            or ids.max() >= len(bundle.base)):
        raise ValueError(f"graph_from: {path} does not fit bundle {bundle.name}")
    q = bundle.test[: len(ids)].astype(np.float64)
    x = bundle.base[np.where(found, ids, 0)].astype(np.float64)
    again = ((x - q[:, None, :]) ** 2).sum(-1)
    if not np.allclose(again[found], dists[found], rtol=1e-4, atol=1e-5):
        raise ValueError(f"graph_from: {path} was made on other vectors or queries than "
                         f"bundle {bundle.name}")


def load_source_graph(cfg, bundle: Bundle) -> GraphIndex:
    folder = _source_folder(cfg)
    graph = GraphIndex.load(folder, "graph", bundle.base)
    if len(graph.adj) != len(bundle.base):
        raise ValueError(f"graph_from: {folder} has {len(graph.adj)} nodes, bundle "
                         f"{bundle.name} {len(bundle.base)} vectors")
    check_same_vectors(folder, bundle)
    print(f"graph_from: graph read from {folder} (read-only)")
    return graph


def load_source_reference(cls, cfg, base: np.ndarray):
    """A reference index read from the source folder; refuses a missing one rather
    than building it there. Checks the builder settings as load_or_build does."""
    folder = _source_folder(cfg)
    if not (folder / cls.file).exists():
        raise FileNotFoundError(f"graph_from: {folder / cls.file} is missing; run a timed "
                                f"step of {cfg.graph_from!r} first (it is never built here)")
    ref = cls.load(folder, base.shape[1])
    _, params = cfg.graph_spec
    want = {"m": params.get("m", 16), "ef_construction": params.get("ef_construction", 200)}
    if ref.params != want:
        raise ValueError(f"graph_from: {folder / cls.file} was built with {ref.params}, the "
                         f"config asks for {want}")
    return ref


def check_cached_traces(traces: Traces, search: SearchConfig, path) -> None:
    """Refuses traces made at another k or on another grid than the config's."""
    k, stages = traces.ids.shape[2], traces.ids.shape[1]
    if k != search.k or stages != search.n_stages:
        raise ValueError(f"{path} holds traces at k = {k} over {stages} checkpoints; the "
                         f"config asks for k = {search.k} over {search.n_stages}: give the "
                         "experiment its own name")
