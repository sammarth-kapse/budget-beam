"""A graph imported read-only from another codebase's saved index (`graph_import`, task G).

`gist1m_faissgraph` searches the authors' own Faiss HNSW graph of GIST1M (the one
the `baselines` step built for DARTH and LAET), so Budget Beam's saving over plain
search can be read on their graph as well as on ours. The rule: the index file is
read, never built, rebuilt or written. It must lie outside this experiment's own
folder; it is opened read-only, and its size, modification time and graph digest
must be unchanged after the import. The converted arrays are cached under the new
experiment's name (`graph.npz`, `graph.json`, with the file's identity), and a
cache whose source file has changed since is refused, never refreshed: traces and
models built on it would no longer describe that file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import data_dir
from ..data import Bundle
from ..index import GraphIndex
from ..index.faiss_import import file_identity, read_faiss_hnsw, same_vectors, to_graph

PROBE_ROWS = 64


def source_path(cfg) -> Path:
    """The index file, relative to the data directory; refuses one inside the
    experiment's own (writable) folder."""
    path = (data_dir() / cfg.graph_import).resolve()
    own = (data_dir() / cfg.name).resolve()
    if own == path or own in path.parents:
        raise ValueError(f"graph_import: {path} lies in this experiment's own folder {own}; "
                         "an imported index must belong to another experiment")
    if not path.is_file():
        raise FileNotFoundError(f"graph_import: {path} is missing; it is never built here "
                                "(the gist1m index is made by the gist1m `baselines` step)")
    return path


def _import(path: Path, bundle: Bundle, folder: Path) -> GraphIndex:
    before = file_identity(path)
    index = read_faiss_hnsw(path)
    if (index.n, index.d) != bundle.base.shape:
        raise ValueError(f"graph_import: {path} holds {index.n} x {index.d} vectors, bundle "
                         f"{bundle.name} {bundle.base.shape[0]} x {bundle.base.shape[1]}")
    if not same_vectors(index, bundle.base):
        raise ValueError(f"graph_import: the vectors stored in {path} are not bundle "
                         f"{bundle.name}'s base vectors")
    graph = to_graph(index, bundle.base)
    del index
    if file_identity(path) != before:
        raise RuntimeError(f"graph_import: {path} changed while it was read")
    graph.meta.update(source=str(path), source_identity=before, bundle=bundle.name,
                      vectors_identical=True)
    graph.save(folder, "graph")
    print(f"graph_import: graph read from {path} (read-only), cached in {folder}")
    return graph


def load_imported_graph(cfg, bundle: Bundle) -> GraphIndex:
    """The imported graph: from this experiment's cache if its source file is
    unchanged (and a sample of the stored vectors still equals the bundle's),
    else imported now. A cache made from another file or another version of it
    is refused."""
    path, folder = source_path(cfg), data_dir() / cfg.name
    if not (folder / "graph.npz").exists():
        return _import(path, bundle, folder)
    info = json.loads((folder / "graph.json").read_text())
    if info.get("source") != str(path) or info.get("bundle") != bundle.name:
        raise ValueError(f"{folder}/graph.json was imported from {info.get('source')} for "
                         f"bundle {info.get('bundle')}; the config names {path} and "
                         f"{bundle.name}: give the experiment its own name")
    now = file_identity(path)
    if now != info.get("source_identity"):
        raise ValueError(f"graph_import: {path} changed since {folder} was imported from it "
                         f"({info.get('source_identity')} then, {now} now); its traces and "
                         "models describe the old file: give the experiment a new name")
    rows = np.random.default_rng(0).choice(len(bundle.base), PROBE_ROWS, replace=False)
    if not same_vectors(read_faiss_hnsw(path), bundle.base, np.sort(rows)):
        raise ValueError(f"graph_import: the vectors stored in {path} are not bundle "
                         f"{bundle.name}'s base vectors")
    return GraphIndex.load(folder, "graph", bundle.base)
