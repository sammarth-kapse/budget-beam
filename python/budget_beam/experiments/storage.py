"""Task K1-a: an experiment that times another experiment's graph read from an SSD file.

`storage: ssd` with `graph_from: <source>`: the source's graph, traces and
models are reused read-only (and with them the half-A knobs, which `calibrate`
derives from the traces); nothing is built, rebuilt or written in the source's
folder. Timed passes run on the SSD search (bb/ssd_searcher.h): every expansion
reads its node's record from `$BUDGET_BEAM_DATA/<experiment>/nodes.bin`,
uncached, inside the query's timed region, and takes the neighbour ids from
the bytes read. Distances still come from the vectors in RAM, the stand-in for
DiskANN's in-RAM compressed codes, so this is not a DiskANN reproduction.

When the workspace opens:
- the reused traces must equal, bit for bit, fresh in-RAM traces of the first
  queries of each split on this graph and bundle (features, top-k ids and
  distances, work, recall; list curves for the test split), as task K checks
  that a borrowed graph was built on this bundle;
- the node file must match the graph (layout, size, digests of the adjacency
  and vectors; `ssd_nodes.NodeFile`);
- random records are read twice, uncached, and the second reads must not come
  back at page-cache speed (`ssd_nodes.cache_probe`), else nothing runs.
Every record carries `storage`: the file, block, sectors per node, the
measured t_read of results/ssd/read_4k.json, this run's cache probe, the reused
files' digests and the trace check.

Counted steps would repeat the source's records exactly and are not run here;
steps that time through anything but our kernel's timed and instrumented passes
(server, per-query schedules, library references) have no SSD path.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..config import data_dir
from ..model import Models
from ..ssd import RECORD, load_read_latency
from ..ssd_nodes import NodeFile, SsdGraph, cache_probe
from ..traces import Traces, collect, list_curves
from .graph_source import check_cached_traces

KIND = "ssd"
# Steps an SSD experiment runs: those that time only through timing.time_runs and
# timing.instrumented_pass (both on the SSD search here), and disk_check (counted).
SSD_STEPS = ("pareto", "tuned_caps_timed", "timed", "disk_check")
TRACE_CHECK_QUERIES = 32
WHAT_IS_REAL = (
    "every expansion reads its node's record (vector, neighbour count, neighbour ids; "
    "whole 4 KB blocks) from an SSD file with the page cache off (F_NOCACHE), at queue "
    "depth 1, inside the query's timed region, and the neighbour ids come from the bytes "
    "read")
WHAT_IS_NOT = (
    "the walk is steered by full-precision distances from vectors in RAM, not compressed "
    "codes, so this is not a DiskANN reproduction; one SSD, one laptop; queue depth 1, no "
    "read overlap (DiskANN's beam width W issues several reads at once); no node cache")


class StorageRefused(RuntimeError):
    """An SSD experiment cannot run; nothing was written."""


def refused_steps(steps) -> list[str]:
    return [step for step in steps if step not in SSD_STEPS]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_bits(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def check_traces(graph, bundle, traces: dict, cfg, n: int = TRACE_CHECK_QUERIES) -> dict:
    """The reused traces of the first `n` queries of each split against fresh in-RAM
    traces on this graph and bundle, bit for bit (seconds excluded: wall time)."""
    out: dict = {"queries_per_split": n}
    for split in ("train", "test"):
        queries, kth = bundle.queries(split)[:n], bundle.kth(split)[:n]
        fresh = collect(graph, queries, kth, cfg.search, cfg.threads)
        saved = traces[split]
        fields = {f: _same_bits(getattr(fresh, f), getattr(saved, f)[:n])
                  for f in ("feats", "ids", "dists", "work", "recall")}
        if split == "test":
            recall, work = list_curves(graph, queries, kth, cfg.k, cfg.grid[-1], cfg.threads)
            fields["list_recall"] = _same_bits(recall, saved.list_recall[:n])
            fields["list_work"] = _same_bits(work, saved.list_work[:n])
        out[split] = fields
    out["equal"] = all(all(v.values()) for v in out.values() if isinstance(v, dict))
    return out


def reused_inputs(cfg) -> tuple[dict, Models, dict]:
    """The source's traces and models, read-only, and their paths and digests."""
    from .setup import check_cached_models, models_path  # setup imports this module
    folder = cfg.graph_folder
    paths = {split: folder / f"traces_{split}.npz" for split in ("train", "test")}
    paths["models"] = folder / models_path(cfg).name
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise StorageRefused(f"storage ssd reuses {cfg.graph_from}'s traces and models, "
                             f"never builds them: missing {missing}")
    traces = {}
    for split in ("train", "test"):
        traces[split] = Traces.load(paths[split])
        check_cached_traces(traces[split], cfg.search, paths[split])
    if traces["test"].list_recall is None:
        raise StorageRefused(f"{paths['test']} has no list curves")
    models = Models.load(paths["models"])
    check_cached_models(models, cfg.search, paths["models"])
    files = {name: {"path": str(p), "sha256": _sha256(p)} for name, p in paths.items()}
    return traces, models, files


def t_read_fields() -> dict:
    read = load_read_latency()
    return {"t_read_ms": read["t_read_ms_mean"], "t_read_ms_p50": read["t_read_ms_p50"],
            "t_read_record": str(RECORD), "t_read_date": read.get("date"),
            "t_read_git_sha": read.get("git_sha")}


def open_ssd(cfg, bundle, graph, config_path: str = "<config>"):
    """(SsdGraph, traces, models, the records' `storage` fields) of an SSD experiment."""
    if graph.max_level != 0:
        raise StorageRefused("storage ssd reads single-layer graphs only (max_level 0)")
    traces, models, files = reused_inputs(cfg)
    check = check_traces(graph, bundle, traces, cfg)
    if not check["equal"]:
        raise StorageRefused(f"the traces reused from {cfg.graph_folder} differ from fresh "
                             f"traces on this graph: {check}")
    nodes = NodeFile.open(data_dir() / cfg.name, graph, config_path)
    probe = cache_probe(nodes.path, nodes.meta["n_nodes"], nodes.meta["stride"])
    if not probe["cache_bypassed"]:
        raise StorageRefused(f"re-reads of {nodes.path} came back at page-cache speed "
                             f"({probe}); run `sudo purge` and try again")
    storage = {"kind": KIND, **nodes.fields(), **t_read_fields(), "cache_probe": probe,
               "reused_from": cfg.graph_from, "reused_files": files, "trace_check": check,
               "real": WHAT_IS_REAL, "not_real": WHAT_IS_NOT}
    print(f"storage ssd: {nodes.path} ({nodes.meta['file_bytes']:,} bytes, "
          f"{nodes.meta['sectors_per_node']} block(s) of {nodes.block} per node); uncached "
          f"reads p50 {probe['read_ms_p50']:.3f} ms, re-reads p50 "
          f"{probe['repeat_ms_p50']:.3f} ms; traces and models of {cfg.graph_from} reused "
          f"read-only (first {check['queries_per_split']} queries per split equal fresh "
          "traces bit for bit)")
    return SsdGraph.wrap(graph, nodes), traces, models, storage
