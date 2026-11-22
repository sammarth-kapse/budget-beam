"""Task K1-a: the node file the SSD search reads, written once per experiment.

    ./.venv/bin/python -m budget_beam.ssd_nodes configs/msmarco1m_vamana_ssd.yaml

`$BUDGET_BEAM_DATA/<experiment>/nodes.bin` holds one record per node of the
`graph_from` experiment's graph, in DiskANN's record layout (float32 vector,
uint32 neighbour count, uint32 neighbour ids), padded to whole 4 KB blocks
(`disk.sectors_per_node`, the blocks the `disk` model charged per expansion).
DiskANN packs small records several to a block and adds a header block; this
file does neither, so node v's record starts at v * sectors * 4096.

The file is written with the page cache off (F_NOCACHE) from block-aligned
buffers, read back uncached and checked record by record against the graph
(vector bytes, neighbour count, ids before the row's first -1), then probed:
re-reading records must not come back at page-cache speed. It is never
overwritten. `nodes.json` beside it holds the layout, digests of the graph's
adjacency and vectors (checked whenever an experiment opens the file) and the
checks. The SSD search takes neighbour ids from these bytes; its distances come
from the vectors in RAM (bb/ssd_searcher.h).
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from . import _core
from .config import data_dir
from .index import GraphIndex
from .records import code_state
from .ssd import BLOCK, CACHED_READ_S

FILE, META = "nodes.bin", "nodes.json"
CHUNK_BYTES = 64 << 20   # written and read back in chunks of about this size
ALIGN = 16384            # buffer alignment for uncached I/O (the page size on Apple Silicon)
PROBE_READS = 2000
SPOT_CHECKS = 1000       # records also read through the search's own parser


def layout(dim: int, degree: int, block: int = BLOCK) -> dict:
    """Record size, blocks per record and the record stride, as bb::NodeLayout."""
    record = 4 * dim + 4 + 4 * degree
    sectors = -(-record // block)
    return {"dim": dim, "degree": degree, "block": block, "record_bytes": record,
            "sectors_per_node": sectors, "stride": sectors * block}


def _aligned(nbytes: int) -> np.ndarray:
    raw = np.empty(nbytes + ALIGN, np.uint8)
    start = -raw.ctypes.data % ALIGN
    return raw[start: start + nbytes]


def compacted(adj: np.ndarray) -> bool:
    """Every row holds its ids before its first -1 and none after it, so the in-RAM
    search (which stops at the first -1) and a record's count see the same list."""
    valid = adj >= 0
    return bool(np.all(valid[:, 1:] <= valid[:, :-1]))


def records(vectors: np.ndarray, adj: np.ndarray, start: int, stop: int, lay: dict,
            out: np.ndarray | None = None) -> np.ndarray:
    """Records of nodes [start, stop) as (stop - start, stride) bytes; padding is 0."""
    dim, degree, stride = lay["dim"], lay["degree"], lay["stride"]
    m = stop - start
    buf = (np.zeros(m * stride, np.uint8) if out is None else out[: m * stride])
    buf[:] = 0
    words = buf.view(np.uint32).reshape(m, stride // 4)
    rows = adj[start:stop]
    valid = rows >= 0
    words[:, :dim] = np.ascontiguousarray(vectors[start:stop], np.float32).view(np.uint32)
    words[:, dim] = valid.sum(1)
    words[:, dim + 1: dim + 1 + degree] = np.where(valid, rows, 0).astype(np.uint32)
    return buf.reshape(m, stride)


def _chunk_nodes(stride: int) -> int:
    return max(1, CHUNK_BYTES // stride)


def check_records(graph: GraphIndex, path: Path, block: int = BLOCK) -> dict:
    """Reads the whole file back uncached and compares every record with the graph.
    Returns the check (`ok`, the first mismatching nodes, bytes read)."""
    lay = layout(graph.vectors.shape[1], graph.adj.shape[1], block)
    n, stride = len(graph.adj), lay["stride"]
    size = Path(path).stat().st_size
    out = {"file_bytes": size, "expected_bytes": n * stride, "bad_nodes": [], "n_bad": 0}
    if size != n * stride:
        return {**out, "ok": False}
    step = _chunk_nodes(stride)
    for start in range(0, n, step):
        stop = min(n, start + step)
        got = _core.read_uncached(str(path), start * stride, (stop - start) * stride, block)
        want = records(graph.vectors, graph.adj, start, stop, lay)
        bad = np.flatnonzero((got.reshape(stop - start, stride) != want).any(1))
        out["n_bad"] += int(len(bad))
        out["bad_nodes"] += (start + bad[: max(0, 20 - len(out["bad_nodes"]))]).tolist()
    return {**out, "ok": out["n_bad"] == 0}


def spot_check(graph: GraphIndex, path: Path, block: int = BLOCK, n: int = SPOT_CHECKS,
               seed: int = 0) -> dict:
    """Random records read and parsed by the SSD search's own code (read_node)."""
    session = _core.SsdTimedSearch(graph.core, str(path), 1, 16, block)
    picks = np.random.default_rng(seed).choice(len(graph.adj), min(n, len(graph.adj)),
                                               replace=False)
    bad = []
    for v in picks:
        vec, ids = session.read_node(int(v))
        row = graph.adj[v]
        if (vec.tobytes() != graph.vectors[v].tobytes()
                or not np.array_equal(ids.astype(np.int64), row[row >= 0])):
            bad.append(int(v))
    return {"n": int(len(picks)), "bad_nodes": bad[:20], "ok": not bad}


class _RusageV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
        "wired_size", "resident_size", "phys_footprint", "proc_start_abstime",
        "proc_exit_abstime", "child_user_time", "child_system_time", "child_pkg_idle_wkups",
        "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime",
        "diskio_bytesread", "diskio_byteswritten")]


def device_bytes_read() -> int | None:
    """Bytes this process has read from storage devices (macOS proc_pid_rusage;
    None elsewhere). A read served by the page cache adds nothing."""
    if sys.platform != "darwin":
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        return None
    usage = _RusageV2()
    if lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(usage)) != 0:
        return None
    return int(usage.diskio_bytesread)


def cache_probe(path: Path, n_nodes: int, stride: int, n: int = PROBE_READS,
                seed: int = 1) -> dict:
    """Random records read twice, uncached, as ssd.py checks its probe file: if the
    second reads come back at page-cache speed the bypass failed. Also the bytes
    the device delivered per read (APFS reads whole 16 KB pages on Apple Silicon)."""
    picks = np.random.default_rng(seed).choice(n_nodes, min(n, n_nodes), replace=False)
    offsets = (picks.astype(np.uint64) * stride).tolist()
    first, _ = _core.timed_reads(str(path), offsets, stride)
    before = device_bytes_read()
    again, _ = _core.timed_reads(str(path), offsets, stride)
    after = device_bytes_read()
    out = {"n_reads": len(offsets), "read_bytes": stride,
           "read_ms_p50": float(np.median(first) * 1e3),
           "read_ms_mean": float(np.mean(first) * 1e3),
           "repeat_ms_p50": float(np.median(again) * 1e3),
           "cache_bypassed": bool(np.median(again) > CACHED_READ_S),
           "device_bytes_per_read": (None if before is None or after is None
                                     else (after - before) / len(offsets))}
    return out


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).data).hexdigest()


def write_nodes(graph: GraphIndex, folder: Path, block: int = BLOCK,
                source: str | None = None) -> dict:
    """Writes folder/nodes.bin and nodes.json once; refuses to overwrite either.
    Returns the meta written. A failed check deletes the partial file."""
    folder = Path(folder)
    path, meta_path = folder / FILE, folder / META
    partial = folder / (FILE + ".partial")
    for p in (path, meta_path, partial):
        if p.exists():
            raise FileExistsError(f"{p} exists; the node file is written once (delete "
                                  f"{path}, {meta_path} and {partial} to write it again)")
    if graph.max_level != 0:
        raise ValueError("the SSD search reads single-layer graphs only (max_level 0)")
    if not compacted(graph.adj):
        raise ValueError("an adjacency row holds an id after a -1")
    lay = layout(graph.vectors.shape[1], graph.adj.shape[1], block)
    n, stride = len(graph.adj), lay["stride"]
    folder.mkdir(parents=True, exist_ok=True)
    started = time.time()
    step = _chunk_nodes(stride)
    buf = _aligned(step * stride)
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        for start in range(0, n, step):
            stop = min(n, start + step)
            view = memoryview(records(graph.vectors, graph.adj, start, stop, lay,
                                      buf).reshape(-1))
            while view:
                view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    write_s = time.time() - started
    started = time.time()
    check, spot = check_records(graph, partial, block), spot_check(graph, partial, block)
    probe = cache_probe(partial, n, stride)
    check_s = time.time() - started
    if not (check["ok"] and spot["ok"] and probe["cache_bypassed"]):
        partial.unlink()
        raise RuntimeError(f"node file check failed (deleted): records {check}, spot {spot}, "
                           f"cache probe {probe}")
    if path.exists():
        raise FileExistsError(f"{path} appeared while writing; left {partial}")
    os.rename(partial, path)
    meta = {"file": str(path), "n_nodes": n, **lay, "file_bytes": n * stride,
            "graph_from": source, "graph_kind": graph.kind,
            "adj_sha256": _digest(graph.adj), "vectors_sha256": _digest(graph.vectors),
            "write_seconds": round(write_s, 1), "check_seconds": round(check_s, 1),
            "record_check": check, "spot_check": spot, "cache_probe": probe,
            "written_with": "F_NOCACHE (macOS), block-aligned buffers, fsync",
            **code_state(), "date": time.strftime("%Y-%m-%d")}
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta


@dataclass
class NodeFile:
    """An experiment's node file, checked against its graph when opened."""
    path: Path
    block: int
    meta: dict

    @classmethod
    def open(cls, folder: Path, graph: GraphIndex, config_path: str = "<config>") -> "NodeFile":
        path, meta_path = Path(folder) / FILE, Path(folder) / META
        if not path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"{path} (or {META}) is missing; write it once with "
                                    f"./.venv/bin/python -m budget_beam.ssd_nodes {config_path}")
        meta = json.loads(meta_path.read_text())
        lay = layout(graph.vectors.shape[1], graph.adj.shape[1], meta["block"])
        want = {"n_nodes": len(graph.adj), **lay, "file_bytes": len(graph.adj) * lay["stride"]}
        wrong: dict = {key: (meta.get(key), value) for key, value in want.items()
                 if meta.get(key) != value}
        if path.stat().st_size != want["file_bytes"]:
            wrong["size_on_disk"] = (path.stat().st_size, want["file_bytes"])
        for key, array in (("adj_sha256", graph.adj), ("vectors_sha256", graph.vectors)):
            if meta.get(key) != _digest(array):
                wrong[key] = "differs from the graph being searched"
        if wrong:
            raise ValueError(f"{path} does not match the graph ({wrong}); it is never "
                             "rewritten in place: delete it and write it again")
        return cls(path, int(meta["block"]), meta)

    def fields(self) -> dict:
        """What the records say about the storage (beside the run's cache probe)."""
        keep = ("n_nodes", "dim", "degree", "block", "record_bytes", "sectors_per_node",
                "stride", "file_bytes", "adj_sha256", "vectors_sha256", "git_sha", "date")
        return {"file": str(self.path), **{k: self.meta.get(k) for k in keep}}


@dataclass
class SsdGraph(GraphIndex):
    """A graph whose timed searches read every expansion's record from `nodes`
    (timing.py picks the SSD session for it); untimed searches stay in RAM."""
    nodes: NodeFile | None = None

    @classmethod
    def wrap(cls, graph: GraphIndex, nodes: NodeFile) -> "SsdGraph":
        return cls(**{f.name: getattr(graph, f.name) for f in fields(GraphIndex)},
                   nodes=nodes)


def main() -> None:
    from .experiments.setup import _load_or_make_bundle, load_config
    from .experiments.graph_source import load_source_graph
    parser = argparse.ArgumentParser(description="Write an SSD experiment's node file once")
    parser.add_argument("config", help="an experiment with storage: ssd and graph_from")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg.storage != "ssd" or not cfg.graph_from:
        raise SystemExit(f"{args.config}: the node file is for configs with storage: ssd "
                         "and graph_from")
    folder = data_dir() / cfg.name
    if (folder / FILE).exists():
        raise SystemExit(f"{folder / FILE} exists; it is written once, never overwritten")
    bundle = _load_or_make_bundle(cfg)
    graph = load_source_graph(cfg, bundle)
    print(f"writing {folder / FILE}: {len(graph.adj):,} nodes, "
          f"{layout(graph.vectors.shape[1], graph.adj.shape[1])['stride']} bytes each",
          flush=True)
    meta = write_nodes(graph, folder, BLOCK, cfg.graph_from)
    probe = meta["cache_probe"]
    print(f"wrote {meta['file']}: {meta['file_bytes']:,} bytes "
          f"({meta['file_bytes'] / 2**30:.2f} GiB), {meta['sectors_per_node']} block(s) per "
          f"node; written in {meta['write_seconds']} s, checked record by record in "
          f"{meta['check_seconds']} s (all {meta['n_nodes']:,} records equal the graph; "
          f"{meta['spot_check']['n']} also through the search's parser); uncached reads "
          f"p50 {probe['read_ms_p50']:.3f} ms, re-reads p50 {probe['repeat_ms_p50']:.3f} ms, "
          f"device bytes per read {probe['device_bytes_per_read']}")


if __name__ == "__main__":
    main()
