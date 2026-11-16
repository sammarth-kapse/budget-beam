"""Runs `bb_official_driver`: the authors' searches, counted and timed.

One process per call loads their index once, makes one untimed counting pass
per run (every distance, through a wrapped storage) and then `reps` timed
passes, single thread, the runs visited in a rotated order as in our timing.
Counting-only calls (`reps = 0`) place the plain HNSW ladder.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.vecs import read_vecs


@dataclass(frozen=True)
class DriverRun:
    name: str
    mode: str            # baseline | faiss | darth | darth_plus | laet
    ef: int
    knobs: tuple = ()    # darth, darth_plus: (target, ipi, mpi, model);
                         # laet: (threshold, multiplier, model)

    def line(self) -> str:
        return " ".join(str(v) for v in (self.name, self.mode, self.ef, *self.knobs))


@dataclass
class DriverResult:
    ids: np.ndarray            # (n, k) int32, from the counting pass
    ndist: np.ndarray          # (n,) every distance computed, including the descent
    layer0_ndist: int          # the Faiss fork's own counter (HNSWStats::ndis), whole pass
    pass_seconds: np.ndarray   # (reps,) wall time of each timed pass over all queries
    ids_match: bool            # every timed pass returned the counting pass's ids
    features_seconds: float = 0.0  # darth_plus: its query-vector features, all queries


def run_driver(binary: Path, index: Path, queries: Path, gt: Path, k: int,
               runs: list[DriverRun], out: Path, reps: int, warmup: int = 50
               ) -> dict[str, DriverResult]:
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError("driver run names must be unique")
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.txt").write_text("".join(r.line() + "\n" for r in runs))
    cmd = [str(binary), "--index", str(index), "--queries", str(queries), "--gt", str(gt),
           "--k", str(k), "--runs", str(out / "runs.txt"), "--out", str(out),
           "--reps", str(reps), "--warmup", str(warmup)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    (out / "driver.log").write_text(done.stdout + done.stderr)
    if done.returncode != 0:
        raise RuntimeError(f"bb_official_driver failed: {done.stderr.strip()} "
                           f"(log: {out / 'driver.log'})")
    summary = json.loads((out / "summary.json").read_text())
    if summary["threads"] != 1:
        raise RuntimeError("the driver must search on one thread")
    results = {}
    for entry in summary["runs"]:
        name = entry["name"]
        results[name] = DriverResult(
            ids=read_vecs(out / f"{name}.ids.ivecs"),
            ndist=read_vecs(out / f"{name}.ndist.ivecs")[:, 0].astype(np.int64),
            layer0_ndist=int(entry["layer0_ndist"]),
            pass_seconds=np.asarray(entry["pass_seconds"], np.float64),
            ids_match=bool(entry["ids_match_counting_pass"]),
            features_seconds=float(entry.get("query_features_seconds", 0.0)))
    return results
