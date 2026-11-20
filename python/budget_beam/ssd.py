"""What one uncached 4 KB read costs on this machine's SSD (G3 tier 1).

    ./.venv/bin/python -m budget_beam.ssd          # writes results/ssd/read_4k.json

Random block reads at queue depth 1 on a fresh file in the data directory
(the SSD the indexes live on). The OS page cache is bypassed (F_NOCACHE on
macOS, O_DIRECT on Linux); otherwise the data, which fits in RAM, would be
read from memory and the number would mean nothing.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np

from . import _core
from .config import data_dir
from .records import write_record

BLOCK = 4096
RECORD = Path("results") / "ssd" / "read_4k.json"
CACHED_READ_S = 10e-6  # a page-cache hit takes a few microseconds; an SSD read far more


def write_probe_file(path: Path, size_bytes: int, seed: int = 0,
                     chunk: int = 64 << 20) -> None:
    """Random bytes, written with caching off so the reads start cold."""
    rng = np.random.default_rng(seed)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        if hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        left = size_bytes
        while left > 0:
            view = memoryview(rng.bytes(min(chunk, left)))
            while view:
                view = view[os.write(fd, view):]
            left -= min(chunk, left)
        os.fsync(fd)
    finally:
        os.close(fd)


def measure_read_latency(folder: Path, size_bytes: int = 2 << 30, n_reads: int = 20000,
                         warmup: int = 1000, n_repeat: int = 1000, seed: int = 0) -> dict:
    """Mean, p50 and p99 of uncached random 4 KB reads, and a cache check.

    Every timed read hits a distinct block. The cache check re-reads blocks
    already read: if those come back at page-cache speed, the bypass failed.
    """
    blocks = size_bytes // BLOCK
    count = min(warmup + n_reads, blocks)
    path = Path(folder) / "ssd_probe.bin"
    write_probe_file(path, blocks * BLOCK, seed)
    try:
        rng = np.random.default_rng(seed + 1)
        offsets = rng.choice(blocks, count, replace=False).astype(np.uint64) * BLOCK
        seconds, _ = _core.timed_reads(str(path), offsets.tolist(), BLOCK)
        seconds = seconds[warmup:] if count > warmup else seconds
        again = offsets[warmup: warmup + n_repeat] if count > warmup else offsets[:n_repeat]
        repeat, _ = _core.timed_reads(str(path), again.tolist(), BLOCK)
    finally:
        path.unlink(missing_ok=True)
    ms = seconds * 1e3
    return {"t_read_ms_mean": float(ms.mean()), "t_read_ms_p50": float(np.median(ms)),
            "t_read_ms_p99": float(np.percentile(ms, 99)), "n_reads": int(len(ms)),
            "repeat_ms_p50": float(np.median(repeat) * 1e3),
            "cache_bypassed": bool(np.median(repeat) > CACHED_READ_S),
            "block": BLOCK, "file_bytes": int(blocks * BLOCK),
            "method": "pread, queue depth 1, F_NOCACHE (macOS) / O_DIRECT (Linux)"}


def load_read_latency(path: Path = RECORD) -> dict:
    """The measured read cost; refuses a missing record or one read from cache."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; measure it first: ./.venv/bin/python -m budget_beam.ssd")
    record = json.loads(Path(path).read_text())
    if not record.get("cache_bypassed"):
        raise ValueError(f"{path} was not measured with the page cache bypassed")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure uncached random 4 KB SSD reads")
    parser.add_argument("--size-gb", type=float, default=2.0, help="probe file size")
    parser.add_argument("--reads", type=int, default=20000)
    args = parser.parse_args()
    folder = data_dir()
    folder.mkdir(parents=True, exist_ok=True)
    result = measure_read_latency(folder, int(args.size_gb * (1 << 30)), args.reads)
    print(result)
    if not result["cache_bypassed"]:
        raise SystemExit("re-reads came from the page cache; no record written")
    write_record(RECORD.parent, RECORD.stem, kind="ssd_read",
                 config={"size_gb": args.size_gb, "reads": args.reads}, **result)
    print(f"wrote {RECORD}")


if __name__ == "__main__":
    main()
