"""Will a pipeline fit in memory? An estimate before it starts, from two probes.

The DARTH pipeline holds the base vectors, its index (another copy of them) and
every training row at once: on GIST1M at efSearch 500 that was about 15
million rows, and DARTH+ (finer sampling, 19 features) or efSearch 1024 can need
more memory than a 16 GB machine has. A row that does not fit is recorded as
refused with its estimate, never dropped and never started into swap.

The probes are the row's own pipeline, with its own settings, on the first 500
and the first 1,000 training queries (our training queries are in random
order) and 100 validation and test queries; the peak resident memory of each is
measured. Their difference is the memory per training query, and

    estimate = peak(1,000) + per query x (remaining training queries
                                           + remaining validation queries)

The validation term applies to DARTH and DARTH+, whose pipeline keeps the
validation split's trace rows beside the training rows; LAET only searches its
validation split. Measured, not modelled: the struct sizes, allocator and
LightGBM's working memory are all in the probes' peaks. The estimate and, for
every pipeline that runs, its measured peak are kept in the records.
"""
from __future__ import annotations

import os
import subprocess

PROBES, PROBE_OTHER = (500, 1000), 100
HEADROOM = 3 * 2**30  # left to the system and the driver
GIB = 2**30


def physical_bytes() -> int:
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
    except (OSError, subprocess.CalledProcessError, ValueError):
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def budget(memory_gb: float | None = None) -> dict:
    total = physical_bytes()
    if memory_gb is not None:
        return {"bytes": int(memory_gb * GIB), "physical_bytes": total,
                "source": "--memory-gb"}
    return {"bytes": total - HEADROOM, "physical_bytes": total,
            "source": f"physical memory minus {HEADROOM // GIB} GiB"}


def probe_counts(counts: dict) -> list[dict]:
    """Query counts of the two probes (smaller ones on a small training set)."""
    n = counts["train"]
    train = sorted({max(min(PROBES[0], n // 4), 1), max(min(PROBES[1], n // 2), 1)})
    return [{"train": n, "half_a": min(PROBE_OTHER, counts["half_a"]),
             "half_b": min(PROBE_OTHER, counts["half_b"])} for n in train]


def estimate(method: str, probes: list[tuple[dict, object]], counts: dict,
             limit: dict) -> dict:
    """probes: [(query counts, PipelineRun)], smaller first. The row's estimated peak
    resident memory against the budget `limit`."""
    if any(run.peak_rss_bytes is None for _, run in probes):
        raise RuntimeError("a memory probe has no measured peak (rerun it)")
    (small, low), (large, high) = probes[0], probes[-1]
    span = large["train"] - small["train"]
    per_query = max(high.peak_rss_bytes - low.peak_rss_bytes, 0) / span if span else 0.0
    remaining = counts["train"] - large["train"]
    if method != "laet":
        remaining += counts["half_a"] - large["half_a"]
    peak = int(high.peak_rss_bytes + per_query * max(remaining, 0))
    out = {"estimate_bytes": peak, "budget_bytes": limit["bytes"],
           "budget_source": limit["source"], "physical_bytes": limit["physical_bytes"],
           "fits": peak <= limit["bytes"], "bytes_per_training_query": per_query,
           "probes": [{"queries": c, "peak_rss_bytes": run.peak_rss_bytes,
                       "generate": run.tagged("GENERATE"), "returncode": run.returncode}
                      for c, run in probes]}
    out["reason"] = None if out["fits"] else (
        f"needs about {peak / GIB:.1f} GiB, above the budget of {limit['bytes'] / GIB:.2f} "
        f"GiB ({limit['source']}): {per_query / 2**20:.2f} MiB per training query, measured "
        f"by their pipeline on {small['train']} and {large['train']} training queries "
        f"(peaks {low.peak_rss_bytes / GIB:.2f} and {high.peak_rss_bytes / GIB:.2f} GiB); "
        "not started")
    return out
