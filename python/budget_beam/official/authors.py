"""The authors' pipelines: their data layout, their settings, their output.

`darth_pipeline` (method `darth`, SIGMOD 2026) and `laet_pipeline` (the
repository's LAET) build the HNSW index, train on our training queries, use
half A as their validation split (LAET tunes its multiplier there; DARTH only
reports model errors on it) and search half B, writing the ids they return.
The settings below are passed explicitly, each with where it comes from.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

# Their VectorDataLoader maps dataset names to fixed file names. Both of our
# datasets use the GIST1M slot: the name only selects paths (nothing checks
# dimension or size), so our files go under the names it expects.
SLOT = "GIST1M"
LAYOUT = {"base": "base.1M.fvecs", "train": "learn.100K.fvecs",
          "half_a": "validation.1K.fvecs", "half_b": "query.1K.fvecs",
          "gt_train": "learn.groundtruth.100K.k1000.ivecs",
          "gt_half_a": "validation.groundtruth.1K.k1000.ivecs",
          "gt_half_b": "query.groundtruth.1K.k1000.ivecs"}

INDEX = {"M": 16, "efConstruction": 200}
INDEX_SOURCE = "task B1 (docs/PLAN.md), same as our HNSW; the authors' scripts use M 32, efC 500"
# (value, source). Paths in the DARTH repository at the pinned commit.
DARTH_SETTINGS = {
    "method": ("darth", "experiments/run_darth.sh METHOD default; darth-plus (README default) "
                        "is the later DARTH+ paper"),
    "efSearch": (500, "experiments/run_darth.sh EF_SEARCH; darth_pipeline default"),
    "n-estimators": (100, "darth_pipeline default"),
    "learning-rate": (0.1, "darth_pipeline default"),
    "num-leaves": (31, "darth_pipeline default"),
    "min-child-samples": (20, "darth_pipeline default"),
    "seed": (42, "darth_pipeline default"),
    "logging-interval": (10, "darth_pipeline default (classic DARTH trace sampling)"),
    "ipi-divisor": (2, "darth_pipeline default for HNSW"),
    "mpi-divisor": (10, "darth_pipeline default for HNSW"),
}
LAET_SETTINGS = {
    "efSearch": (500, "experiments/run_native_competitor.sh EF_SEARCH; laet_pipeline default"),
    "fixed-amount-of-search": (100, "experiments/run_native_competitor.sh "
                                    "FIXED_AMOUNT_OF_SEARCH; laet_pipeline default"),
    "tuning-metric": ("recall", "laet_pipeline default (mean recall on the validation split)"),
    "n-estimators": (100, "laet_pipeline default"),
    "learning-rate": (0.1, "laet_pipeline default"),
    "num-leaves": (31, "laet_pipeline default"),
    "min-child-samples": (20, "laet_pipeline default"),
    "seed": (42, "laet_pipeline default"),
    "logging-interval": (10, "laet_pipeline default"),
}
BINARIES = {"darth": "darth_pipeline", "laet": "laet_pipeline"}
SETTINGS = {"darth": DARTH_SETTINGS, "laet": LAET_SETTINGS}
MODEL_SUFFIX = {"darth": ".regression.txt", "laet": ".laet.txt"}


def make_layout(folder: Path, paths: dict[str, Path]) -> Path:
    """Links our exported files under the names the authors' loader opens."""
    slot = Path(folder) / SLOT
    slot.mkdir(parents=True, exist_ok=True)
    for key, name in LAYOUT.items():
        link, source = slot / name, Path(paths[key]).resolve()
        if link.is_symlink() and link.resolve() == source:
            continue
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(source)
    return Path(folder)


def target_text(target: float) -> str:
    """How the pipelines print a target (C++ setprecision(12))."""
    return f"{target:.12g}"


def pipeline_args(method: str, layout: Path, index: Path, out: Path, targets, counts: dict,
                  k: int, threads: int) -> list[str]:
    args = {"dataset": SLOT, "dataset-dir-prefix": str(layout), "index": "hnsw", "k": k,
            "target-recalls": ",".join(target_text(t) for t in targets),
            "training-query-num": counts["train"], "validation-query-num": counts["half_a"],
            "query-num": counts["half_b"], "threads": threads, "training-threads": threads,
            "index-filepath": str(index), "save-models": str(out / method),
            "results": str(out / method), **INDEX,
            **{key: value for key, (value, _) in SETTINGS[method].items()}}
    flat = [item for key, value in args.items() for item in (f"--{key}", str(value))]
    return flat + ["--evaluate"]


@dataclass
class PipelineRun:
    lines: list[tuple[str, dict]]   # (TAG, {key: text}) for every "TAG k=v ..." line
    failures: dict[float, str]      # target -> the pipeline's message
    returncode: int
    reused: bool
    seconds: float | None
    args: list[str]

    def tagged(self, tag: str) -> list[dict]:
        return [fields for t, fields in self.lines if t == tag]


_FIELD = re.compile(r"(\S+?)=(\S+)")
_FAILURE = re.compile(r"^Target (\S+): (.*)$")


def parse_output(text: str) -> tuple[list[tuple[str, dict]], dict[float, str]]:
    """Every `TAG key=value ...` line, and every `Target t: message` refusal."""
    lines, failures = [], {}
    for line in text.splitlines():
        failed = _FAILURE.match(line.strip())
        if failed:
            failures[float(failed.group(1))] = failed.group(2)
            continue
        head = line.split(" ", 1)
        if head[0].isupper() and head[0].replace("_", "").isalpha() and len(head) == 2:
            fields = dict(_FIELD.findall(head[1]))
            if fields:
                lines.append((head[0], fields))
    return lines, failures


def _key(args: list[str]) -> str:
    """Identifies a run by every argument except thread counts (they change no result)."""
    kept, skip = [], False
    for item in args:
        if skip:
            skip = False
            continue
        if item in ("--threads", "--training-threads"):
            skip = True
            continue
        kept.append(item)
    return hashlib.sha256(json.dumps(kept).encode()).hexdigest()


def _stat(path: Path) -> list | None:
    """Size and modification time: a rebuilt index invalidates every saved run."""
    return [path.stat().st_size, path.stat().st_mtime_ns] if path.exists() else None


def run_pipeline(binary: Path, method: str, args: list[str], out: Path, extra_key: str,
                 targets, index: Path) -> PipelineRun:
    """Runs one pipeline, or reuses its saved output when nothing it reads changed
    (same arguments, same exported data, same index file).

    A target the pipeline refuses is a failure it reports; any other non-zero
    exit, or a target with neither a result nor a refusal, is an error.
    """
    out.mkdir(parents=True, exist_ok=True)
    key = _key(args) + extra_key
    state, log = out / "state.json", out / "pipeline.log"
    saved = json.loads(state.read_text()) if state.exists() else {}
    reused = saved.get("key") == key and log.exists() and saved.get("index") == _stat(index)
    seconds = saved.get("seconds") if reused else None
    if not reused:
        print(f"running the authors' {binary.name} ({method}); log: {log}")
        start = time.perf_counter()
        done = subprocess.run([str(binary), *args], capture_output=True, text=True)
        seconds = time.perf_counter() - start
        log.write_text(done.stdout + done.stderr)
        state.write_text(json.dumps({"key": key, "returncode": done.returncode,
                                     "seconds": seconds, "index": _stat(index)}))
        saved = {"returncode": done.returncode}
    lines, failures = parse_output(log.read_text())
    run = PipelineRun(lines, failures, saved["returncode"], reused, seconds, args)
    searched = {round(float(f["target"]), 9) for f in run.tagged("SEARCH")}
    missing = [t for t in targets if round(t, 9) not in searched
               and not any(abs(t - f) < 1e-9 for f in failures)]
    if missing or (run.returncode != 0 and not failures):
        raise RuntimeError(f"{binary.name} failed (exit {run.returncode}) for targets "
                           f"{missing or list(targets)}; see {log}")
    return run
