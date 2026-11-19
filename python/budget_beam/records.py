"""Result records: every reported number is written by a script, with enough
context to trace it back: the resolved config, the commit, whether the tree
had uncommitted changes, and the machine."""
from __future__ import annotations

import dataclasses
import json
import os
import platform
import subprocess
import sys
from datetime import date
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Folders a run writes to; changes there do not make the code dirty.
NOT_CODE = ("results", "data")


def _git(*args: str) -> str | None:
    """Raw output (porcelain lines start with a status column that may be blank)."""
    try:
        return subprocess.check_output(["git", *args], cwd=REPO, stderr=subprocess.DEVNULL,
                                       text=True)
    except (OSError, subprocess.CalledProcessError):
        return None


@lru_cache(maxsize=1)
def code_state() -> dict:
    """Commit and dirty flag of the code being run (read once per process).

    Dirty means tracked changes or untracked files outside results/ and data/.
    """
    sha = _git("rev-parse", "--short", "HEAD")
    if sha is None:
        return {"git_sha": "unknown", "git_dirty": None, "git_dirty_paths": []}
    sha = sha.strip()
    status = _git("status", "--porcelain", "--untracked-files=all", "--", ".",
                  *[f":(exclude){folder}" for folder in NOT_CODE]) or ""
    paths = [line[3:] for line in status.splitlines() if line.strip()]
    if paths:
        print(f"WARNING: uncommitted changes in {len(paths)} file(s) "
              f"({', '.join(paths[:5])}{', ...' if len(paths) > 5 else ''}); "
              "records are marked git_dirty", file=sys.stderr)
    return {"git_sha": sha, "git_dirty": bool(paths), "git_dirty_paths": paths[:50]}


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.check_output(["sysctl", "-n", name], stderr=subprocess.DEVNULL,
                                       text=True).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


@lru_cache(maxsize=1)
def machine() -> dict:
    """The chip and core counts (no host name)."""
    chip = _sysctl("machdep.cpu.brand_string")
    if chip is None and Path("/proc/cpuinfo").exists():
        names = [line.split(":", 1)[1].strip() for line in
                 Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")]
        chip = names[0] if names else None
    memory = _sysctl("hw.memsize")
    perf = _sysctl("hw.perflevel0.physicalcpu")
    return {"machine": f"{platform.machine()} {platform.processor()}".strip(),
            "chip": chip or "unknown", "cpu_count": os.cpu_count(),
            "performance_cores": int(perf) if perf else None,
            "memory_gb": round(int(memory) / 2**30, 1) if memory else None,
            "system": platform.platform(), "python": platform.python_version()}


def resolved(config) -> dict:
    """A config as plain data: dataclasses become dicts, tuples lists."""
    if dataclasses.is_dataclass(config):
        # A field marked omit_if_none is left out while unset, so adding one
        # leaves every earlier record's config as it was; one marked
        # omit_from_config (an input of one step only, which records itself) is
        # always left out.
        omit = {f.name for f in dataclasses.fields(config)
                if f.metadata.get("omit_from_config") or
                (f.metadata.get("omit_if_none") and getattr(config, f.name) is None)}
        config = {key: value for key, value in dataclasses.asdict(config).items()
                  if key not in omit}
    return json.loads(json.dumps(config, default=float))


def write_record(folder: Path, name: str, *, config, **fields) -> Path:
    """Writes one JSON record and returns its path.

    `config` is the resolved configuration that produced it (an experiment
    config, or the parameters of a standalone measurement).
    """
    folder.mkdir(parents=True, exist_ok=True)
    record = {**fields, "config": resolved(config), **code_state(), **machine(),
              "date": date.today().isoformat()}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, default=float))
    return path
