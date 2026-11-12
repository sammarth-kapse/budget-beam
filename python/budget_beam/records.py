"""Result records: every reported number is written by a script, with enough
context (commit, machine, date) to trace it back."""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import date
from pathlib import Path


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_record(folder: Path, name: str, **fields) -> Path:
    """Writes one JSON record and returns its path."""
    folder.mkdir(parents=True, exist_ok=True)
    record = {**fields, "machine": f"{platform.machine()} {platform.processor()}".strip(),
              "system": platform.platform(), "git_sha": _git_sha(),
              "date": date.today().isoformat()}
    path = folder / f"{name}.json"
    path.write_text(json.dumps(record, indent=2, default=float))
    return path
