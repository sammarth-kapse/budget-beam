"""Where the authors' code was built, and proof that it is the pinned code.

`scripts/build_baselines.sh` writes manifest.json; this module refuses a build
whose pins or driver sources differ from the repository's, so every record's
URL and commit describe the binaries that actually ran.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..config import data_dir
from ..records import REPO

PINS = REPO / "baselines" / "pins.env"
DRIVER_SOURCES = ("baselines/driver/counting.h", "baselines/driver/official_driver.cpp",
                  "baselines/driver/summary.h", "baselines/CMakeLists.txt")


def external_dir() -> Path:
    return Path(os.environ.get("BUDGET_BEAM_EXTERNAL", data_dir() / "external"))


def read_pins(path: Path = PINS) -> dict[str, str]:
    pins = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            key, value = line.split("=", 1)
            pins[key] = value
    return pins


def driver_sha256() -> str:
    """Same bytes as the build script hashes (the files concatenated in order)."""
    h = hashlib.sha256()
    for name in DRIVER_SOURCES:
        h.update((REPO / name).read_bytes())
    return h.hexdigest()


@dataclass(frozen=True)
class Build:
    manifest: dict
    folder: Path

    def binary(self, name: str) -> Path:
        return Path(self.manifest["binaries"][name])

    def source(self) -> dict:
        """The URLs and commits every baselines record carries."""
        m = self.manifest
        return {"darth": m["darth"], "lightgbm": m["lightgbm"],
                "build_type": m["build_type"], "cmake_config": m["cmake_config"],
                "compiler": m["compiler"], "driver_sha256": m["driver_sha256"]}


def load_build(folder: Path | None = None) -> Build:
    folder = Path(folder or external_dir())
    path = folder / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"no build of the authors' code in {folder}; "
                                "run scripts/build_baselines.sh first")
    manifest = json.loads(path.read_text())
    pins = read_pins()
    wanted = {"darth": pins["DARTH_COMMIT"], "lightgbm": pins["LIGHTGBM_COMMIT"]}
    built = {"darth": manifest["darth"]["commit"], "lightgbm": manifest["lightgbm"]["commit"]}
    if built != wanted:
        raise ValueError(f"{path} was built from {built}, but baselines/pins.env pins "
                         f"{wanted}; rerun scripts/build_baselines.sh")
    if manifest["driver_sha256"] != driver_sha256():
        raise ValueError("the driver sources changed since the build; "
                         "rerun scripts/build_baselines.sh")
    for name in manifest["binaries"]:
        if not Path(manifest["binaries"][name]).exists():
            raise FileNotFoundError(f"{manifest['binaries'][name]} is missing; "
                                    "rerun scripts/build_baselines.sh")
    return Build(manifest, folder)
