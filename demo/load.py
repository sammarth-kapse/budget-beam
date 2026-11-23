"""Opens an experiment's caches for the demo without building or writing anything.

`open_workspace` builds whatever is missing and saves it into the experiment
folder. The demo must never write there, so every cache it would otherwise
create is required to exist first, and only then is the workspace opened.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from budget_beam.config import data_dir
from budget_beam.data.checks import query_split_check
from budget_beam.experiments.setup import ExperimentConfig, Workspace, open_workspace

REPO = Path(__file__).resolve().parents[1]


def model_tag(cfg: ExperimentConfig) -> str:
    """The models file's tag, as `open_workspace` names it."""
    return "_".join([cfg.cost] + [f"{key}{value}" for key, value in sorted(cfg.model.items())])


def required_caches(cfg: ExperimentConfig) -> dict[str, Path]:
    """Every file `open_workspace` reads; a missing one would be built and written."""
    if cfg.graph_import:
        raise ValueError(f"{cfg.name}: graph_import experiments are not supported by the "
                         "demo export (their converted arrays may be written on first use)")
    data, folder = data_dir(), data_dir() / cfg.name
    if cfg.storage == "ssd":  # the source's traces and models, read-only (DECISIONS 69)
        folder = cfg.graph_folder
    bundle = cfg.dataset["name"]
    files = {"bundle": data / f"{bundle}.npz", "bundle_meta": data / f"{bundle}.json",
             "graph": cfg.graph_folder / "graph.npz",
             "graph_meta": cfg.graph_folder / "graph.json",
             "traces_train": folder / "traces_train.npz",
             "traces_test": folder / "traces_test.npz",
             "models": folder / f"models_{model_tag(cfg)}.npz"}
    if cfg.storage == "ssd":  # the node file every timed expansion reads (ssd_nodes.py)
        files["nodes"] = data / cfg.name / "nodes.bin"
        files["nodes_meta"] = data / cfg.name / "nodes.json"
    if files["bundle_meta"].exists():
        own_k = int(json.loads(files["bundle_meta"].read_text()).get("k", cfg.k))
        if own_k != cfg.k:
            files["ground_truth"] = data / f"{bundle}_gt_k{cfg.k}.npz"
    return files


def check_caches(cfg: ExperimentConfig) -> dict[str, Path]:
    files = required_caches(cfg)
    missing = {name: str(path) for name, path in files.items() if not path.exists()}
    if missing:
        hint = (f"write the node file once with `./.venv/bin/python -m budget_beam.ssd_nodes "
                f"configs/{cfg.name}.yaml`" if {"nodes", "nodes_meta"} & set(missing) else
                "run the experiment's `offline` step first")
        raise FileNotFoundError(f"{cfg.name}: the demo export never builds caches; {hint}. "
                                f"Missing: {missing}")
    with np.load(files["traces_test"]) as z:
        width = z["list_recall"].shape[1] if "list_recall" in z.files else None
    if width != cfg.grid[-1] + 1:
        raise ValueError(f"{files['traces_test']} has no list curves up to L = {cfg.grid[-1]} "
                         "(open_workspace would rebuild and save them)")
    return files


def open_read_only(cfg: ExperimentConfig) -> tuple[Workspace, dict[str, Path]]:
    files = check_caches(cfg)
    return open_workspace(cfg), files


def split_check(ws: Workspace, rows: np.ndarray) -> dict:
    """Refuses rows that are not half-B queries or share a vector with training or
    half-A queries (by index and by content)."""
    if np.isin(rows, ws.half_a).any() or not np.isin(rows, ws.half_b).all():
        raise RuntimeError("a demo query is not one of the test queries (half B)")
    check = query_split_check({"train": ws.bundle.train, "half_a": ws.bundle.test[ws.half_a],
                               "demo": ws.bundle.test[rows]})
    shared = {key: v for key, v in check["shared_rows"].items() if "demo" in key}
    if any(shared.values()):
        raise RuntimeError(f"demo queries share vectors with training or half A: {shared}")
    return {"shared_rows": shared, "method": check["method"], "rows": check["rows"]}
