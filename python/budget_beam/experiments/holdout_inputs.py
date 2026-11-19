"""What the `holdout` step reads before it looks at a holdout query (task F).

Every check here runs, and every refusal happens, before the step counts a run:
the holdout file (its digest, its bundle, its k, a probe of its exact answers,
its queries disjoint by content from train, half A and half B), the cache of
its traces, the committed tuned_caps and tuned/best records its rivals come
from (read by T2's and T1d's code), and today's half-A knobs against the
committed `offline` records. A mismatch there means the cached traces or models
are not the frozen ones those records were made with.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..config import data_dir
from ..data.checks import query_split_check
from ..data.ground_truth import exact_topk
from ..data.holdout import Holdout, near_train, nearest_train_cosine
from ..data.truth import bundle_digest
from ..evaluate import at_target
from ..traces import Traces, collect
from . import tuned_caps_best as B
from .graph_source import check_cached_traces
from .setup import Workspace, models_path
from .tuned_caps import cap_spec, counted_curve
from .tuned_caps_timed import read_choices

STEP = "holdout"
RUNS = "runs"
GT_PROBE = 200       # holdout queries whose exact answers are recomputed at every run
MATCH_RTOL = 1e-9


class HoldoutRefused(RuntimeError):
    """The holdout file cannot be read with this experiment; nothing was written."""

    def __init__(self, detail: str):
        super().__init__(f"{STEP} refused: {detail}. Nothing written")


def holdout_name(cfg) -> str:
    if not cfg.holdout:
        raise HoldoutRefused("the config names no holdout file (holdout: {name: ...})")
    return cfg.holdout["name"]


def results_folder(cfg) -> Path:
    return cfg.results_dir / STEP / holdout_name(cfg)


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_checked(ws: Workspace) -> tuple[Holdout, dict]:
    """The holdout file, refused unless it belongs to this bundle and k and shares
    no query vector with train, half A or half B."""
    cfg, bundle = ws.config, ws.bundle
    name = holdout_name(cfg)
    stem = data_dir() / name
    if not (Path(f"{stem}.npz").exists() and Path(f"{stem}.json").exists()):
        raise HoldoutRefused(f"no holdout file {stem}.npz / .json; build it first "
                             "(docs/DATA.md)")
    h = Holdout.load(data_dir(), name)
    n, meta = len(h.queries), h.meta
    problem = (
        "its arrays do not match the digest in its json" if meta.get("digest") != h.digest()
        else f"it belongs to bundle {meta.get('bundle')}, not {bundle.name}"
        if meta.get("bundle") != bundle.name
        else "its bundle digest is not this bundle's (base or queries differ)"
        if meta.get("bundle_digest") != bundle_digest(bundle)
        else f"its ground truth is at k = {h.k}, the experiment runs at k = {cfg.k}"
        if h.k != cfg.k or meta.get("k") != cfg.k
        else "its arrays disagree in length or dimension"
        if h.queries.shape[1] != bundle.base.shape[1] or
        {len(h.gt), len(h.kth), len(h.nearest_train_cos)} != {n}
        else "its ids fall outside the base" if h.gt.min() < 0 or h.gt.max() >= len(bundle.base)
        else None)
    if problem:
        raise HoldoutRefused(f"{stem}.npz: {problem}")
    content = query_split_check({"train": bundle.train, "half_a": bundle.test[ws.half_a],
                                 "half_b": bundle.test[ws.half_b], "holdout": h.queries})
    if not content["disjoint"]:
        raise HoldoutRefused(f"{name} shares query vectors with the bundle "
                             f"{content['shared_rows']}")
    probe = min(GT_PROBE, n)
    _, kth = exact_topk(bundle.base, h.queries[:probe], cfg.k)
    if not np.allclose(kth, h.kth[:probe], rtol=1e-5, atol=1e-6):
        raise HoldoutRefused(f"{name}: exact k-th distances of the first {probe} queries "
                             "differ from the file's")
    cos = nearest_train_cosine(bundle.train, h.queries)
    if not np.allclose(cos, h.nearest_train_cos, rtol=0, atol=1e-5):
        raise HoldoutRefused(f"{name}: nearest-training-query cosines differ from the file's")
    keep = ("source", "split", "recipe", "seeds", "recipe_check", "pool_rule", "script",
            "git_sha", "bundle", "bundle_digest", "k", "n_queries")
    # an official query set's own checks (task O), copied only where the file has them
    official = ("dropped", "repeats_within_kept", "kept_equal_to_a_learn_vector",
                "base_check", "official_gt_check")
    return h, {"holdout": name, "file": f"{stem}.npz", "holdout_digest": h.digest(),
               "file_meta": {**{key: meta.get(key) for key in keep},
                             **{key: meta[key] for key in official if key in meta}},
               "file_near_train": meta.get("near_train"),
               "near_train": near_train(bundle, h.queries, cos), "content_check": content,
               "gt_probe": {"queries": probe, "kth_match": True}}


def traces_path(ws: Workspace, h: Holdout) -> tuple[Path, dict, bool]:
    """Where the holdout traces are cached, the stamp they must carry, and whether
    they are there already (a cache stamped for anything else is refused)."""
    cfg = ws.config
    path = data_dir() / cfg.name / STEP / f"traces_{h.name}.npz"
    want = {"holdout": h.name, "holdout_digest": h.digest(), "k": cfg.k,
            "grid": list(cfg.grid)}
    if not path.exists():
        return path, want, False
    stamp = path.with_suffix(".json")
    saved = json.loads(stamp.read_text()) if stamp.exists() else None
    if saved != want:
        raise HoldoutRefused(f"{path} holds traces of {saved}, not {want}; move it away")
    return path, want, True


def holdout_traces(ws: Workspace, h: Holdout, path: Path, stamp: dict) -> Traces:
    """Traces and list curves of the holdout queries on the frozen graph (cached)."""
    cfg = ws.config
    if path.exists():
        traces = Traces.load(path)
        check_cached_traces(traces, cfg.search, path)
        if len(traces) != len(h.queries):
            raise ValueError(f"{path} holds {len(traces)} queries, {h.name} {len(h.queries)}")
        return traces
    print(f"{STEP}: tracing {len(h.queries)} holdout queries ({path})", flush=True)
    traces = collect(ws.graph, h.queries, h.kth, cfg.search, cfg.threads, with_lists=True)
    traces.save(path)
    path.with_suffix(".json").write_text(json.dumps(stamp))
    return traces


def read_rivals(ws: Workspace, traces_a: Traces) -> dict:
    """one_shot's committed tuned_caps cap per target (its half-A distances checked
    against the record) and the committed tuned/best rules, default-grid ones
    refitted by T1d's code (`tuned_caps_best.best_rows`)."""
    cfg = ws.config
    choices = read_choices(ws, HoldoutRefused)
    curves = {}
    for t, choice in choices.items():
        cap = choice["chosen_cap"]
        if cap is None:
            continue
        cap = None if cap == "none" else int(cap)
        if cap not in curves:
            curves[cap] = counted_curve(cap_spec(ws, "one_shot", cap), traces_a)
        ours = at_target(curves[cap], t, "ndist")
        theirs = json.loads(Path(choice["record"]).read_text()).get("dist_a_at_target")
        if theirs is None or not np.isclose(ours, theirs, rtol=MATCH_RTOL, atol=0):
            raise HoldoutRefused(f"one_shot at cap {choice['chosen_cap']} has {ours} distances "
                                 f"at {t} on half A, {choice['record']} {theirs}")
    rows, facts, best = B.best_rows(ws, choices, HoldoutRefused, cfg.curve_targets, "read")
    return {"choices": choices, "best": best, "best_specs": {k: v[0] for k, v in rows.items()},
            "best_facts": facts}


def offline_check(ws: Workspace, knob_of) -> list[dict]:
    """Today's half-A knobs at `targets` against the committed offline records:
    `knob_of(policy, target)` -> the knob as records describe it."""
    cfg, out = ws.config, []
    for t in [t for t in cfg.targets if t in cfg.curve_targets]:
        for name in cfg.policies:
            path = cfg.results_dir / "offline" / f"{t}_{name}.json"
            row = {"target": t, "policy": name, "record": str(path), "found": path.exists()}
            if path.exists():
                r = json.loads(path.read_text())
                ours = knob_of(name, t)
                if not np.isclose(ours, r["knob"], rtol=MATCH_RTOL, atol=0):
                    raise HoldoutRefused(f"half A gives {name} the knob {ours} at {t}, {path} "
                                         f"{r['knob']}: the cached traces or models are not "
                                         "the ones the committed records were made with")
                row.update(knob=ours, committed_knob=r["knob"], git_sha=r.get("git_sha"),
                           match=True)
            out.append(row)
    return out


def frozen_files(ws: Workspace) -> dict:
    """sha256 of the cached graph, traces and models the step reads (never writes)."""
    cfg = ws.config
    own = data_dir() / cfg.name
    files = {"graph": cfg.graph_folder / "graph.npz", "traces_train": own / "traces_train.npz",
             "traces_test": own / "traces_test.npz", "models": models_path(cfg)}
    return {key: {"path": str(path), "sha256": _sha256(path)} for key, path in files.items()}


def previous_runs(folder: Path) -> list[dict]:
    path = folder / f"{RUNS}.json"
    return json.loads(path.read_text())["runs"] if path.exists() else []


def write_runs(ws: Workspace, folder: Path, runs: list[dict]) -> None:
    ws.record(folder, RUNS, kind=f"{STEP}_runs", experiment=ws.config.name,
              holdout=holdout_name(ws.config), n_runs=len(runs), runs=runs)
