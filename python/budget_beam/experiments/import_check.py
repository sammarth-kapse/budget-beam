"""Our kernel on an imported Faiss graph against the authors' own plain HNSW (task G).

On the graph read from the authors' index (`graph_import`), a plain search of our
kernel at list size L should return what the authors' plain HNSW search
(`search_baseline`, DARTH's Faiss fork) returns at efSearch L: both expand the
closest unexpanded node while it ranks within the L closest scored, from the same
entry and greedy descent. Known differences: our kernel scores the node the
descent ends at once more (one distance per query), ties are broken by id here
and by heap order there, and the two distance kernels may differ in the last bit.

Their side comes from what the gist1m `baselines` step left on disk: its driver's
per-query ids and distance counts (`<data>/<source>/baselines/driver/*/`), tied to
the committed records first (their recall at every efSearch must equal the
committed `setup.plain_ladder.recall_by_ef`, the exported half-B queries must be
ours in our order). Compared:
- per efSearch, on the first N_QUERIES queries of half B: the share of queries
  with the same top-k ids, and our distances against theirs per query;
- per curve target, on all half-B queries: our fixed ef's distances at exactly
  the target (pareto's reading) against the committed `plain_hnsw_<target>`.
Tolerances (stated before any run): identical top-k ids on at least
IDS_SHARE_MIN of the queries, and distances within DIST_TOL (relative). Outside
them the record says by how much (`*_within_tolerance` False); nothing is dropped.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import _core
from ..config import data_dir
from ..data.export import DIGESTS, _digest
from ..data.vecs import read_vecs
from ..evaluate import cost_at
from ..metrics import tie_aware_recall
from ..policies import FixedEf

N_QUERIES = 500
IDS_SHARE_MIN = 0.99
DIST_TOL = 0.01
AUTHORS_EFS = (500, 1024)  # the authors' efSearch and the B3 rows' (docs/BASELINES.md)


def source_experiment(cfg) -> str:
    """The experiment whose data folder holds the imported index (gist1m)."""
    return Path(cfg.graph_import).parts[0]


def returned_distances(ids: np.ndarray, queries: np.ndarray, base: np.ndarray) -> np.ndarray:
    """As `official.report.returned_distances`, from the bundle's vectors."""
    valid = ids >= 0
    diff = base[np.where(valid, ids, 0)] - queries[:, None, :]
    dists = np.einsum("nkd,nkd->nk", diff, diff, dtype=np.float32)
    return np.where(valid, dists, np.inf).astype(np.float32)


def driver_runs(folder: Path) -> dict[int, list[Path]]:
    """{efSearch: every saved run of their plain HNSW (mode baseline) at it}."""
    out: dict[int, list[Path]] = {}
    for runs in sorted(Path(folder).glob("*/runs.txt")):
        for line in runs.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "baseline":
                stem = runs.parent / parts[0]
                if Path(f"{stem}.ids.ivecs").exists():
                    out.setdefault(int(parts[2]), []).append(stem)
    return out


def _theirs(stems: list[Path]) -> tuple[np.ndarray, np.ndarray, bool]:
    ids = read_vecs(f"{stems[0]}.ids.ivecs")
    ndist = read_vecs(f"{stems[0]}.ndist.ivecs")[:, 0].astype(np.int64)
    agree = all(np.array_equal(ids, read_vecs(f"{s}.ids.ivecs")) and np.array_equal(
        ndist, read_vecs(f"{s}.ndist.ivecs")[:, 0]) for s in stems[1:])
    return ids, ndist, agree


def _committed(cfg, src: str) -> tuple[dict, dict]:
    folder = Path("results") / src / "baselines"
    setup = json.loads((folder / "setup.json").read_text())
    plain = {}
    for t in cfg.curve_targets:
        path = folder / f"plain_hnsw_{t}.json"
        if path.exists():
            plain[t] = json.loads(path.read_text()) | {"record": str(path)}
    return setup, plain


def _per_ef(ws, ef: int, stems, queries, kth, picked_n, recall_by_ef) -> dict:
    base, k = ws.bundle.base, ws.config.k
    ids, ndist, agree = _theirs(stems)
    if ids.shape != (picked_n, k):
        raise ValueError(f"{stems[0]}: {ids.shape} ids, expected ({picked_n}, {k})")
    recall = tie_aware_recall(returned_distances(ids, queries, base), kth)
    committed = recall_by_ef.get(str(ef))
    n = N_QUERIES
    ours = _core.search(ws.graph.core, queries[:n], [ef], None, k, ws.config.threads)
    same = np.array([set(a) == set(b) for a, b in zip(ours["ids"], ids[:n])])
    overlap = np.array([len(set(a) & set(b)) / k for a, b in zip(ours["ids"], ids[:n])])
    diff = ours["work"][:, 0].astype(np.int64) - ndist[:n]
    ours_recall = tie_aware_recall(ours["dists"], kth[:n])
    return {"ef": ef, "their_files": [str(s) for s in stems], "their_copies_agree": agree,
            "their_recall_all": float(recall.mean()), "committed_recall": committed,
            "matches_committed": None if committed is None else bool(
                abs(recall.mean() - committed) < 1e-9),
            "ids_identical_share": float(same.mean()), "ids_overlap_mean": float(overlap.mean()),
            "ids_order_identical_share": float((ours["ids"] == ids[:n]).all(1).mean()),
            "recall_ours": float(ours_recall.mean()), "recall_theirs": float(recall[:n].mean()),
            "dist_ours_mean": float(ours["work"][:, 0].mean()),
            "dist_theirs_mean": float(ndist[:n].mean()),
            "dist_ratio": float(ours["work"][:, 0].mean() / ndist[:n].mean()),
            "dist_diff_mean": float(diff.mean()), "dist_diff_min": int(diff.min()),
            "dist_diff_max": int(diff.max()), "dist_diff_is_one_share": float((diff == 1).mean()),
            "ids_within_tolerance": bool(same.mean() >= IDS_SHARE_MIN),
            "dist_within_tolerance": bool(abs(ours["work"][:, 0].mean() / ndist[:n].mean() - 1)
                                          <= DIST_TOL)}


def _at_target(ws, traces_b, plain: dict) -> list[dict]:
    """Our fixed ef at exactly each target against the committed plain_hnsw record."""
    spec = FixedEf(ws.config.search)
    outs = [spec.outcome(traces_b, ef) for ef in spec.ladder_knobs()]
    recall = np.array([o.recall.mean() for o in outs])
    ndist = np.array([o.ndist.mean() for o in outs])
    rows = []
    for t, rec in plain.items():
        ours, theirs = cost_at(recall, ndist, t), rec.get("dist_at_target")
        ratio = float(ours / theirs) if theirs and np.isfinite(ours) else None
        rows.append({"target": t, "record": rec["record"], "git_sha": rec.get("git_sha"),
                     "their_efs": (rec.get("plain_bracket") or {}).get("efs"),
                     "dist_theirs_at_target": theirs,
                     "dist_ours_at_target": float(ours) if np.isfinite(ours) else None,
                     "dist_ratio": ratio,
                     "dist_within_tolerance": None if ratio is None else
                     bool(abs(ratio - 1) <= DIST_TOL)})
    return rows


def import_check(ws, traces_b, picked: np.ndarray) -> dict:
    """The check record's fields; refuses files that do not tie to the committed records."""
    cfg, src = ws.config, source_experiment(ws.config)
    export = json.loads((data_dir() / f"{ws.bundle.name}_fvecs" / DIGESTS).read_text())
    queries, kth = ws.bundle.test[picked], ws.bundle.kth_test[picked]
    if export["digests"].get("half_b") != _digest(queries):
        raise ValueError("the authors' half-B query file is not our half B in our order; "
                         "their saved ids cannot be compared query by query")
    setup, plain = _committed(cfg, src)
    recall_by_ef = setup["plain_ladder"]["recall_by_ef"]
    wanted = sorted({ef for r in plain.values() for ef in
                     (r.get("plain_bracket") or {}).get("efs") or []} | set(AUTHORS_EFS))
    found = driver_runs(data_dir() / src / "baselines" / "driver")
    missing = [ef for ef in wanted if ef not in found]
    if len(missing) == len(wanted):
        raise FileNotFoundError(f"no saved plain HNSW runs of the authors' code under "
                                f"{data_dir() / src / 'baselines' / 'driver'}; run the "
                                f"{src} baselines step first")
    per_ef = [_per_ef(ws, ef, found[ef], queries, kth, len(picked), recall_by_ef)
              for ef in wanted if ef in found]
    stale = [r["ef"] for r in per_ef if r["matches_committed"] is False]
    if stale:
        raise ValueError(f"saved runs at efSearch {stale} do not reproduce the committed "
                         f"recall in results/{src}/baselines/setup.json")
    at_target = _at_target(ws, traces_b, plain)
    return {"imported_from": src, "n_queries_per_ef": N_QUERIES,
            "n_queries_at_target": len(picked),
            "tolerance": {"ids_identical_share_min": IDS_SHARE_MIN, "dist_relative": DIST_TOL},
            "committed_setup": {"record": f"results/{src}/baselines/setup.json",
                                "git_sha": setup.get("git_sha")},
            "efs_missing": missing, "per_ef": per_ef, "at_target": at_target,
            "ids_within_tolerance": all(r["ids_within_tolerance"] for r in per_ef),
            "dist_within_tolerance": all(r["dist_within_tolerance"] for r in per_ef) and all(
                r["dist_within_tolerance"] is not False for r in at_target)}
