"""Task IMP-A: running some rows of the `ablate` step without recomputing the rest.

With `--ablate-rows`, only the named rows (and `depth`) are written. v1 is still
read, because every row is paired with it; its records must equal the committed
v1 records field for field (code, config, data and draws are then the same as
when those were made), or the step stops before writing anything. The table is
printed from every record on disk, so it stays whole.
"""
from __future__ import annotations

import json
from pathlib import Path

from .. import records as rec
from . import ablate_depth as D
from .ablate_rows import ablations
from .tuned_pairs import uncommitted

# Fields of a record that say when and where it was made, not what it holds.
PROVENANCE = ("git_sha", "git_dirty", "git_dirty_paths", "machine", "chip", "cpu_count",
              "performance_cores", "memory_gb", "system", "python", "date")


V1 = "v1"
V1_FIRST = "v1_first_variants_match"  # the check written beside a v1-only run


def v1_first(ws, only) -> bool:
    """Whether `--ablate-rows` asks for v1's own records (DECISIONS 73): v1 alone, on an
    experiment with no v1 record, so that later filter runs have one to check against."""
    if V1 not in only:
        return False
    if list(only) != [V1]:
        raise ValueError(f"ablate: --ablate-rows {V1} writes v1's records and is given alone, "
                         f"not with {sorted(set(only) - {V1})}")
    folder = ws.config.results_dir / "ablate" / V1
    found = sorted(p.name for p in folder.glob("*.json")) if folder.is_dir() else []
    if found:
        raise ValueError(f"ablate: {folder} already holds v1 records ({found[:3]}...); "
                         f"--ablate-rows {V1} writes them only where there are none. "
                         "Nothing written")
    return True


def committed_in(path: Path) -> str | None:
    out = rec._git("log", "-1", "--format=%h", "--", str(Path(path).resolve()))
    return (out.strip() or None) if out else None


def v1_matches_committed(ws, records: list[dict], same) -> dict:
    """v1's records as this run would write them against the committed ones."""
    folder = ws.config.results_dir / "ablate" / "v1"
    changed = uncommitted([folder])
    if changed:
        raise ValueError(f"ablate filter: uncommitted changes in {folder}: {changed[:5]}")
    compared = []
    for r in records:
        path = folder / f"{r['target']}.json"
        if not path.exists():
            raise ValueError(f"ablate filter: no committed v1 record {path}; run the whole "
                             "step first")
        theirs = {k: v for k, v in json.loads(path.read_text()).items() if k not in PROVENANCE}
        ours = json.loads(json.dumps({**r, "config": rec.resolved(ws.config),
                                      "query_split": ws.split_check}, default=float))
        if ours.keys() != theirs.keys():
            raise ValueError(f"ablate filter: v1 at {r['target']} has other fields than "
                             f"{path}: {sorted(ours.keys() ^ theirs.keys())}")
        diff = [k for k in ours if not same(ours[k], theirs[k])]
        if diff:
            raise ValueError(f"ablate filter: v1 at {r['target']} differs from {path} in {diff}")
        full = json.loads(path.read_text())
        compared.append({"target": r["target"], "record": str(path),
                         "git_sha": full.get("git_sha"), "committed_in": committed_in(path)})
    return {"compared": compared, "equal": True, "n_compared": len(compared),
            "missing_rows": "none"}


def records_on_disk(folder: Path) -> list[dict]:
    """Every ablate record under `folder` for the table: rows in step order, then
    the other folders; depth records become one row per target, group and rule."""
    found = [p.name for p in sorted(folder.iterdir()) if p.is_dir()]
    known = [a.name for a in ablations()]
    order = [n for n in known if n in found] + [n for n in found if n not in known]
    records = []
    for name in order:
        files = sorted((folder / name).glob("*.json"), key=lambda p: p.stem)
        records += [json.loads(p.read_text()) for p in files]
    return printable(records, order)


def printable(records: list[dict], order=None) -> list[dict]:
    rows = [r for r in records if r.get("kind") == "ablation"]
    if order is not None:
        rows.sort(key=lambda r: (order.index(r["row"]), r["target"]))
    depth = [g for r in records if r.get("kind") == "ablation_depth" for g in D.table_rows(r)]
    rest = [r for r in records if r.get("kind") not in ("ablation", "ablation_depth")]
    return rows + depth + rest
