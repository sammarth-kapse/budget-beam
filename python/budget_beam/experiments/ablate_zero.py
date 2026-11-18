"""Task IMP-B: the signal path with all seven change columns 0 is the no_change row.

Every signal row is paired with this zero row (`vs_no_change`), so the step
first checks that its records equal the no_change records field for field
(the row's name and description aside): this run's, when the run has the
no_change row, else the committed ones, with no uncommitted change under
`ablate/no_change/`. Otherwise nothing is written.
"""
from __future__ import annotations

import json

from .ablate_filter import PROVENANCE, committed_in
from .tuned_pairs import uncommitted

BASE = "no_change"
# What names a row rather than what it measured; signal facts no_change has not.
IDENTITY = ("row", "family", "changed", "features_changed", "features_set_to_first",
            "config", "query_split")
CHECK = "signal_zero_match"


def committed_no_change(ws) -> dict[float, dict]:
    folder = ws.config.results_dir / "ablate" / BASE
    changed = uncommitted([folder])
    if changed:
        raise ValueError(f"ablate signal: uncommitted changes in {folder}: {changed[:5]}")
    out = {}
    for t in ws.config.curve_targets:
        path = folder / f"{t}.json"
        if not path.exists():
            raise ValueError(f"ablate signal: no committed {BASE} record {path}; run the "
                             "whole step first")
        out[t] = json.loads(path.read_text())
    return out


def zero_check(ws, zero: list[dict], theirs: dict[float, dict] | None, same) -> dict:
    """The zero row's records against no_change's (`theirs`: this run's by target, or
    None for the committed ones). A difference stops the step."""
    source = "this run" if theirs is not None else "committed"
    theirs = committed_no_change(ws) if theirs is None else theirs
    compared = []
    for r in zero:
        rec = theirs[r["target"]]
        fields = [k for k in rec if k not in PROVENANCE and k not in IDENTITY]
        ours = json.loads(json.dumps(r, default=float))
        missing = [k for k in fields if k not in ours]
        diff = [k for k in fields if k in ours and not same(ours[k], rec[k])]
        if missing or diff:
            raise ValueError(f"ablate signal: the zero-column row at {r['target']} differs "
                             f"from {BASE} in {diff + missing}; nothing written")
        path = ws.config.results_dir / "ablate" / BASE / f"{r['target']}.json"
        compared.append({"target": r["target"], "fields": len(fields),
                         "no_change_git_sha": rec.get("git_sha"),
                         "committed_in": committed_in(path) if source == "committed" else None})
    return {"check": CHECK, "against": source, "compared": compared, "equal": True,
            "n_compared": len(compared), "missing_rows": "none"}
