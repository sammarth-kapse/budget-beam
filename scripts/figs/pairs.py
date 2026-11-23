"""Budget Beam against its rivals in time, paired, at each graph and target: the best
default rule (pareto/vs_rule_<t>_seconds), one-shot at its per-target cap and the best
one-shot found (tuned/caps_timed/v1_vs_one_shot_{chosen,best}_<t>_seconds); where the
best one-shot was not timed (another grid), its counted pair (tuned/best/..._ndist).
Shared by F4, T5 and the checks."""
from __future__ import annotations

from dataclasses import dataclass

from . import common as C


@dataclass
class Cell:
    kind: str                  # default, chosen, best, best_counted
    ratio: list | None
    verdict: str               # the record's word ("marginal win" refined), or the status
    status: str                # timed, out of range, not timed (...), ...
    rival: str | None
    rec: C.Rec | None


def default(exp: str, t: float, nums: C.Numbers | None = None) -> Cell:
    rec = C.load(exp, "pareto", f"vs_rule_{C.tkey(t)}_seconds.json")
    r = C.ratio3(rec["ratio"])
    if rec["rival"] is None or r is None:
        bb = C.load(exp, "pareto", f"{C.tkey(t)}_budget_beam.json")
        why = "out of range" if not bb["target_in_range"] else "no other rule in range"
        return Cell("default", None, why, why, None, rec)
    v = C.word(rec["verdict"], r)
    if nums:
        nums.add(f"{exp}.{t}.vs_best_default_rule.seconds", rec, "ratio", v)
    return Cell("default", r, v, "timed", rec["rival"], rec)


def _timed(exp, t, which, nums) -> Cell | None:
    name = f"v1_vs_one_shot_{which}_{C.tkey(t)}_seconds.json"
    if not C.exists(exp, "tuned", "caps_timed", name):
        return None
    rec = C.load(exp, "tuned", "caps_timed", name)
    status = rec["status"] if which == "chosen" else rec["best_status"]
    r = C.ratio3(rec.get("ratio"))
    if status == "timed" and r is None:
        why = ("out of range (the rival on the test queries)"
               if rec.get("against_in_range") is False else "out of range")
        return Cell(which, None, why, why, rec.get("rival"), rec)
    if status != "timed":
        return Cell(which, None, status, status, rec.get("rival"), rec)
    v = C.word(rec["verdict"], r)
    if nums:
        nums.add(f"{exp}.{t}.vs_one_shot_{which}.seconds", rec, "ratio", v)
    return Cell(which, r, v, "timed", rec["rival"], rec)


def chosen(exp: str, t: float, nums: C.Numbers | None = None) -> Cell:
    cell = _timed(exp, t, "chosen", nums)
    if cell is None:
        return Cell("chosen", None, "no record", "no record", None, None)
    if cell.status == "not timed":
        choice = C.load(exp, "tuned", "caps", f"choice_{C.tkey(t)}_one_shot.json")
        cap = choice["chosen_cap"]
        cell.status = cell.verdict = f"not timed (cap {cap})"
    return cell


def best(exp: str, t: float, nums: C.Numbers | None = None) -> Cell:
    cell = _timed(exp, t, "best", nums)
    if cell is None:
        return Cell("best", None, "not timed (T2b times 0.90 to 0.97 only)",
                    "not timed (T2b times 0.90 to 0.97 only)", None, None)
    return cell


def best_counted(exp: str, t: float, nums: C.Numbers | None = None) -> Cell | None:
    """The counted pair where the timed best one-shot is "not timed (grid ...)"."""
    name = f"v1_vs_one_shot_best_{C.tkey(t)}_ndist.json"
    if not C.exists(exp, "tuned", "best", name):
        return None
    rec = C.load(exp, "tuned", "best", name)
    r = C.ratio3(rec.get("ratio"))
    if r is None:
        return Cell("best_counted", None, "out of range", "out of range", None, rec)
    v = C.word(rec.get("verdict"), r)
    if nums:
        nums.add(f"{exp}.{t}.vs_one_shot_best.ndist_counted", rec, "ratio", v)
    return Cell("best_counted", r, v, "counted", rec.get("rival_row"), rec)


def strongest(cells: list[Cell]) -> Cell | None:
    """The strongest rival in a cell: the lowest point estimate among the timed pairs
    (best default rule, per-target cap, best one-shot), each paired within its own run."""
    timed = [c for c in cells if c.ratio is not None and c.kind != "best_counted"]
    return min(timed, key=lambda c: c.ratio[0]) if timed else None


def counts(cells: list[Cell | None]) -> dict:
    out = {"win": 0, "marginal win": 0, "tie": 0, "loss": 0, "unknown": 0}
    for c in cells:
        if c is not None:
            out[c.verdict] = out.get(c.verdict, 0) + 1
    out["cells"] = sum(1 for c in cells if c is not None)
    return out
