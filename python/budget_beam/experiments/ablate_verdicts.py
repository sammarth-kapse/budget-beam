"""Task IMP-B: verdicts on the signal and final rows across the four experiments.

Read from the committed records, never recomputed. Per row, with its comparator
(`vs_no_change` for signal rows, `vs_v1` for final rows; above 1: the row needs
fewer distances):

  PASS-A  on at least two experiments, at both 0.95 and 0.97, the comparator's
          interval has its lower end above 1 and its estimate at least 1.03, and
          vs_v1's lower end is above 1; and on no experiment is an interval of
          either wholly below 1 at 0.95 or 0.97.
  EFFECT  not PASS-A, and the comparator's interval excludes 1 in the same direction
          at both 0.95 and 0.97 on at least two experiments (counted per direction).
  DROP    anything else.

A missing record or an interval without ends satisfies no condition. Beside them,
for information only (no verdict uses it): the row's half-A distances at 0.90 to
0.97 over the committed rival_choice candidate's (`chosen_dist_a`), a ratio of
means, unpaired; and for profile, cohesion and frontier_plus (task IMP-C2), the row
against its best one-shot twin beside v1 against the better of one_shot and
one_shot_cap256 (point estimates).
"""
from __future__ import annotations

import json
from pathlib import Path

from .ablate_rows import ablations

EXPERIMENTS = ("gist1m", "msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana")
TARGETS = (0.95, 0.97)
INFO_TARGETS = (0.9, 0.92, 0.95, 0.97)
CURVE_TARGETS = (0.9, 0.92, 0.95, 0.97, 0.98, 0.99)
MIN_ESTIMATE = 1.03
MIN_EXPERIMENTS = 2
COMPARATOR = {"signal": "vs_no_change", "final": "vs_v1"}
TWINS = ("profile", "cohesion", "frontier_plus")
UNPAIRED = "unpaired, vs R1's best one-shot"


def _above(iv) -> bool:
    return bool(iv) and iv[1] is not None and iv[1] > 1


def _below(iv) -> bool:
    return bool(iv) and iv[2] is not None and iv[2] < 1


def _read(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def row_records(results: Path, experiments, row: str) -> dict:
    """{experiment: {target: record}} of one row (targets with no record left out)."""
    out = {}
    for e in experiments:
        folder = results / e / "ablate" / row
        out[e] = {t: r for t in CURVE_TARGETS if (r := _read(folder / f"{t}.json"))}
    return out


def verdict(recs: dict, field: str) -> dict:
    """The verdict of one row from {experiment: {target: record}}."""
    passing, up, down, wholly_below, missing = [], [], [], [], []
    for e, by_t in recs.items():
        got = [by_t.get(t) for t in TARGETS]
        if any(r is None for r in got):
            missing.append(e)
        comp = [r.get(field) if r else None for r in got]
        v1 = [r.get("vs_v1") if r else None for r in got]
        if all(_above(c) and c[0] >= MIN_ESTIMATE and _above(v) for c, v in zip(comp, v1)):
            passing.append(e)
        if all(_above(c) for c in comp):
            up.append(e)
        if all(_below(c) for c in comp):
            down.append(e)
        if any(_below(c) or _below(v) for c, v in zip(comp, v1)):
            wholly_below.append(e)
    if len(passing) >= MIN_EXPERIMENTS and not wholly_below:
        name, direction = "PASS-A", "+"
    elif len(up) >= MIN_EXPERIMENTS or len(down) >= MIN_EXPERIMENTS:
        name = "EFFECT"
        direction = "/".join(d for d, es in (("+", up), ("-", down)) if len(es) >= MIN_EXPERIMENTS)
    else:
        name, direction = "DROP", ""
    join = lambda es: ",".join(es) or "none"  # noqa: E731
    return {"verdict": name, "direction": direction, "comparator": field,
            "pass_on": join(passing), "effect_up_on": join(up), "effect_down_on": join(down),
            "wholly_below_1_on": join(wholly_below), "missing_on": join(missing)}


def _dist(rec: dict | None):
    return None if rec is None else rec.get("dist_at_target")


def _ratio(num, den):
    return None if num is None or den is None or den == 0 else float(num / den)


def unpaired_vs_rival(results: Path, e: str, by_t: dict) -> dict:
    """The row's half-A distances over the committed rival_choice candidate's."""
    out = {}
    for t in INFO_TARGETS:
        choice = _read(results / e / "ablate" / "rival" / f"rival_choice_{t}.json")
        out[f"vs_r1_best_{t}"] = _ratio(_dist(by_t.get(t)), choice and choice.get("chosen_dist_a"))
    return out


def _best(results: Path, e: str, names, t: float):
    found = [(d, n) for n in names
             if (d := _dist(_read(results / e / "ablate" / n / f"{t}.json"))) is not None]
    return min(found) if found else (None, None)


def twin_rows(results: Path, experiments) -> list[dict]:
    out = []
    for row in TWINS:
        for e in experiments:
            for t in CURVE_TARGETS:
                own = _dist(_read(results / e / "ablate" / row / f"{t}.json"))
                twin, twin_name = _best(results, e, (f"one_shot_{row}",
                                                     f"one_shot_cap256_{row}"), t)
                v1 = _dist(_read(results / e / "ablate" / "v1" / f"{t}.json"))
                rival, rival_name = _best(results, e, ("one_shot", "one_shot_cap256"), t)
                out.append({"kind": "ablation_twins", "row": row, "experiment": e, "target": t,
                            "best_twin": twin_name, "best_twin_over_row": _ratio(twin, own),
                            "best_one_shot": rival_name,
                            "best_one_shot_over_v1": _ratio(rival, v1)})
    return out


def verdict_records(results: Path, experiments=EXPERIMENTS) -> list[dict]:
    """Verdict rows, per-experiment detail rows and twin rows, for the table."""
    verdicts, details = [], []
    for a in ablations():
        field = COMPARATOR.get(a.family)
        if field is None:
            continue
        recs = row_records(results, experiments, a.name)
        verdicts.append({"kind": "ablation_verdict", "row": a.name, "family": a.family,
                         **verdict(recs, field)})
        for e, by_t in recs.items():
            d = {"kind": "ablation_verdict_detail", "row": a.name, "experiment": e,
                 "verdict": verdicts[-1]["verdict"]}
            for t in TARGETS:
                r = by_t.get(t) or {}
                d[f"{field}_{t}"] = r.get(field)
                if field != "vs_v1":
                    d[f"vs_v1_{t}"] = r.get("vs_v1")
            d.update(unpaired_vs_rival(results, e, by_t))
            details.append(d)
    return verdicts + details + twin_rows(results, experiments)


def tables(results: Path, experiments=EXPERIMENTS) -> str:
    from ..cli import NOTES, _one_table  # the step tables' cell format

    def table(title, cols, rows):  # the step tables' notes on `verdict`, `family` do not apply
        return [line for line in _one_table(title, cols, rows) if line not in NOTES.values()]

    recs = verdict_records(results, experiments)
    kind = lambda k: [r for r in recs if r["kind"] == k]  # noqa: E731
    blocks = [table(
        "ablate verdicts (IMP-B, IMP-C2; half A, counted distances; comparator: vs_no_change for "
        "signal rows, vs_v1 for final rows; at 0.95 and 0.97 on the four experiments)",
        ("row", "family", "comparator", "verdict", "direction", "pass_on", "effect_up_on",
         "effect_down_on", "wholly_below_1_on", "missing_on"), kind("ablation_verdict"))]
    for field in ("vs_no_change", "vs_v1"):
        rows = [r for r in kind("ablation_verdict_detail") if f"{field}_0.95" in r]
        cols = ("row", "experiment", "verdict", f"{field}_0.95", f"{field}_0.97")
        cols += ("vs_v1_0.95", "vs_v1_0.97") if field != "vs_v1" else ()
        cols += tuple(f"vs_r1_best_{t}" for t in INFO_TARGETS)
        blocks.append(table(
            f"ablate verdict detail ({field}); vs_r1_best_<t>: the row's distances over "
            f"rival_choice's chosen_dist_a ({UNPAIRED}; information only, below 1: the row "
            "needs fewer)", cols, rows))
    blocks.append(table(
        "ablate twins (point estimates): best_twin_over_row = the better one-shot twin's "
        "distances over the row's; best_one_shot_over_v1 = the better of one_shot and "
        "one_shot_cap256 over v1's (above 1: the Budget Beam row needs fewer)",
        ("row", "experiment", "target", "best_twin", "best_twin_over_row", "best_one_shot",
         "best_one_shot_over_v1"), kind("ablation_twins")))
    return "\n\n".join("\n".join(b) for b in blocks)
