"""T7: the five V2a changes (variants/<row>/<t>.json) and the E8 rows (ablate/<row>/<t>.json)
against v1 at 0.95 and 0.97, half A, counted distances, paired (vs_v1)."""
from __future__ import annotations

from . import common as C
from .f9_ablations import E8, VARIANTS

ID = "T7"
CAPTION = ("The five V2a changes and the E8 ablations against v1, on the calibration queries "
           "(half A), counted distances, paired: v1's distances over the row's (above 1: the "
           "row needs fewer distances). One seed except the seed rows; nothing timed. "
           "Intervals are rounded to two decimals; a loss whose upper end is shown as 1.00 "
           "has an upper end just below 1.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for folder, table in (("variants", VARIANTS), ("ablate", E8)):
        for row, label in table:
            cells = [folder, label]
            for exp in C.EXPS:
                vals = []
                for t in C.HEADLINE:
                    rec = C.load(exp, folder, row, f"{C.tkey(t)}.json")
                    r = C.ratio3(rec["vs_v1"]) if rec["target_in_range"] else None
                    if r is not None:
                        nums.add(f"{folder}.{exp}.{row}.{t}.vs_v1", rec, "vs_v1",
                                 C.rule_verdict(r))
                    vals.append(f"{C.fmt(r)}" + (f" {C.rule_verdict(r)}" if r else ""))
                cells.append(" / ".join(vals))
            rows.append(cells)
    files = C.write_table(ID, ["step", "row"] + [f"{C.SHORT[e]} at 0.95 / 0.97" for e in C.EXPS],
                          rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/<exp>/variants/, ablate/", nums, files)


if __name__ == "__main__":
    C.main(make)
