"""T12: fresh MS MARCO queries and GIST1M's official queries, counted, read once with every
knob frozen (holdout/<name>/budget_beam_vs_<rival>_<t>_ndist_all.json), beside the test
queries' committed value each record copies (half_b_committed)."""
from __future__ import annotations

from . import common as C

ID = "T12"
HOLD = (("msmarco1m", "msmarco1m_fresh"), ("msmarco1m_nsg", "msmarco1m_fresh"),
        ("msmarco1m_vamana", "msmarco1m_fresh"), ("gist1m", "gist1m_official"))
RIVALS = ("fixed", "one_shot", "one_shot_chosen", "one_shot_best")
CAPTION = ("Queries no step had seen (10,000 fresh MS MARCO queries; GIST1M's 999 official "
           "queries), counted, read once with the graph, models, calibration knobs and tuned "
           "rules frozen: Budget Beam's distances saving over each rival at exactly the "
           "target, paired; in brackets the test queries' value the record copies, where "
           "there is one.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for exp, name in HOLD:
        for t in C.TARGETS:
            row = [C.SHORT[exp], name, f"{t:.2f}"]
            for rival in RIVALS:
                f = f"budget_beam_vs_{rival}_{C.tkey(t)}_ndist_all.json"
                if not C.exists(exp, "holdout", name, f):
                    row.append("no record")
                    continue
                rec = C.load(exp, "holdout", name, f)
                r = C.ratio3(rec.get("ratio"))
                if r is None:
                    row.append(rec.get("rival_status") if rec.get("rival_status") not in
                               (None, "read") else "out of range")
                    continue
                w = C.word(rec.get("verdict"), r)
                nums.add(f"{exp}.{t}.vs_{rival}.ndist", rec, "ratio", w)
                hb = rec.get("half_b_committed") or {}
                hr = C.ratio3(hb.get("ratio")) if hb.get("found") else None
                if hr is not None:
                    nums.add(f"{exp}.{t}.vs_{rival}.half_b_committed", rec,
                             "half_b_committed.ratio")
                row.append(f"{C.fmt(r)} {w}" + (f" (test: {C.fmt(hr)})" if hr else ""))
            rows.append(row)
    files = C.write_table(ID, ["graph", "queries", "target"] + [f"over {C.LABEL.get(r, r)}"
                                                                for r in RIVALS], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/<exp>/holdout/<name>/", nums, files)


if __name__ == "__main__":
    C.main(make)
