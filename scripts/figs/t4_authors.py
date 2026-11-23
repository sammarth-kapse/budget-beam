"""T4: the authors' code. Per row and declared target: the mean recall reached, (b) its
distance and time ratios over the authors' own plain HNSW (baselines/<row>_<t>.json),
(c) absolute distances per query; (a) on GIST1M, its distances over our fixed ef and our
Budget Beam at its recall on the authors' own graph (gist1m_faissgraph/counted/
authors_<row>_<t>.json); and Budget Beam on their graph against fixed ef and the best
other rule (gist1m_faissgraph/counted/budget_beam_vs_fixed_<t>_ndist, vs_rule_<t>_ndist)."""
from __future__ import annotations

from . import common as C

ID = "T4"
ROWS = ("darth", "darth_plus", "laet", "darth_ef1024", "darth_plus_ef1024", "laet_ef1024")
CAPTION = ("The authors' code (quiet runs 4 and 6, test queries). (b) Each row over the "
           "authors' own plain HNSW at exactly the mean recall it reached, in distances and "
           "in time (against the faster of their plain searches), within their codebase. "
           "(c) Distances per query. (a) On GIST1M only, on the authors' own graph imported "
           "read-only (task G, counted): their distances over our fixed ef's and Budget "
           "Beam's at the same recall (\"beyond our curves\" where ours does not reach it). "
           "efSearch 1024 rows are not the authors' setting. Then Budget Beam on their graph.")


def ab(nums, exp, row, t):
    if exp != "gist1m":
        return "not run (their MS MARCO index not imported)"
    rec = C.load("gist1m_faissgraph", "counted", f"authors_{row}_{C.tkey(t)}.json")
    out = []
    for who in ("fixed", "budget_beam"):
        f = f"their_dist_over_{who}"
        if rec.get(f) is None:
            out.append(f"{who}: beyond our curves")
        else:
            r = C.ratio3(nums.add(f"a.{row}.{t}.{f}", rec, f))
            out.append(f"{C.LABEL[who]}: {C.fmt(r)}")
    return "; ".join(out)


def make():
    nums = C.Numbers(ID)
    rows = []
    for exp in ("msmarco1m", "gist1m"):
        for row in ROWS:
            for t in C.TARGETS:
                rec = C.load(exp, "baselines", f"{row}_{C.tkey(t)}.json")
                head = [C.SHORT[exp], row + (" (not the authors' setting)"
                                             if row.endswith("ef1024") else ""), f"{t:.2f}"]
                if rec.get("ran") is False:
                    rows.append(head + ["refused: " + rec["refused"].split(":")[0]] + [""] * 5)
                    continue
                if not rec.get("target_in_range"):
                    why = rec.get("refused") or "out of range"
                    rows.append(head + [f"out of range ({why})"] + [""] * 5)
                    continue
                key = f"{exp}.{row}.{t}"
                rm = nums.add(f"{key}.recall_mean", rec, "recall_mean")
                d = C.ratio3(nums.add(f"{key}.dist_speedup_vs_plain", rec, "dist_speedup_vs_plain"))
                s = C.ratio3(nums.add(f"{key}.time_speedup_vs_plain", rec, "time_speedup_vs_plain"))
                dm = nums.add(f"{key}.dist_mean", rec, "dist_mean")
                pm = nums.add(f"{key}.plain_dist_mean", rec, "plain_dist_mean")
                rows.append(head + [f"{rm:.4f}", C.fmt(d), C.fmt(s), f"{dm:.0f}", f"{pm:.0f}",
                                    ab(nums, exp, row, t)])
    for t in C.TARGETS:
        k = C.tkey(t)
        fx = C.load("gist1m_faissgraph", "counted", f"budget_beam_vs_fixed_{k}_ndist.json")
        vr = C.load("gist1m_faissgraph", "counted", f"vs_rule_{k}_ndist.json")
        cells = []
        for name, rec in (("fixed ef", fx), ("best other rule", vr)):
            r = C.ratio3(rec.get("ratio"))
            if r is None:
                cells.append(f"{name}: out of range")
                continue
            v = C.word(rec.get("verdict"), r)
            nums.add(f"faissgraph.{t}.{name.replace(' ', '_')}.ndist", rec, "ratio", v)
            rival = f" ({C.LABEL.get(rec.get('rival'), rec.get('rival'))})" if name != "fixed ef" else ""
            cells.append(f"{name}{rival}: {C.fmt(r)}, {v}")
        rows.append(["GIST1M, their graph", "Budget Beam (counted)", f"{t:.2f}", "", "", "",
                     "", "", "; ".join(cells)])
    files = C.write_table(ID, ["data", "row", "declared target", "recall reached",
                               "(b) distances: plain / row", "(b) time: plain / row",
                               "(c) row distances", "(c) plain distances",
                               "(a) on their graph: row distances over ours"], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/<exp>/baselines/; "
                    "results/gist1m_faissgraph/counted/", nums, files)


if __name__ == "__main__":
    C.main(make)
