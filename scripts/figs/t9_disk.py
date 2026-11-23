"""T9: modelled disk (disk/<t>_<p>.json: disk_speedup_vs_fixed, reads_speedup_vs_fixed;
disk/vs_rule_<t>_disk.json)."""
from __future__ import annotations

from . import common as C

ID = "T9"
CAPTION = ("Modelled disk (quiet run 3): time per query modelled as measured CPU time plus "
           "node reads times one measured uncached 4 KB read, no cache and no overlapped "
           "reads; Budget Beam's modelled speedup and read saving over fixed ef at exactly "
           "equal mean recall, and its paired ratio over the best other rule in modelled "
           "time. Labelled modelled throughout.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for exp in C.EXPS:
        for t in C.TARGETS:
            k = C.tkey(t)
            rec = C.load(exp, "disk", f"{k}_budget_beam.json")
            if not rec["target_in_range"]:
                rows.append([C.SHORT[exp], f"{t:.2f}", "out of range", "", ""])
                continue
            d = C.ratio3(nums.add(f"{exp}.{t}.disk_speedup_vs_fixed", rec, "disk_speedup_vs_fixed"))
            r = C.ratio3(nums.add(f"{exp}.{t}.reads_speedup_vs_fixed", rec, "reads_speedup_vs_fixed"))
            vr = C.load(exp, "disk", f"vs_rule_{k}_disk.json")
            vv = C.ratio3(vr.get("ratio"))
            if vv is not None:
                w = C.word(vr["verdict"], vv)
                nums.add(f"{exp}.{t}.vs_rule_disk", vr, "ratio", w)
                rule = f"{C.LABEL.get(vr['rival'], vr['rival'])}: {C.fmt(vv)}, {w}"
            else:
                rule = "no other rule in range"
            rows.append([C.SHORT[exp], f"{t:.2f}", C.fmt(d), C.fmt(r), rule])
    files = C.write_table(ID, ["graph", "target", "modelled time over fixed ef",
                               "reads over fixed ef", "over the best other rule (modelled)"],
                          rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/<exp>/disk/", nums, files)


if __name__ == "__main__":
    C.main(make)
