"""F11: real SSD reads (msmarco1m_vamana_ssd). (a) time speedup over fixed ef with every
expanded node read from the SSD (pareto/<t>_<p>.json, time_speedup), beside
msmarco1m_vamana's modelled disk speedup (disk/<t>_<p>.json, disk_speedup_vs_fixed),
hollow. (b) measured over modelled time per policy and target (disk_check/<t>_<p>.json,
ratio; point estimates of two runs)."""
from __future__ import annotations

from . import common as C

ID = "F11"
EXP, SRC = "msmarco1m_vamana_ssd", "msmarco1m_vamana"
POLICIES = ("budget_beam", "one_shot", "recall_target", "patience")
MARK = {"budget_beam": "o", "one_shot": "s", "recall_target": "^", "patience": "v",
        "fixed": "D", "one_shot_staged": "P"}
TARGETS = (0.92, 0.95, 0.97, 0.98, 0.99)
CAPTION = ("Real SSD reads on MS MARCO 1M with the Vamana graph (quiet machine, Nov 22). "
           "(a) Time speedup over fixed ef at exactly equal mean recall with every expanded "
           "node read from the SSD, uncached, one read at a time (filled, 95% intervals), "
           "beside the modelled disk speedup of the same graph (hollow; CPU time plus reads "
           "times one measured 4 KB read, quiet run 3). (b) Measured time over modelled time "
           "for each rule and target (point estimates of two runs, not paired). Distances "
           "come from vectors in RAM, not compressed codes, so this is not a DiskANN "
           "reproduction. Budget Beam is out of range at 0.90 (not drawn).")


def read(nums):
    real, model, check = {}, {}, {}
    for t in TARGETS:
        k = C.tkey(t)
        for p in POLICIES:
            rec = C.load(EXP, "pareto", f"{k}_{p}.json")
            r = C.ratio3(rec["time_speedup"]) if rec["target_in_range"] else None
            if r:
                nums.add(f"ssd.{t}.{p}.time_speedup", rec, "time_speedup", C.rule_verdict(r))
            real[t, p] = r
            rec = C.load(SRC, "disk", f"{k}_{p}.json")
            r = C.ratio3(rec["disk_speedup_vs_fixed"]) if rec["target_in_range"] else None
            if r:
                nums.add(f"modelled.{t}.{p}.disk_speedup_vs_fixed", rec,
                         "disk_speedup_vs_fixed", C.rule_verdict(r))
            model[t, p] = r
        for p in ("fixed",) + POLICIES + ("one_shot_staged",):
            rec = C.load(EXP, "disk_check", f"{k}_{p}.json")
            if rec.get("ratio") is not None and rec["target_in_range"]:
                nums.add(f"disk_check.{t}.{p}.ratio", rec, "ratio")
                check[t, p] = rec["ratio"]
            else:
                check[t, p] = None
    return real, model, check


def draw(plt, real, model, check, slide=False):
    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 9) if slide else (7.4, 3.6),
                               width_ratios=[1.4, 1])
    offs = C.offsets(len(POLICIES), 0.16)
    ms = 9 if slide else 4.5
    for p, dx in zip(POLICIES, offs):
        for i, t in enumerate(TARGETS):
            if real[t, p] is None:
                C.out_of_range(a, i + dx, C.COLOR[p], ms + 1)
            else:
                C.interval_point(a, i + dx - 0.04, real[t, p], C.COLOR[p], MARK[p], size=ms)
            if model[t, p] is not None:
                a.plot([i + dx + 0.04], [model[t, p][0]], marker=MARK[p], mfc="white",
                       mec=C.COLOR[p], ls="none", ms=ms * 0.85, alpha=0.8)
    a.axhline(1.0, color="#777777", ls=":", lw=0.8)
    C.target_axis(a, TARGETS)
    a.set_ylabel("time speedup over fixed ef, equal mean recall")
    C.panel_label(a, "(a) real SSD reads (filled) and modelled disk (hollow)")
    names = ("fixed",) + POLICIES + ("one_shot_staged",)
    for j, p in enumerate(names):
        xs = [i + (j - 2.5) * 0.12 for i, t in enumerate(TARGETS) if check[t, p] is not None]
        ys = [check[t, p] for t in TARGETS if check[t, p] is not None]
        b.plot(xs, ys, marker=MARK[p], ls="none", color=C.COLOR[p], ms=ms * 0.9,
               label=C.LABEL[p])
    b.axhline(1.0, color="#777777", ls=":", lw=0.8)
    C.target_axis(b, TARGETS)
    b.set_ylabel("measured / modelled time")
    C.panel_label(b, "(b) measured over modelled")
    b.legend(loc="lower right", fontsize="x-small" if not slide else 13, ncol=2)
    return fig


def make():
    nums = C.Numbers(ID)
    data = read(nums)
    plt = C.style()
    fig = draw(plt, *data)
    files = C.save(fig, ID)
    plt.close(fig)
    with plt.rc_context(C.slide_rc()):
        fig = draw(plt, *data, slide=True)
        files.append(C.save_slide(fig, ID))
        plt.close(fig)
    return C.Output(ID, "figure", CAPTION, "results/msmarco1m_vamana_ssd/pareto/, disk_check/; "
                    "results/msmarco1m_vamana/disk/", nums, files)


if __name__ == "__main__":
    C.main(make)
