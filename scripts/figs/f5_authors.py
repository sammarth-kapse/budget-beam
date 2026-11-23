"""F5: the authors' code (DARTH, DARTH+, LAET) at the mean recall each row reached on the
test queries, as a distance ratio and a time ratio over the authors' own plain HNSW
(baselines/<row>_<t>.json). Beside them, Budget Beam over our fixed ef at the six targets
(pareto/<t>_budget_beam.json) and where our curves end (pareto/curves.csv): ratios are
within each codebase; milliseconds are never compared across codebases."""
from __future__ import annotations

import csv
import io

from . import common as C

ID = "F5"
EXPS = ("msmarco1m", "gist1m")
ROWS = ("darth", "darth_plus", "laet", "darth_ef1024", "darth_plus_ef1024", "laet_ef1024")
NAME = {"darth": "DARTH", "darth_plus": "DARTH+", "laet": "LAET"}
SHADE = {"darth": "#56B4E9", "darth_plus": "#1F78B4", "laet": "#9ECAE1"}
CAPTION = ("The authors' code at the mean recall each of its rows reached on the test "
           "queries (declared targets 0.90 to 0.99): its distances (top) and time (bottom) "
           "over the authors' own plain HNSW at that recall, within their codebase (quiet "
           "runs 4 and 6). Filled squares: the authors' setting (efSearch 500); hollow "
           "squares: efSearch 1024, not the authors' setting. Orange: Budget Beam over our "
           "fixed ef at the six targets, within our codebase (quiet run 3); vertical lines: "
           "the highest mean recall our Budget Beam and fixed ef curves reach. A row that "
           "reached no recall is not drawn ({missing}); refused: {refused}.")


def base(row):
    return row.replace("_ef1024", "")


def read(nums):
    data, missing, refused = {}, [], []
    for exp in EXPS:
        pts = []
        for row in ROWS:
            for t in C.TARGETS:
                rec = C.load(exp, "baselines", f"{row}_{C.tkey(t)}.json")
                if rec.get("refused") and rec.get("ran") is False:
                    refused.append((exp, f"{NAME[base(row)]}, efSearch 1024 on "
                                         f"{C.SHORT[exp]} ({rec['refused'].split(':')[0]})"))
                    continue
                if not rec.get("target_in_range"):
                    why = f": {rec['refused']}" if rec.get("refused") else ""
                    missing.append(f"{row} at {t} on {C.SHORT[exp]}{why}")
                    continue
                key = f"{exp}.{row}.{t}"
                nums.add(f"{key}.recall_mean", rec, "recall_mean")
                d = C.ratio3(rec["dist_speedup_vs_plain"])
                s = C.ratio3(rec["time_speedup_vs_plain"])
                nums.add(f"{key}.dist_speedup_vs_plain", rec, "dist_speedup_vs_plain",
                         C.rule_verdict(d))
                nums.add(f"{key}.time_speedup_vs_plain", rec, "time_speedup_vs_plain",
                         C.rule_verdict(s))
                pts.append((row, t, rec["recall_mean"], d, s))
        ours = []
        for t in C.TARGETS:
            rec = C.load(exp, "pareto", f"{C.tkey(t)}_budget_beam.json")
            if not rec["target_in_range"]:
                continue
            nums.add(f"{exp}.{t}.budget_beam.dist_speedup_vs_fixed", rec,
                     "dist_speedup_vs_fixed")
            ours.append((t, C.ratio3(rec["dist_speedup_vs_fixed"]),
                         C.ratio3(rec["time_speedup"])))
        rows = list(csv.DictReader(io.StringIO(C.text(exp, "pareto", "curves.csv"))))
        ends = {p: max(float(r["recall_mean"]) for r in rows if r["policy"] == p)
                for p in ("budget_beam", "fixed")}
        data[exp] = (pts, ours, ends)
    return data, sorted(set(missing)), refused


def draw(plt, data, refused, slide=False):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9) if slide else (7.4, 5.4), sharex="col")
    ms = 9 if slide else 4.5
    for j, exp in enumerate(EXPS):
        pts, ours, ends = data[exp]
        for i, idx in enumerate((3, 4)):
            ax = axes[i][j]
            for row, t, x, d, s in pts:
                r = (d, s)[i]
                C.interval_point(ax, x, r, SHADE[base(row)], "s",
                                 hollow=row.endswith("_ef1024"), size=ms)
            xs = [t for t, _, _ in ours]
            ys = [(d, s)[i] for _, d, s in ours]
            ax.plot(xs, [y[0] for y in ys], color=C.COLOR["budget_beam"], lw=1.2)
            for x, y in zip(xs, ys):
                C.interval_point(ax, x, y, C.COLOR["budget_beam"], "o", size=ms)
            for p, ls in (("budget_beam", "-"), ("fixed", "--")):
                ax.axvline(ends[p], color=C.COLOR[p], lw=0.9, ls=ls, alpha=0.7)
            ax.axhline(1.0, color="#777777", lw=0.8, ls=":")
            if i == 0:
                C.panel_label(ax, C.EXP_LABEL[exp])
            ax.set_ylabel(("counted distances: plain / method",
                           "time: plain / method (same codebase)")[i]
                          if j == 0 else "")
        for text in sorted({t for e, t in refused if e == exp}):
            axes[0][j].text(0.98, 0.04, "refused: " + text,
                            transform=axes[0][j].transAxes, ha="right",
                            fontsize="x-small", color="#555555")
        axes[1][j].set_xlabel("mean recall on the test queries")
    handles = [plt.Line2D([], [], color=SHADE[b], marker="s", ls="none", label=NAME[b])
               for b in ("darth", "darth_plus", "laet")]
    handles += [plt.Line2D([], [], color="#555555", marker="s", mfc="white", ls="none",
                           label="efSearch 1024 (not the authors' setting)"),
                plt.Line2D([], [], color=C.COLOR["budget_beam"], marker="o",
                           label="Budget Beam over our fixed ef"),
                plt.Line2D([], [], color=C.COLOR["budget_beam"], lw=0.9,
                           label="end of our Budget Beam curve"),
                plt.Line2D([], [], color=C.COLOR["fixed"], lw=0.9, ls="--",
                           label="end of our fixed ef curve")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 if slide else 4)
    return fig


def make():
    nums = C.Numbers(ID)
    data, missing, refused = read(nums)
    plt = C.style()
    fig = draw(plt, data, refused)
    files = C.save(fig, ID)
    plt.close(fig)
    caption = CAPTION.format(missing="; ".join(missing) or "none",
                             refused="; ".join(sorted({t for _, t in refused})) or "none")
    return C.Output(ID, "figure", caption, "results/<exp>/baselines/<row>_<t>.json; "
                    "results/<exp>/pareto/<t>_budget_beam.json, curves.csv", nums, files)


if __name__ == "__main__":
    C.main(make)
