"""F9: what each part of the method is worth, offline on half A in counted distances,
paired against v1 (above 1: fewer distances than v1). (a) the five V2a changes E1 to E5
(variants/<row>/<t>.json, vs_v1); (b) the E8 ablations (ablate/<row>/<t>.json, vs_v1), at
0.95 and 0.97. Every row is drawn; out-of-range rows are marked."""
from __future__ import annotations

from . import common as C

ID = "F9"
VARIANTS = (("e1", "E1 horizon to the last checkpoint"), ("e2", "E2 monotone map"),
            ("e3", "E3 scale-free distance features"), ("e4", "E4 checkpoints from L = 10"),
            ("e5", "E5 100 x 31 gain model"))
E8 = (("h1", "horizons (1)"), ("h12", "horizons (1, 2)"), ("h124", "horizons (1, 2, 4)"),
      ("h8", "horizons (8)"), ("no_distance", "no distance features"),
      ("no_change", "no change features"), ("no_frontier", "no frontier features"),
      ("no_progress", "no progress features"), ("only_progress", "only progress features"),
      ("frozen_first", "features frozen at the first checkpoint"),
      ("n500", "500 training queries"), ("n1000", "1,000 training queries"),
      ("n2000", "2,000 training queries"), ("n5000", "5,000 training queries"),
      ("n10000", "10,000 training queries"), ("m10x7", "model 10 x 7"),
      ("m30x7", "model 30 x 7"), ("m60x15", "model 60 x 15"), ("coarse", "coarse grid"),
      ("fine", "fine grid"), ("floor50", "recall floor 0.5"), ("floor70", "recall floor 0.7"),
      ("floor90", "recall floor 0.9"), ("seed1", "seed 1"), ("seed2", "seed 2"),
      ("seed3", "seed 3"), ("seed4", "seed 4"))
CAPTION = ("What each part of Budget Beam is worth, offline on the calibration queries "
           "(half A), in counted distances: v1's distances over the row's at exactly the "
           "target, paired, 95% intervals (above 1: the change needs fewer distances than "
           "v1). (a) The five V2a changes (E1 to E5). (b) The E8 ablations, v1 with one "
           "thing changed, at 0.95 (filled) and 0.97 (hollow). One seed except the seed rows; "
           "nothing timed; never a headline. × marks a row out of range at that target.")


def read(nums):
    data = {}
    for exp in C.EXPS:
        for folder, rows in (("variants", VARIANTS), ("ablate", E8)):
            for row, _ in rows:
                for t in C.HEADLINE:
                    rec = C.load(exp, folder, row, f"{C.tkey(t)}.json")
                    r = C.ratio3(rec["vs_v1"]) if rec["target_in_range"] else None
                    if r is not None:
                        nums.add(f"{folder}.{exp}.{row}.{t}.vs_v1", rec, "vs_v1",
                                 C.rule_verdict(r))
                    data[folder, exp, row, t] = r
    return data


def draw(plt, data):
    fig = plt.figure(figsize=(7.4, 10.5))
    top, bottom = fig.subfigures(2, 1, height_ratios=[len(VARIANTS) + 3, len(E8) + 3])
    for sub, folder, rows, tag in ((top, "variants", VARIANTS, "(a)"),
                                   (bottom, "ablate", E8, "(b)")):
        axes = sub.subplots(1, 4, sharey=True)
        for ax, exp in zip(axes, C.EXPS):
            for i, (row, _) in enumerate(rows):
                y = len(rows) - 1 - i
                for t, dy, hollow in ((0.95, 0.15, False), (0.97, -0.15, True)):
                    r = data[folder, exp, row, t]
                    if r is None:
                        ax.plot([1.0], [y + dy], marker="x", color="#888888", ms=4)
                        continue
                    color = C.COLOR["budget_beam"]
                    if r[1] is not None:
                        ax.errorbar([r[0]], [y + dy], xerr=[[r[0] - r[1]], [r[2] - r[0]]],
                                    fmt="none", ecolor=color, elinewidth=0.9, capsize=1.5)
                    ax.plot([r[0]], [y + dy], marker="o", ms=3.2, ls="none", mec=color,
                            mfc="white" if hollow or r[1] is None else color)
            ax.axvline(1.0, color="#777777", lw=0.8, ls=":")
            ax.set_yticks(range(len(rows)))
            ax.set_yticklabels([label for _, label in reversed(rows)], fontsize=6.5)
            C.panel_label(ax, f"{tag} {C.SHORT[exp]}")
            ax.tick_params(axis="x", labelsize=6.5)
        sub.supxlabel("v1's distances / the row's (paired, half A)", fontsize=8)
    handles = [plt.Line2D([], [], color=C.COLOR["budget_beam"], marker="o", ls="none",
                          label="at 0.95"),
               plt.Line2D([], [], color=C.COLOR["budget_beam"], marker="o", mfc="white",
                          ls="none", label="at 0.97"),
               plt.Line2D([], [], color="#888888", marker="x", ls="none",
                          label="out of range")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3)
    return fig


def make():
    nums = C.Numbers(ID)
    data = read(nums)
    plt = C.style()
    fig = draw(plt, data)
    files = C.save(fig, ID)
    plt.close(fig)
    return C.Output(ID, "figure", CAPTION, "results/<exp>/variants/<e>/<t>.json; "
                    "results/<exp>/ablate/<row>/<t>.json (vs_v1)", nums, files)


if __name__ == "__main__":
    C.main(make)
