"""F8: share of the oracle's saving over fixed ef that each rule captures, in distances,
at 0.95 and 0.97: Budget Beam and one-shot on the test queries (pareto/<t>_<p>.json,
oracle_share_dist, with intervals); Budget Beam's rule given the true gain (diagnose/
rules_<t>_bb_true_gain.json, half A); the IMP-A bounds bb_exact and bb_done (ablate/<row>/
<t>.json, half A), labelled "bound"."""
from __future__ import annotations

from . import common as C

ID = "F8"
BARS = (("budget_beam", "Budget Beam", C.COLOR["budget_beam"], False),
        ("one_shot", "one-shot", C.COLOR["one_shot"], False),
        ("bb_true_gain", "rule given the true gain (half A)", "#F0B37E", False),
        ("bb_exact", "bound: stop once exact (half A)", "#777777", True),
        ("bb_done", "bound: stop once finished (half A)", "#BBBBBB", True))
CAPTION = ("Share of the oracle's saving over fixed ef that each rule captures, in counted "
           "distances, at 0.95 and 0.97 mean recall: (fixed - rule) / (fixed - oracle). "
           "Budget Beam and one-shot are read on the test queries (quiet run 3, 95% "
           "intervals). The other three are read on the calibration queries (half A), point "
           "estimates for the true-gain rule: Budget Beam's rule given the true future gain "
           "instead of its prediction (`diagnose`), and two bounds that see the query's true "
           "recall and stop it once it is exact or finished (IMP-A, labelled \"bound\"; "
           "never results).")


def read(nums):
    data = {}
    for exp in C.EXPS:
        for t in C.HEADLINE:
            k = C.tkey(t)
            row = {}
            for p in ("budget_beam", "one_shot"):
                rec = C.load(exp, "pareto", f"{k}_{p}.json")
                row[p] = C.ratio3(nums.add(f"{exp}.{t}.{p}.oracle_share_dist", rec,
                                           "oracle_share_dist"))
            rec = C.load(exp, "diagnose", f"rules_{k}_bb_true_gain.json")
            row["bb_true_gain"] = C.ratio3(nums.add(f"{exp}.{t}.bb_true_gain.oracle_share",
                                                    rec, "oracle_share"))
            for b in ("bb_exact", "bb_done"):
                rec = C.load(exp, "ablate", b, f"{k}.json")
                row[b] = C.ratio3(nums.add(f"{exp}.{t}.{b}.oracle_share_dist", rec,
                                           "oracle_share_dist"))
            data[exp, t] = row
    return data


def draw(plt, data, slide=False):
    fig, axes = C.panels(plt, 4, figsize=(16, 9) if slide else (7.4, 5.2), sharey=True)
    width = 0.16
    for ax, exp in zip(axes, C.EXPS):
        for i, t in enumerate(C.HEADLINE):
            for j, (key, label, color, hatch) in enumerate(BARS):
                r = data[exp, t][key]
                x = i + (j - 2) * width
                if r is None:
                    C.out_of_range(ax, x, color)
                    continue
                ax.bar(x, r[0], width * 0.9, color=color, hatch="///" if hatch else None,
                       edgecolor="white" if hatch else color, lw=0,
                       label=label if i == 0 else None)
                if r[1] is not None and r[2] is not None:
                    ax.errorbar([x], [r[0]], yerr=[[r[0] - r[1]], [r[2] - r[0]]], fmt="none",
                                ecolor="#333333", elinewidth=0.8, capsize=1.5)
                top = r[2] if r[2] is not None else r[0]
                ax.text(x, top + 0.02, f"{r[0]:.2f}", ha="center", va="bottom",
                        fontsize="xx-small", rotation=90)
        ax.set_xticks(range(len(C.HEADLINE)))
        ax.set_xticklabels([f"at {t:.2f}" for t in C.HEADLINE])
        ax.set_ylim(0, 1.2)
        ax.axhline(1.0, color="black", ls="--", lw=0.8)
        C.panel_label(ax, C.EXP_LABEL[exp])
    for ax in axes[::2]:
        ax.set_ylabel("share of the oracle's saving (distances)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    return fig


def make():
    nums = C.Numbers(ID)
    data = read(nums)
    plt = C.style()
    fig = draw(plt, data)
    files = C.save(fig, ID)
    plt.close(fig)
    with plt.rc_context(C.slide_rc()):
        fig = draw(plt, data, True)
        files.append(C.save_slide(fig, ID))
        plt.close(fig)
    return C.Output(ID, "figure", CAPTION, "results/<exp>/pareto/<t>_{budget_beam,one_shot}.json;"
                    " diagnose/rules_<t>_bb_true_gain.json; ablate/{bb_exact,bb_done}/<t>.json",
                    nums, files)


if __name__ == "__main__":
    C.main(make)
