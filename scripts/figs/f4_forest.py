"""F4: Budget Beam against its rivals, paired, in time, at every graph and target.
Filled: the best default rule (pareto/vs_rule_<t>_seconds). Hollow circle: one-shot at
the cap tuned_caps chose per target (tuned/caps_timed/v1_vs_one_shot_chosen_<t>_seconds).
Hollow diamond: the best one-shot found (v1_vs_one_shot_best_<t>_seconds); where it was
not timed (another grid), its counted pair (tuned/best/..._ndist), labelled "counted"."""
from __future__ import annotations

from . import common as C
from . import pairs as P

ID = "F4"
CAPTION = ("Budget Beam against each rival at exactly equal mean recall, paired, in time "
           "(rival's time over Budget Beam's: above 1 Budget Beam is faster), with 95% "
           "intervals. Filled: the best default rule at that target (quiet run 3). Hollow "
           "circle: one-shot at the cap chosen per target on the calibration queries (tuned, "
           "quiet runs 7 and 8). Hollow diamond: the best one-shot found among 208 candidates "
           "on the calibration queries (tuned, quiet runs 7 and 8); grey diamonds marked "
           "\"counted\" are counted distances where that rule uses another grid and was not "
           "timed. Each pair comes from its own run. Text at the right of a row says why a "
           "marker is missing.")
ROWS = (("default", "o", False), ("chosen", "o", True), ("best", "D", True))
COLORS = {"default": "#222222", "chosen": C.COLOR["one_shot"], "best": C.COLOR["one_shot"],
          "best_counted": "#888888"}


def read(nums):
    data = {}
    for exp in C.EXPS:
        for t in C.TARGETS:
            cells = {"default": P.default(exp, t, nums), "chosen": P.chosen(exp, t, nums),
                     "best": P.best(exp, t, nums)}
            if cells["best"].status.startswith("not timed (grid"):
                cells["best_counted"] = P.best_counted(exp, t, nums)
            data[exp, t] = cells
    return data


def draw(plt, data, slide=False):
    fig, axes = C.panels(plt, 4, figsize=(16, 9) if slide else (7.4, 7.0), sharey=True)
    ms = 9 if slide else 4.5
    for ax, exp in zip(axes, C.EXPS):
        for i, t in enumerate(C.TARGETS):
            y0 = len(C.TARGETS) - 1 - i
            notes = []
            for j, (kind, marker, hollow) in enumerate(ROWS):
                y = y0 + (1 - j) * 0.25
                cell = data[exp, t][kind]
                if kind == "best" and "best_counted" in data[exp, t]:
                    counted = data[exp, t]["best_counted"]
                    if counted and counted.ratio:
                        _h(ax, y, counted.ratio, COLORS["best_counted"], "D", True, ms)
                        ax.annotate("counted", (counted.ratio[0], y), xytext=(4, -1),
                                    textcoords="offset points", fontsize="x-small",
                                    color="#666666", va="center")
                        continue
                if cell.ratio is None:
                    notes.append(f"{_short(kind)}: {cell.status}")
                    continue
                _h(ax, y, cell.ratio, COLORS[kind], marker, hollow, ms)
            if notes and not slide:
                ax.text(1.01, y0, "\n".join(notes), transform=ax.get_yaxis_transform(),
                        fontsize=5.2, va="center", ha="left", color="#666666")
        ax.axvline(1.0, color="#777777", lw=0.8, ls=":")
        ax.set_yticks(range(len(C.TARGETS)))
        ax.set_yticklabels([f"{t:.2f}" for t in reversed(C.TARGETS)])
        ax.set_xscale("log")
        ax.set_xlim(0.78, 1.32)
        ax.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
        ax.set_xticklabels(["0.8", "0.9", "1.0", "1.1", "1.2", "1.3"])
        ax.minorticks_off()
        C.panel_label(ax, C.EXP_LABEL[exp])
    for ax in axes[2:]:
        ax.set_xlabel("rival's time / Budget Beam's (paired)")
    for ax in axes[::2]:
        ax.set_ylabel("target mean recall")
    handles = [plt.Line2D([], [], color=COLORS["default"], marker="o", ls="none",
                          label="best default rule"),
               plt.Line2D([], [], color=COLORS["chosen"], marker="o", mfc="white", ls="none",
                          label="one-shot, per-target cap (tuned)"),
               plt.Line2D([], [], color=COLORS["best"], marker="D", mfc="white", ls="none",
                          label="best one-shot found (tuned)"),
               plt.Line2D([], [], color=COLORS["best_counted"], marker="D", mfc="white",
                          ls="none", label="best one-shot, counted (not timed)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=2 if slide else 4)
    return fig


def _short(kind):
    return {"default": "default", "chosen": "cap", "best": "best"}[kind]


def _h(ax, y, r, color, marker, hollow, ms):
    face = "white" if hollow or r[1] is None else color
    if r[1] is not None and r[2] is not None:
        ax.errorbar([r[0]], [y], xerr=[[r[0] - r[1]], [r[2] - r[0]]], fmt="none",
                    ecolor=color, elinewidth=1.1, capsize=2)
    ax.plot([r[0]], [y], marker=marker, ls="none", mfc=face, mec=color, ms=ms, mew=1.3)
    if r[1] is None:
        ax.annotate("no interval", (r[0], y), xytext=(5, 0), textcoords="offset points",
                    fontsize="xx-small", color="#666666", va="center")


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
    return C.Output(ID, "figure", CAPTION, "results/<exp>/pareto/vs_rule_<t>_seconds.json; "
                    "results/<exp>/tuned/caps_timed/v1_vs_one_shot_{chosen,best}_<t>_seconds.json;"
                    " results/<exp>/tuned/best/v1_vs_one_shot_best_<t>_ndist.json", nums, files)


if __name__ == "__main__":
    C.main(make)
