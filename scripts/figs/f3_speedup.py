"""F3: time speedup over the fastest plain search at exactly equal mean recall, 0.90 to
0.99, for Budget Beam, one-shot, recall-target and patience (pareto/<t>_<policy>.json,
time_speedup). Out-of-range targets are labelled gaps; no interval is a hollow marker."""
from __future__ import annotations

from . import common as C

ID = "F3"
POLICIES = ("budget_beam", "one_shot", "recall_target", "patience")
MARK = {"budget_beam": "o", "one_shot": "s", "recall_target": "^", "patience": "v"}
CAPTION = ("Time speedup over the fastest plain search at exactly equal mean recall, at "
           "0.90 to 0.99, for Budget Beam and the three default stopping rules re-implemented "
           "on the same kernel (quiet run 3, `pareto`). Bars are 95% bootstrap intervals over "
           "passes and test queries; a hollow marker has no interval (the curve misses the "
           "target in more than 2.5% of draws); \"out of range\" marks a target the rule's "
           "knobs do not reach on the test queries.")


def read(nums: C.Numbers) -> dict:
    out = {}
    for exp in C.EXPS:
        for t in C.TARGETS:
            for p in POLICIES:
                rec = C.load(exp, "pareto", f"{C.tkey(t)}_{p}.json")
                r = C.ratio3(rec["time_speedup"]) if rec["target_in_range"] else None
                if r is not None:
                    nums.add(f"{exp}.{t}.{p}.time_speedup", rec, "time_speedup",
                             C.rule_verdict(r))
                out[exp, t, p] = r
    return out


def draw(plt, data, slide: bool = False):
    fig, axes = C.panels(plt, 4, figsize=(16, 9) if slide else (7.2, 5.4), sharey=True)
    offs = C.offsets(len(POLICIES), 0.13)
    ms = 9 if slide else 4.5
    for ax, exp in zip(axes, C.EXPS):
        for p, dx in zip(POLICIES, offs):
            xs = [i for i, t in enumerate(C.TARGETS) if data[exp, t, p] is not None]
            ax.plot([i + dx for i in xs], [data[exp, C.TARGETS[i], p][0] for i in xs],
                    color=C.COLOR[p], lw=1.8 if p == "budget_beam" else 0.9, alpha=0.8)
            for i, t in enumerate(C.TARGETS):
                r = data[exp, t, p]
                if r is None:
                    C.out_of_range(ax, i + dx, C.COLOR[p], size=ms + 1)
                    continue
                C.interval_point(ax, i + dx, r, C.COLOR[p], MARK[p], size=ms)
        ax.axhline(1.0, color="#777777", lw=0.8, ls=":")
        C.panel_label(ax, C.EXP_LABEL[exp])
        C.target_axis(ax, label=ax in axes[2:])
    fig.supylabel(C.AXIS_TIME, fontsize=20 if slide else 9)
    handles = [plt.Line2D([], [], color=C.COLOR[p], marker=MARK[p], ls="-", label=C.LABEL[p])
               for p in POLICIES]
    handles += [plt.Line2D([], [], color="#555555", marker="o", mfc="white", ls="none",
                           label="no interval"),
                plt.Line2D([], [], color="#555555", marker="x", ls="none",
                           label="out of range (no knob reaches the target)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3 if slide else 6)
    return fig


def make() -> C.Output:
    nums = C.Numbers(ID)
    data = read(nums)
    plt = C.style()
    fig = draw(plt, data)
    files = C.save(fig, ID)
    plt.close(fig)
    with plt.rc_context(C.slide_rc()):
        fig = draw(plt, data, slide=True)
        files.append(C.save_slide(fig, ID))
        plt.close(fig)
    return C.Output(ID, "figure", CAPTION, "results/<exp>/pareto/<t>_<policy>.json", nums,
                    files)


if __name__ == "__main__":
    C.main(make)
