"""F10: where Budget Beam's extra time per distance goes, on the same work as a plain
search (overhead/<t>_all_<part>.json, per_dist_ratio): resuming the search at each
checkpoint, computing the features, calling the model; the total (staged_total) with its
interval. MS MARCO HNSW and GIST1M at 0.95 and 0.97 (quiet run 8)."""
from __future__ import annotations

from . import common as C

ID = "F10"
EXPS = ("msmarco1m", "gist1m")
PARTS = (("resume", "resuming at each checkpoint", "#F0B37E"),
         ("features", "features", "#D55E00"), ("model", "model calls", "#8C3A00"))
CAPTION = ("Budget Beam's time per distance over a plain search's on the same work (every "
           "query ends at Budget Beam's stop list size with the same distances and top-k, "
           "checked), split into resuming the search at each checkpoint, computing the "
           "features and calling the model (paired differences of arms timed in the same "
           "passes; quiet run 8, test queries, at the committed `timed` knobs). The black "
           "marker is the whole difference with its 95% interval: {totals}.")


def read(nums):
    data = {}
    for exp in EXPS:
        for t in C.HEADLINE:
            parts = {}
            for part, _, _ in PARTS + (("staged_total", "", ""),):
                rec = C.load(exp, "overhead", f"{C.tkey(t)}_all_{part}.json")
                parts[part] = C.ratio3(nums.add(f"{exp}.{t}.{part}.per_dist_ratio", rec,
                                                "per_dist_ratio"))
            data[exp, t] = parts
    return data


def draw(plt, data, slide=False):
    fig, ax = plt.subplots(figsize=(16, 9) if slide else (6.0, 3.6))
    ticks = []
    for i, (exp, t) in enumerate((e, t) for e in EXPS for t in C.HEADLINE):
        bottom = 0.0
        for part, label, color in PARTS:
            share = (data[exp, t][part][0] - 1) * 100
            ax.bar(i, share, 0.6, bottom=bottom, color=color, label=label if i == 0 else None)
            bottom += share
        tot = data[exp, t]["staged_total"]
        y, lo, hi = [(v - 1) * 100 for v in tot]
        ax.errorbar([i + 0.36], [y], yerr=[[y - lo], [hi - y]], fmt="o", color="black",
                    ms=4 if not slide else 9, capsize=2, label="total" if i == 0 else None)
        ax.text(i + 0.36, hi + 0.15, f"{tot[0]:.2f}x", ha="center", fontsize="x-small")
        ticks.append(f"{C.SHORT[exp]} at {t:.2f}")
    ax.set_xticks(range(len(ticks)))
    ax.set_xticklabels(ticks)
    ax.set_ylabel("extra time per distance over plain search, %")
    ax.legend(loc="upper right")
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
    totals = "; ".join(f"{C.SHORT[e]} {C.fmt(data[e, t]['staged_total'])} at {t:.2f}"
                       for e in EXPS for t in C.HEADLINE)
    return C.Output(ID, "figure", CAPTION.format(totals=totals),
                    "results/{msmarco1m,gist1m}/overhead/<t>_all_<part>.json", nums, files)


if __name__ == "__main__":
    C.main(make)
