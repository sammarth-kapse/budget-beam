"""F2: where the oracle stops at 0.95 mean recall, as the diagnose records group it:
the share of half-A queries whose oracle stop is the first checkpoint, checkpoints 1 to 3,
4 to 8 and 9 to 18 (diagnose/stops_0.95_budget_beam.json, by_oracle_stop)."""
from __future__ import annotations

from . import common as C

ID = "F2"
CAPTION = ("Where the distance-priced oracle stops at 0.95 mean recall: share of the "
           "calibration queries (half A, counted) whose oracle stop is at the first "
           "checkpoint (L = 16), at checkpoints 1 to 3 (L = 20 to 32), 4 to 8 (L = 40 to 96) "
           "and 9 to 18 (L = 128 to 1024). The `diagnose` records keep these four groups, not "
           "each checkpoint. On the three MS MARCO graphs most queries need nothing past the "
           "first checkpoint ({ms}); on GIST1M the largest group needs checkpoint 9 or later "
           "({gist}).")


def read(nums):
    data = {}
    for exp in C.EXPS:
        rec = C.load(exp, "diagnose", "stops_0.95_budget_beam.json")
        groups = rec["by_oracle_stop"]
        for i, g in enumerate(groups):
            lo, hi = g["oracle_stages"]
            nums.add(f"{exp}.0.95.oracle_stop_{lo}_{hi}.share", rec,
                     f"by_oracle_stop.{i}.share_of_queries")
        data[exp] = [(tuple(g["oracle_stages"]), g["share_of_queries"]) for g in groups]
    return data


def label(lo, hi):
    return "first checkpoint" if lo == hi == 0 else f"checkpoints {lo}–{hi}"


def draw(plt, data, slide=False):
    fig, ax = plt.subplots(figsize=(16, 9) if slide else (6.4, 3.4))
    groups = [g for g, _ in data[C.EXPS[0]]]
    width = 0.2
    shades = ["#D55E00", "#E69F00", "#56B4E9", "#0072B2"]
    for j, exp in enumerate(C.EXPS):
        for i, (g, share) in enumerate(data[exp]):
            x = i + (j - 1.5) * width
            ax.bar(x, share, width * 0.92, color=shades[j],
                   label=C.EXP_LABEL[exp] if i == 0 else None)
            ax.text(x, share + 0.01, f"{share:.2f}", ha="center", va="bottom",
                    fontsize="x-small" if not slide else 13)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([label(*g) for g in groups])
    ax.set_ylabel("share of queries (half A)")
    ax.set_xlabel("where the oracle stops (checkpoint index; L = 16 is index 0)")
    ax.set_ylim(0, 1)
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
    caption = CAPTION.format(
        ms=", ".join(f"{data[e][0][1]:.2f}" for e in C.EXPS[:3]), gist=f"{data['gist1m'][-1][1]:.2f}")
    return C.Output(ID, "figure", caption, "results/<exp>/diagnose/stops_0.95_budget_beam.json",
                    nums, files)


if __name__ == "__main__":
    C.main(make)
