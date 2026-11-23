"""F6: service-time p50, p95 and p99 at 0.95 and 0.97, each at exactly the target mean
recall, grouped by the run that timed them (milliseconds compare only within one run):
quiet run 3 (pareto/: fixed ef, Budget Beam, one-shot), quiet run 5 (tuned/pareto/:
fixed ef, Budget Beam, one-shot with cap 256) and quiet run 7 or 8 (tuned/caps_timed/:
fixed ef, Budget Beam, one-shot at its per-target cap). Tuned rows hollow."""
from __future__ import annotations

from matplotlib.ticker import FormatStrFormatter, LogLocator, NullLocator

from . import common as C

ID = "F6"
QS = (("p50", "o"), ("p95", "s"), ("p99", "^"))
CAPTION = ("Service time at exactly 0.95 and 0.97 mean recall on the test queries: median "
           "(circle), 95th (square) and 99th percentile (triangle), single thread, no "
           "queueing. Each group is one quiet-machine run, with fixed ef and Budget Beam "
           "timed in the same passes as the rival; milliseconds compare only within a group. "
           "Tuned rows (one-shot with cap 256; one-shot at the cap chosen per target on the "
           "calibration queries) are hollow. Percentiles have no intervals. {p99}")


def groups(exp: str, t: float) -> list:
    """[(group label, [(method, record, tuned)])]."""
    k = C.tkey(t)
    pareto = ("quiet run 3", [(m, C.load(exp, "pareto", f"{k}_{m}.json"), False)
                              for m in ("fixed", "budget_beam", "one_shot")])
    tuned = ("quiet run 5 (tuned)", [(m, C.load(exp, "tuned", "pareto", f"{k}_{m}.json"),
                                      m == "one_shot_cap256")
                                     for m in ("fixed", "budget_beam", "one_shot_cap256")])
    pair = C.load(exp, "tuned", "caps_timed", f"v1_vs_one_shot_chosen_{k}_seconds.json")
    rows = [(m, C.load(exp, "tuned", "caps_timed", f"{k}_{m}.json"), False)
            for m in ("fixed", "budget_beam")]
    if pair["status"] == "timed" and pair["rival"]:
        rows.append(("one_shot_chosen",
                     C.load(exp, "tuned", "caps_timed", f"{k}_{pair['rival']}.json"), True))
    else:
        choice = C.load(exp, "tuned", "caps", f"choice_{k}_one_shot.json")
        rows.append(("one_shot_chosen", f"{pair['status']} (cap {choice['chosen_cap']})", True))
    caps = (f"quiet run {C.CAPS_TIMED_RUN[exp]} (tuned)", rows)
    return [pareto, tuned, caps]


def read(nums):
    data = {}
    for exp in C.EXPS:
        for t in C.HEADLINE:
            gs = groups(exp, t)
            for g, rows in gs:
                tag = g.split(" (")[0].replace(" ", "_")
                for m, rec, _ in rows:
                    if isinstance(rec, str) or not rec["target_in_range"]:
                        continue
                    for q, _ in QS:
                        nums.add(f"{exp}.{t}.{tag}.{m}.svc_ms_{q}", rec,
                                 f"svc_ms_{q}_at_target")
            data[exp, t] = gs
    return data


def color(m):
    return C.COLOR["one_shot" if m.startswith("one_shot") else m]


def draw(plt, data):
    fig, axes = plt.subplots(4, 2, figsize=(7.4, 9.6), sharey="row")
    for i, exp in enumerate(C.EXPS):
        for j, t in enumerate(C.HEADLINE):
            ax = axes[i][j]
            x, ticks, labels = 0, [], []
            for g, rows in data[exp, t]:
                start = x
                for m, rec, tuned in rows:
                    if isinstance(rec, str):
                        ax.text(x, 0.5, rec, transform=ax.get_xaxis_transform(), rotation=90,
                                ha="center", va="center", fontsize="xx-small", color="#555555")
                    elif rec["target_in_range"]:
                        for q, mk in QS:
                            ax.plot([x], [rec[f"svc_ms_{q}_at_target"]], marker=mk, ls="none",
                                    mec=color(m), mfc="white" if tuned else color(m), ms=4.5)
                    else:
                        C.out_of_range(ax, x, color(m))
                    ticks.append(x)
                    labels.append({"fixed": "fixed", "budget_beam": "BB", "one_shot": "1-shot",
                                   "one_shot_cap256": "cap 256",
                                   "one_shot_chosen": "per-target cap"}[m])
                    x += 1
                ax.text((start + x - 1) / 2, 1.0, g, transform=ax.get_xaxis_transform(),
                        ha="center", va="bottom", fontsize="xx-small", color="#555555")
                ax.axvline(x - 0.5, color="#cccccc", lw=0.6)
                x += 0.4
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels, rotation=40, ha="right", fontsize="x-small")
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2g"))
            ax.yaxis.set_minor_locator(NullLocator())
            if j == 0:
                ax.set_ylabel("service ms (log)")
                ax.text(-0.28, 0.5, C.SHORT[exp], transform=ax.transAxes, rotation=90,
                        va="center", ha="center", fontweight="bold", fontsize="small")
            if i == 0:
                ax.text(0.5, 1.12, f"at {t:.2f} mean recall", transform=ax.transAxes,
                        ha="center", fontsize="small", fontweight="bold")
    handles = [plt.Line2D([], [], color="#444444", marker=mk, ls="none", label=q)
               for q, mk in QS]
    handles.append(plt.Line2D([], [], color="#444444", marker="o", mfc="white", ls="none",
                              label="tuned row (hollow)"))
    handles.append(plt.Line2D([], [], color="#444444", marker="x", ls="none",
                              label="out of range"))
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig


def _p99(rows, method):
    rec = next(r for m, r, _ in rows if m == method)
    return rec["svc_ms_p99_at_target"]


def make():
    nums = C.Numbers(ID)
    data = read(nums)
    plt = C.style()
    fig = draw(plt, data)
    files = C.save(fig, ID)
    plt.close(fig)
    above = [(e, t, g) for (e, t), gs in data.items() for g, rows in gs
             if _p99(rows, "budget_beam") > _p99(rows, "fixed")]
    total = sum(len(gs) for gs in data.values())
    p99 = (f"Budget Beam's p99 is above fixed ef's in {len(above)} of {total} groups "
           "(same run, same target).")
    return C.Output(ID, "figure", CAPTION.format(p99=p99), "results/<exp>/pareto/, tuned/pareto/, "
                    "tuned/caps_timed/ <t>_<row>.json (svc_ms_p50/p95/p99_at_target)", nums,
                    files)


if __name__ == "__main__":
    C.main(make)
