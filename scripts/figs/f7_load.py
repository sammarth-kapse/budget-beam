"""F7: load. (a) the recorded quiet run 2 (loaded/<load>_<policy>.json): mean and p99
latency, queue wait included, against offered load, for fixed ef, Budget Beam and Budget
Beam with load control. (b) the real-load records of Nov 21 (realload/run.json, DECISIONS
70): open-loop p99 against load for every method run, every repeat drawn, overloaded runs
marked; capacity per method as an inset (median of the repeats), load control's marked
"not comparable". (a) and (b) are never on one axis."""
from __future__ import annotations

import statistics

from . import common as C

ID = "F7"
LOADED = ("fixed", "budget_beam", "budget_beam+load_control")
REAL = ("fixed", "budget_beam", "budget_beam+load_control", "one_shot", "one_shot_chosen")
REAL_EXPS = ("msmarco1m", "gist1m")
STY = {"fixed": (C.COLOR["fixed"], "o", False), "budget_beam": (C.COLOR["budget_beam"], "o", False),
       "budget_beam+load_control": (C.COLOR["budget_beam"], "s", True),
       "one_shot": (C.COLOR["one_shot"], "o", False),
       "one_shot_chosen": (C.COLOR["one_shot"], "D", True)}
CAPTION = ("Latency under load, queue wait included. (a) Recorded load runs (quiet run 2, "
           "target 0.97, 7 workers, open loop, 3 seeds): mean (dashed) and p99 (solid) "
           "against offered load as a share of fixed ef's capacity; Budget Beam's price is "
           "lowered until its recall on the served requests is at least fixed ef's. (b) "
           "Real-load records (this laptop, engine only, quiet machine, Nov 21; DECISIONS 70): "
           "p99 of every open-loop run against load, one point per repeat, the line through "
           "the median of the repeats; a red ring marks a run the record flags as overloaded. "
           "Inset: capacity with all requests released at once (median of 3 repeats); load "
           "control searches less when the queue is long, so its capacity is not a capacity "
           "at equal recall (\"not comparable\"). {skipped} (a) and (b) are separate runs and "
           "never share an axis.")


def read_loaded(nums):
    data = {}
    for exp in C.EXPS:
        for p in LOADED:
            pts = []
            for load in (0.5, 0.8, 0.95, 1.2, 1.5, 1.8):
                rec = C.load(exp, "loaded", f"{load}_{p}.json")
                for f in ("latency_ms_mean", "latency_ms_p99"):
                    nums.add(f"a.{exp}.{load}.{p}.{f}", rec, f)
                pts.append((load, rec["latency_ms_mean"], rec["latency_ms_p99"]))
            data[exp, p] = pts
    return data


def capacity(rec, nums, exp):
    out = {}
    for m, reps in rec["capacity"].items():
        vals = [c["per_s"] for c in reps]
        med = statistics.median(vals)
        nums.derived(f"b.{exp}.capacity.{m}.median_per_s", med,
                     f"median of capacity.{m}.*.per_s",
                     [(rec, f"capacity.{m}.{i}.per_s") for i in range(len(vals))])
        out[m] = med
    if "fixed" in out and "budget_beam" in out:
        n = len(rec["capacity"]["fixed"])
        k = len(rec["capacity"]["budget_beam"])
        ratio = out["budget_beam"] / out["fixed"]
        nums.derived(f"b.{exp}.capacity.budget_beam_over_fixed", ratio,
                     "median(capacity.budget_beam.*.per_s) / median(capacity.fixed.*.per_s)",
                     [(rec, f"capacity.budget_beam.{i}.per_s") for i in range(k)]
                     + [(rec, f"capacity.fixed.{i}.per_s") for i in range(n)])
    return out


def read_real(nums):
    data, skipped = {}, []
    for exp in REAL_EXPS:
        rec = C.load(exp, "realload", "run.json")
        runs = {}
        for i, r in enumerate(rec["runs"]):
            if r["kind"] != "open_loop":
                continue
            nums.add(f"b.{exp}.open.{r['method']}.{r['load']}.r{r['repeat']}.latency_ms_p99",
                     rec, f"runs.{i}.measures.latency_ms_p99")
            runs.setdefault(r["method"], []).append(
                (r["load"], r["measures"]["latency_ms_p99"], r["measures"]["overloaded"]))
        for m, v in rec["methods"].items():
            if v["status"] != "run":
                skipped.append(f"{C.SHORT[exp]}: {C.LABEL.get(m, m)} not run ({v['reason']})")
        data[exp] = (runs, capacity(rec, nums, exp))
    return data, skipped


def draw_loaded(axes, data):
    for ax, exp in zip(axes, C.EXPS):
        for p in LOADED:
            color, marker, hollow = STY[p]
            pts = data[exp, p]
            xs = [x for x, _, _ in pts]
            ax.plot(xs, [y for _, _, y in pts], color=color, marker=marker,
                    mfc="white" if hollow else color, lw=1.2, ms=3.5)
            ax.plot(xs, [y for _, y, _ in pts], color=color, ls="--", lw=0.9, marker=marker,
                    mfc="white" if hollow else color, ms=2.5, alpha=0.8)
        ax.set_yscale("log")
        C.panel_label(ax, "(a) " + C.SHORT[exp])
    axes[0].set_ylabel("latency ms, log (p99 solid, mean dashed)")


def draw_real(plt, axes, data, slide=False):
    for ax, exp in zip(axes, REAL_EXPS):
        runs, cap = data[exp]
        for m in REAL:
            if m not in runs:
                continue
            color, marker, hollow = STY[m]
            pts = sorted(runs[m])
            loads = sorted({x for x, _, _ in pts})
            med = [statistics.median([y for x, y, _ in pts if x == load]) for load in loads]
            ax.plot(loads, med, color=color, lw=1.2 if not slide else 2.4, alpha=0.85,
                    ls="--" if hollow else "-")
            ax.plot([x for x, _, _ in pts], [y for _, y, _ in pts], marker=marker, ls="none",
                    mec=color, mfc="white" if hollow else color, ms=3.5 if not slide else 8)
            bad = [(x, y) for x, y, o in pts if o]
            if bad:
                ax.plot([x for x, _ in bad], [y for _, y in bad], marker="o", ls="none",
                        mfc="none", mec="red", ms=7 if not slide else 14, mew=0.9)
        ax.set_yscale("log")
        ax.set_ylim(top=1e6)
        C.panel_label(ax, "(b) " + C.EXP_LABEL[exp] + ", real load")
        ax.set_xlabel("offered load / fixed ef's capacity")
        inset = ax.inset_axes([0.06, 0.64, 0.32, 0.3])
        names = [m for m in REAL if m in cap]
        for i, m in enumerate(names):
            color, _, hollow = STY[m]
            if m == "budget_beam+load_control":
                inset.text(i, 0.02, "not\ncomparable", ha="center", va="bottom",
                           fontsize=5 if not slide else 10, color="#555555",
                           transform=inset.get_xaxis_transform())
                continue
            inset.bar(i, cap[m] / 1000, color="white" if hollow else color, edgecolor=color)
        inset.set_xticks(range(len(names)))
        inset.set_xticklabels([{"fixed": "fixed", "budget_beam": "BB",
                                "budget_beam+load_control": "BB+LC", "one_shot": "1-shot",
                                "one_shot_chosen": "cap"}[m] for m in names],
                              fontsize=5 if not slide else 10, rotation=30)
        inset.tick_params(labelsize=5 if not slide else 10)
        inset.set_title("capacity, k req/s", fontsize=5.5 if not slide else 11)
        inset.grid(False)
    axes[0].set_ylabel("p99 latency ms, log (queue wait included)")


def legend(plt, fig, slide=False):
    handles = [plt.Line2D([], [], color=STY[m][0], marker=STY[m][1],
                          mfc="white" if STY[m][2] else STY[m][0],
                          ls="--" if STY[m][2] else "-", label=C.LABEL[m]) for m in REAL]
    handles.append(plt.Line2D([], [], marker="o", mfc="none", mec="red", ls="none",
                              label="overloaded (record's flag)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3)


def make():
    nums = C.Numbers(ID)
    loaded = read_loaded(nums)
    real, skipped = read_real(nums)
    plt = C.style()
    fig = plt.figure(figsize=(7.4, 6.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.25])
    draw_loaded(top.subplots(1, 4, sharey=True), loaded)
    top.supxlabel("offered load / fixed ef's capacity (recorded run, quiet run 2)", fontsize=9)
    draw_real(plt, bottom.subplots(1, 2), real)
    legend(plt, fig)
    files = C.save(fig, ID)
    plt.close(fig)
    with plt.rc_context(C.slide_rc()):
        fig, axes = plt.subplots(1, 2, figsize=(16, 9))
        draw_real(plt, list(axes), real, slide=True)
        legend(plt, fig, slide=True)
        files.append(C.save_slide(fig, ID))
        plt.close(fig)
    caption = CAPTION.format(skipped="; ".join(skipped) + "." if skipped else "")
    return C.Output(ID, "figure", caption, "results/<exp>/loaded/<load>_<policy>.json; "
                    "results/{msmarco1m,gist1m}/realload/run.json", nums, files)


if __name__ == "__main__":
    C.main(make)
