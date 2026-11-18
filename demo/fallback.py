"""A static fallback of the demo screen, drawn from the export's JSON only.

    python -m demo.fallback --exp msmarco1m --target 0.95

Reads $BUDGET_BEAM_DATA/demo/<exp>.json and writes
$BUDGET_BEAM_DATA/demo/fallback_<exp>_<target>.png. It imports no part of the
core: every number on it is in the JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from .encode import decode_path  # noqa: E402

BB, FIXED, ONE_SHOT, ORACLE = "#D55E00", "#0072B2", "#009E73", "black"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
STRIP_KEY = ("decision strips: one square per Budget Beam checkpoint; filled = best predicted "
             "gain per distance >= price (continue), open = below (stop), black edge = its "
             "stop, faded = not reached")
CAPTION = "illustration: counted replays of held-out queries; not a reported result"
PANELS = ("typical", "hard", "loss")


def data_dir() -> Path:
    return Path(os.environ.get("BUDGET_BEAM_DATA", "data"))


def _ratio(ratio) -> str:
    if ratio is None:
        return "no value"
    est, lo, hi = ratio
    return f"{est:.2f}x" + (" (no interval)" if lo is None else f" [{lo:.2f}, {hi:.2f}]")


def recorded_lines(rec: dict) -> list[str]:
    """The copied records as text; formatting only, nothing computed."""
    def made(r):
        return f"made at {r.get('git_sha')}, committed in {r.get('committed_in')}"
    lines = []
    p = rec["pareto_budget_beam"]
    lines.append("pareto: none" if p["path"] == "none" else
                 f"pareto, time over the fastest plain search ({p.get('baseline')}): "
                 f"{_ratio(p.get('time_speedup'))}  [{made(p)}]")
    v = rec["pareto_vs_rule_seconds"]
    lines.append("vs best other rule: none" if v["path"] == "none" else
                 f"vs best other rule ({v.get('rival')}), time: {_ratio(v.get('ratio'))}, "
                 f"{v.get('verdict')}  [{made(v)}]")
    c = rec["tuned_pairs_v1_vs_one_shot_cap256_seconds"]
    lines.append("vs one_shot_cap256: none" if c["path"] == "none" else
                 f"vs one_shot_cap256 (tuned rival), time: {_ratio(c.get('ratio'))}, "
                 f"{c.get('verdict')}  [{made(c)}]")
    s = rec["caps_timed_v1_vs_one_shot_chosen_seconds"]
    lines.append("vs one_shot at its chosen cap: none" if s["path"] == "none" else
                 f"vs one_shot at its half-A cap ({s.get('chosen_cap')}), time: "
                 f"{_ratio(s.get('ratio'))}, {s.get('verdict')}  [{made(s)}]")
    b = rec["caps_timed_v1_vs_one_shot_best_seconds"]
    if b["path"] == "none":
        lines.append("vs one_shot_best: none")
    elif b.get("ratio") is None:
        lines.append(f"vs one_shot_best ({b.get('best_row')}, cap {b.get('best_cap')}): "
                     f"{b.get('best_status')}  [{made(b)}]")
    else:
        lines.append(f"vs one_shot_best (tuned: {b.get('best_row')}, cap {b.get('best_cap')}), "
                     f"time: {_ratio(b.get('ratio'))}, {b.get('verdict')}  [{made(b)}]")
    return lines


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def path_panel(ax, strip, doc: dict, key: str, name: str, chosen) -> None:
    _style(ax)
    if chosen is None:
        ax.text(0.5, 0.5, f"no {name} query: Budget Beam needed no more distances and\n"
                "reached no lower recall than fixed ef on any exported query",
                ha="center", va="center", color=INK, fontsize=9, transform=ax.transAxes)
        ax.set_title(name, loc="left", color=INK, fontsize=11)
        strip.set_axis_off()
        return
    q, k = doc["queries"][chosen["position"]], doc["meta"]["k"]
    path, rules, oracle = decode_path(q["path"]), q["rules"][key], q["oracle"][key]
    stops = [rules[r]["dist"] for r in ("fixed", "budget_beam", "one_shot")] + [oracle["dist"]]
    right = max(stops) * 1.25
    ax.step(path["ndist"], path["hits"] / k, where="post", color=MUTED, linewidth=1.5,
            label="plain search at every list size")
    marks = (("fixed", FIXED, "o", "-", "fixed ef"), ("budget_beam", BB, "D", "-", "Budget Beam"),
             ("one_shot", ONE_SHOT, "^", "-", "one-shot"))
    for rule, colour, marker, style, label in marks:
        r = rules[rule]
        ax.axvline(r["dist"], color=colour, linewidth=1.5, linestyle=style)
        ax.plot(r["dist"], r["recall"], marker=marker, color=colour, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, linestyle="none",
                label=f"{label}: L {r['stop']}, {r['dist']:,} dist, recall {r['recall']:.2f}")
    ax.axvline(oracle["dist"], color=ORACLE, linewidth=1.2, linestyle="--",
               label=f"oracle: L {oracle['stop']}, {oracle['dist']:,} dist, "
                     f"recall {oracle['recall']:.2f}")
    lo, hi = sorted((rules["fixed"]["dist"], rules["budget_beam"]["dist"]))
    saved = rules["budget_beam"]["dist"] <= rules["fixed"]["dist"]
    ax.axvspan(lo, hi, facecolor="none", edgecolor=BB, hatch="///" if saved else "xxx",
               linewidth=0, alpha=0.45)
    note = f"{'saved' if saved else 'extra'} {hi - lo:,} dist"
    if rules["budget_beam"]["recall"] < rules["fixed"]["recall"]:
        note += (f"; recall {rules['budget_beam']['recall']:.2f} vs fixed ef's "
                 f"{rules['fixed']['recall']:.2f}")
    ax.text((lo + hi) / 2, 1.0, note, ha="center", va="top", fontsize=8, color=INK, transform=ax.get_xaxis_transform(),
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlim(0, right)
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("recall@k (tie-aware)", color=INK, fontsize=9)
    ax.set_title(f"{name}: query {q['test_index']}", loc="left", color=INK, fontsize=11,
                 pad=44)
    ax.text(0, 1.02, "\n".join(textwrap.wrap(f"rule: {chosen['rule']}", 80)),
            transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
    ax.legend(loc="center right", fontsize=7, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.9, labelcolor=INK)
    decision_strip(strip, q, doc, key, right)


def decision_strip(strip, q: dict, doc: dict, key: str, right: float) -> None:
    _style(strip)
    strip.grid(False)
    grid, codes = doc["meta"]["grid"], q["decisions"][key]
    stop = q["rules"][key]["budget_beam"]["stop"]
    for s, (dist, code) in enumerate(zip(q["checkpoints"]["dist"], codes)):
        if code == "-" or dist > right:
            continue
        reached = grid[s] <= stop
        strip.plot(dist, 0, marker="s", markersize=8, linestyle="none",
                   markerfacecolor=BB if code == "1" else "white",
                   markeredgecolor=INK if grid[s] == stop else BB,
                   markeredgewidth=1.6 if grid[s] == stop else 1.0,
                   alpha=1.0 if reached else 0.3)
    strip.set_xlim(0, right)
    strip.set_ylim(-1, 1)
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.set_xlabel("distance computations", color=INK, fontsize=9)
    strip.set_title("Budget Beam's decision at each checkpoint", loc="left", fontsize=8,
                    color=MUTED)


def scatter(ax, doc: dict, key: str) -> None:
    _style(ax)
    fixed = np.array([q["rules"][key]["fixed"]["dist"] for q in doc["queries"]], float)
    bb = np.array([q["rules"][key]["budget_beam"]["dist"] for q in doc["queries"]], float)
    rf = np.array([q["rules"][key]["fixed"]["recall"] for q in doc["queries"]])
    rb = np.array([q["rules"][key]["budget_beam"]["recall"] for q in doc["queries"]])
    loss = (bb > fixed) | (rb < rf)
    span = [min(fixed.min(), bb.min()) * 0.8, max(fixed.max(), bb.max()) * 1.25]
    ax.plot(span, span, color=MUTED, linewidth=1, linestyle="--", label="equal distances")
    ax.scatter(fixed[~loss], bb[~loss], s=14, color=BB, alpha=0.55, linewidths=0,
               label=f"fewer or equal distances, recall not lower ({(~loss).sum()})")
    ax.scatter(fixed[loss], bb[loss], s=26, color=BB, marker="x", linewidths=1.2,
               label=f"loss: more distances or lower recall ({loss.sum()})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
        axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlim(span)
    ax.set_ylim(span)
    ax.set_xlabel("fixed ef: distance computations", color=INK, fontsize=9)
    ax.set_ylabel("Budget Beam: distance computations", color=INK, fontsize=9)
    ax.set_title(f"{doc['meta']['n']} held-out queries, one point each", loc="left",
                 color=INK, fontsize=11)
    ax.legend(loc="lower right", fontsize=7, frameon=True, facecolor="white",
              edgecolor="none", framealpha=0.9, labelcolor=INK)


def sample_lines(doc: dict, key: str) -> list[str]:
    agg = doc["targets"][key]["aggregates"]
    gap = agg["budget_beam"]["recall_gap_vs_fixed"]
    return [f"these {doc['meta']['n']} queries at the half-A knobs (not a result):",
            f"  mean recall: fixed ef {agg['fixed']['recall_mean']:.4f}, Budget Beam "
            f"{agg['budget_beam']['recall_mean']:.4f}, one-shot "
            f"{agg['one_shot']['recall_mean']:.4f}",
            f"  Budget Beam's gap: {gap * 100:+.2f} points "
            f"({'matched' if agg['budget_beam']['matched'] else 'NOT matched'}: offline's "
            "0.5-point rule)",
            f"  fixed ef's distances over Budget Beam's: "
            f"{_ratio(agg['budget_beam']['dist_ratio_over_fixed'])}",
            "  at unequal recall a distance ratio is not a saving;",
            "  the equal-recall numbers are the recorded ones (left)"]


def draw(doc: dict, target: str, out: Path) -> Path:
    if target not in doc["targets"]:
        raise SystemExit(f"target {target} is not in the export ({list(doc['targets'])})")
    t, meta = doc["targets"][target], doc["meta"]
    fig = plt.figure(figsize=(22, 11), facecolor="white")
    spec = fig.add_gridspec(3, 4, height_ratios=[6, 0.8, 1.9], hspace=0.6, wspace=0.28)
    for column, name in enumerate(PANELS):
        ax, strip = fig.add_subplot(spec[0, column]), fig.add_subplot(spec[1, column])
        path_panel(ax, strip, doc, target, name, t["picks"][name])
    scatter(fig.add_subplot(spec[0:2, 3]), doc, target)
    text = fig.add_subplot(spec[2, :])
    text.set_axis_off()
    lines = [f"recorded at {target} (copied from committed records; half B, timed):"]
    lines += ["  " + line for line in recorded_lines(t["recorded"])]
    text.text(0, 1, "\n".join(lines), va="top", fontsize=9, color=INK, family="monospace")
    text.text(0.66, 1, "\n".join(sample_lines(doc, target)), va="top", fontsize=9, color=INK,
              family="monospace")
    text.text(0, 0.05, STRIP_KEY, fontsize=8, color=MUTED)
    fig.suptitle(f"{meta['experiment']} ({meta['graph']['kind']}, N = {meta['n_base']:,}, "
                 f"d = {meta['dim']}, k = {meta['k']}): target {target}, half-A knobs, "
                 f"price {t['price']:.3g}", x=0.06, ha="left", color=INK, fontsize=13)
    fig.text(0.06, 0.015, CAPTION, fontsize=10, color=INK, style="italic")
    fig.text(0.99, 0.015, f"export made at {meta['git_sha']}"
             f"{' (dirty)' if meta['git_dirty'] else ''}; {meta['statement']}",
             fontsize=8, color=MUTED, ha="right")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", required=True)
    parser.add_argument("--target", type=float, default=0.95)
    args = parser.parse_args(argv)
    folder = data_dir() / "demo"
    doc = json.loads((folder / f"{args.exp}.json").read_text())
    out = draw(doc, f"{args.target}", folder / f"fallback_{args.exp}_{args.target}.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
