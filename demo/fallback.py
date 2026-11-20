"""A static fallback of the demo screen, drawn from the export's JSON only.

    ./.venv/bin/python -m demo.fallback --exp msmarco1m --target 0.95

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

from .encode import decode_path  # noqa: E402
from .wording import MATCHED_NOTE  # noqa: E402

BB, FIXED, ONE_SHOT, ORACLE = "#D55E00", "#0072B2", "#009E73", "black"
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
STRIP_KEY = ("decision strips: one square per Budget Beam checkpoint; filled = best predicted "
             "gain per distance >= price (continue), open = below (stop), black edge = its "
             "stop, faded = not reached")
CAPTION = ("illustration: counted replays of test queries (not used to train the model or "
           "choose its settings); "
           "the reported numbers are the recorded ones. " + MATCHED_NOTE)
PANELS = ("typical", "hard", "loss")


def data_dir() -> Path:
    return Path(os.environ.get("BUDGET_BEAM_DATA", "data"))


def _ratio(ratio) -> str:
    if ratio is None:
        return "no value"
    est, lo, hi = ratio
    return f"{est:.2f}x" + (" (no interval)" if lo is None else f" [{lo:.2f}, {hi:.2f}]")


def recorded_lines(rec: dict) -> list[str]:
    """The copied records as text, one line per method; formatting only."""
    lines = []
    for r in rec["rows"]:
        source = next((x for x in r["sources"][::-1] if x.get("found")), r["sources"][-1])
        made = (f"made at {source.get('git_sha')}, committed in {source.get('committed_in')}"
                if source.get("found") else "no record")
        tuned = " (tuned)" if r.get("tuned") else ""
        if r.get("time") and r["time"]["ratio"]:
            value = f"time {_ratio(r['time']['ratio'])}, {r['time']['verdict']}"
        elif r.get("dist") and r["dist"]["ratio"]:
            value = f"distances {_ratio(r['dist']['ratio'])} (not timed)"
        else:
            value = r["status"]
            if r.get("counted") and r["counted"].get("ratio"):
                value += f"; counted, its distances / Budget Beam's {_ratio(r['counted']['ratio'])}"
        lines.append(f"{r['method']}{tuned}: {value}  [{made}]")
    return lines


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _query(doc: dict, test_index: int) -> dict:
    return next(q for q in doc["queries"] if q["test_index"] == test_index)


def path_panel(ax, strip, doc: dict, key: str, name: str, chosen) -> None:
    _style(ax)
    if chosen is None:
        ax.text(0.5, 0.5, f"no {name} query at this target (the pick's pool is empty,\n"
                "or Budget Beam is out of range so nothing is matched)",
                ha="center", va="center", color=INK, fontsize=9, transform=ax.transAxes)
        ax.set_title(name, loc="left", color=INK, fontsize=11)
        strip.set_axis_off()
        return
    q, k = _query(doc, chosen["test_index"]), doc["meta"]["k"]
    path, rules = decode_path(q["path"]), q["rules"][key]
    fixed, bb, one_shot, oracle = (rules.get(m) for m in
                                   ("fixed_matched", "budget_beam", "one_shot", "oracle"))
    right = max(r["dist"] for r in (fixed, bb, one_shot, oracle) if r) * 1.25
    ax.step(path["ndist"], path["hits"] / k, where="post", color=MUTED, linewidth=1.5,
            label="plain search at every list size")
    marks = ((fixed, FIXED, "o", "fixed ef (matched)"), (bb, BB, "D", "Budget Beam"),
             (one_shot, ONE_SHOT, "^", "one-shot"))
    for r, colour, marker, label in marks:
        if r is None:
            continue
        ax.axvline(r["dist"], color=colour, linewidth=1.5)
        ax.plot(r["dist"], r["recall"], marker=marker, color=colour, markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, linestyle="none",
                label=f"{label}: L {r['stop']}, {r['dist']:,} dist, recall {r['recall']:.2f}")
    ax.axvline(oracle["dist"], color=ORACLE, linewidth=1.2, linestyle="--",
               label=f"oracle: L {oracle['stop']}, {oracle['dist']:,} dist, "
                     f"recall {oracle['recall']:.2f}")
    lo, hi = sorted((fixed["dist"], bb["dist"]))
    loss = bb["dist"] > fixed["dist"] or bb["recall"] < fixed["recall"]
    ax.axvspan(lo, hi, facecolor="none", edgecolor=BB if not loss else INK,
               hatch="xxx" if loss else "///", linewidth=0, alpha=0.45)
    note = f"{'LOSS: ' if loss else ''}{'saved' if bb['dist'] <= fixed['dist'] else 'extra'} " \
           f"{hi - lo:,} dist"
    if bb["recall"] != fixed["recall"]:
        note += f"; recall {bb['recall']:.2f} vs matched fixed ef's {fixed['recall']:.2f}"
    ax.text((lo + hi) / 2, 1.0, note, ha="center", va="top", fontsize=8, color=INK,
            transform=ax.get_xaxis_transform(), bbox=dict(facecolor="white", edgecolor="none",
                                                          pad=1))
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


def recorded_plot(ax, doc: dict, key: str) -> None:
    """The right half of the screen: recorded time speedups, copied, dot and interval."""
    _style(ax)
    rows = [r for r in doc["targets"][key]["recorded"]["rows"] if r.get("time")
            and r["time"]["ratio"]]
    rows.sort(key=lambda r: r["time"]["ratio"][0])
    for i, r in enumerate(rows):
        est, lo, hi = r["time"]["ratio"]
        colour = BB if r["method"] == "budget_beam" else ONE_SHOT if "one_shot" in r["method"] \
            else FIXED if r["method"] == "fixed" else MUTED
        if lo is not None:
            ax.plot([lo, hi], [i, i], color=colour, linewidth=2)
        ax.plot(est, i, marker="o", markersize=8, color=colour,
                markerfacecolor="white" if r.get("tuned") else colour, linestyle="none")
    ax.axvline(1.0, color=INK, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["method"] + (" (tuned)" if r.get("tuned") else "") for r in rows],
                       fontsize=8)
    ax.set_xlabel("time speedup over the fastest plain search (recorded)", color=INK, fontsize=9)
    ax.set_title(f"recorded at exactly {key}, all {doc['meta']['n']:,} test queries", loc="left",
                 color=INK, fontsize=11)


def sample_lines(doc: dict, key: str) -> list[str]:
    t = doc["targets"][key]
    agg, m = t["aggregates"], t["fixed_matched"]
    matched = (f"matched fixed ef L = {m['list_size']} (recall "
               f"{agg['fixed_matched']['recall_mean']:.4f})" if "fixed_matched" in agg
               else "no matched fixed ef (Budget Beam out of range or unreachable)")
    return [f"all {doc['meta']['n']:,} test queries at the half-A knobs (counted):",
            f"  Budget Beam mean recall {agg['budget_beam']['recall_mean']:.4f}; {matched}",
            "  picks compare Budget Beam with matched fixed ef on the same queries"]


def draw(doc: dict, target: str, out: Path) -> Path:
    if target not in doc["targets"]:
        raise SystemExit(f"target {target} is not in the export ({list(doc['targets'])})")
    t, meta = doc["targets"][target], doc["meta"]
    fig = plt.figure(figsize=(22, 11), facecolor="white")
    spec = fig.add_gridspec(3, 4, height_ratios=[6, 0.8, 2.6], hspace=0.6, wspace=0.28)
    for column, name in enumerate(PANELS):
        ax, strip = fig.add_subplot(spec[0, column]), fig.add_subplot(spec[1, column])
        path_panel(ax, strip, doc, target, name, t["picks"][name])
    recorded_plot(fig.add_subplot(spec[0:2, 3]), doc, target)
    text = fig.add_subplot(spec[2, :])
    text.set_axis_off()
    lines = [f"recorded at {target} (copied from committed records; test queries, timed):"]
    lines += ["  " + line for line in recorded_lines(t["recorded"])]
    text.text(0, 1, "\n".join(lines), va="top", fontsize=9, color=INK, family="monospace")
    text.text(0.66, 1, "\n".join(sample_lines(doc, target)), va="top", fontsize=9, color=INK,
              family="monospace")
    text.text(0.66, 0.45, "\n".join(textwrap.wrap(STRIP_KEY, 90)), fontsize=8, color=MUTED, va="top")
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
