"""T5: Budget Beam against the tuned one-shot rows, paired, in time unless marked, 0.90
to 0.97 per graph: cap 256 (tuned/pairs/pareto/v1_vs_one_shot_cap256_<t>_seconds), the
per-target cap and the best one-shot found (tuned/caps_timed/; other-grid cells counted
from tuned/best/, marked). The caption's counts come from the records (pairs.py)."""
from __future__ import annotations

from . import common as C
from . import pairs as P

ID = "T5"
TARGETS = (0.9, 0.92, 0.95, 0.97)
CAPTION = ("Budget Beam against tuned one-shot rows (rival's time / Budget Beam's, paired "
           "within each run; above 1 Budget Beam is faster). Cap 256: quiet run 5. Per-target "
           "cap and best one-shot found: quiet runs 7 and 8; \"counted\" cells are distances "
           "where the best rule uses another grid and was not timed. Over the 21 cells where "
           "the best default rule has a pair (0.90 to 0.99): {default}. Against the strongest "
           "rival found at each graph and target (the lowest point estimate among the best "
           "default rule, the per-target cap and the best one-shot, each paired in its own "
           "run), over {n} cells: {strong}.")


def cap256(nums, exp, t):
    name = f"v1_vs_one_shot_cap256_{C.tkey(t)}_seconds.json"
    rec = C.load(exp, "tuned", "pairs", "pareto", name)
    r = C.ratio3(rec.get("ratio"))
    if r is None:
        return "out of range"
    v = C.word(rec.get("verdict"), r)
    nums.add(f"{exp}.{t}.vs_one_shot_cap256.seconds", rec, "ratio", v)
    return f"{C.fmt(r)}, {v}"


def cell_text(c):
    if c is None:
        return "-"
    if c.ratio is None:
        return c.status
    tag = " (counted)" if c.kind == "best_counted" else ""
    return f"{C.fmt(c.ratio)}, {c.verdict}{tag}"


def summary(counts):
    return ", ".join(f"{counts[k]} {k if counts[k] == 1 or k == 'unknown' else k + 's' if k != 'loss' else 'losses'}"
                     for k in ("win", "marginal win", "tie", "loss", "unknown")) + \
        f" over {counts['cells']}"


def all_cells(nums=None):
    default, strong = [], []
    for exp in C.EXPS:
        for t in C.TARGETS:
            d, c, b = P.default(exp, t, nums), P.chosen(exp, t, nums), P.best(exp, t, nums)
            if d.ratio is not None:
                default.append(d)
            strong.append(P.strongest([d, c, b]))
    return P.counts(default), P.counts(strong)


def make():
    nums = C.Numbers(ID)
    rows = []
    for exp in C.EXPS:
        for t in TARGETS:
            c, b = P.chosen(exp, t, nums), P.best(exp, t, nums)
            if b.status.startswith("not timed (grid"):
                b = P.best_counted(exp, t, nums) or b
            rows.append([C.SHORT[exp], f"{t:.2f}", cap256(nums, exp, t),
                         cell_text(c) + (f" (cap {c.rival.replace('one_shot_cap', '')})"
                                         if c.ratio and c.rival else ""),
                         cell_text(b)])
    dc, sc = all_cells()
    caption = CAPTION.format(default=summary(dc), n=sc["cells"], strong=summary(sc))
    files = C.write_table(ID, ["graph", "target", "one-shot cap 256", "one-shot per-target cap",
                               "best one-shot found"], rows, [caption])
    out = C.Output(ID, "table", caption, "results/<exp>/tuned/pairs/pareto/, tuned/caps_timed/, "
                   "tuned/best/", nums, files)
    out.counts = (dc, sc)
    return out


if __name__ == "__main__":
    C.main(make)
