"""T11: k = 1, 10, 100: Budget Beam's time speedup at equal mean recall and its paired ratio
over the best other rule (<exp>_k1, <exp>, <exp>_k100: pareto/), with one-shot's censored
training-label share (censored/one_shot_label.json)."""
from __future__ import annotations

from . import common as C
from . import pairs as P

ID = "T11"
CAPTION = ("k = 1, 10 and 100 on the HNSW graphs (the k = 10 graph searched at each k; k = 1 "
           "and 100 in quiet run 7, k = 10 in quiet run 3). Budget Beam's time speedup over "
           "the fastest plain search at exactly equal mean recall; its paired ratio over the "
           "best other rule; and the share of training queries whose one-shot need label is "
           "censored (no perfect recall@k within L = 1024), which may weaken one-shot at "
           "k = 100.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for base in ("msmarco1m", "gist1m"):
        for exp, k in ((f"{base}_k1", 1), (base, 10), (f"{base}_k100", 100)):
            cen = C.load(exp, "censored", "one_shot_label.json")
            share = nums.add(f"{exp}.share_censored", cen, "share_censored")
            for t in C.TARGETS:
                rec = C.load(exp, "pareto", f"{C.tkey(t)}_budget_beam.json")
                sp = C.fmt(C.ratio3(nums.add(f"{exp}.{t}.time_speedup", rec, "time_speedup"))) \
                    if rec["target_in_range"] else "out of range"
                cell = P.default(exp, t, nums)
                rule = (f"{C.LABEL.get(cell.rival, cell.rival)}: {C.fmt(cell.ratio)}, "
                        f"{cell.verdict}") if cell.ratio else cell.verdict
                rows.append([C.SHORT.get(base, base), str(k), f"{t:.2f}", sp, rule,
                             f"{100 * share:.1f}%"])
    files = C.write_table(ID, ["graph", "k", "target", "time over fastest plain",
                               "over the best other rule", "one-shot labels censored"], rows,
                          [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/<exp>{_k1,,_k100}/pareto/, censored/", nums,
                    files)


if __name__ == "__main__":
    C.main(make)
