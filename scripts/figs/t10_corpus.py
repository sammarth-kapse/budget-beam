"""T10: corpus size: Budget Beam's time speedup at equal mean recall and its paired ratio
over the best other rule on msmarco250k, msmarco500k (quiet run 6) and msmarco1m (quiet
run 3, another night) (pareto/<t>_budget_beam.json, vs_rule_<t>_seconds.json)."""
from __future__ import annotations

from . import common as C
from . import pairs as P

ID = "T10"
EXPS = ("msmarco250k", "msmarco500k", "msmarco1m")
CAPTION = ("Corpus size on MS MARCO with HNSW: nested 250K and 500K subsets of the 1M corpus "
           "with the same queries (quiet run 6) and the 1M record (quiet run 3, another night, "
           "so not paired with the others). Budget Beam's time speedup over the fastest plain "
           "search at exactly equal mean recall, and its paired ratio over the best other rule.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for t in C.TARGETS:
        row = [f"{t:.2f}"]
        for exp in EXPS:
            rec = C.load(exp, "pareto", f"{C.tkey(t)}_budget_beam.json")
            sp = C.fmt(C.ratio3(nums.add(f"{exp}.{t}.time_speedup", rec, "time_speedup"))) \
                if rec["target_in_range"] else "out of range"
            cell = P.default(exp, t, nums)
            rule = f"{C.fmt(cell.ratio)} {cell.verdict}" if cell.ratio else cell.verdict
            row.append(f"{sp}; vs best rule {rule}")
        rows.append(row)
    files = C.write_table(ID, ["target"] + [C.EXP_LABEL[e] for e in EXPS], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/{msmarco250k,msmarco500k,msmarco1m}/pareto/",
                    nums, files)


if __name__ == "__main__":
    C.main(make)
