"""T3: the headline: Budget Beam's time speedup over the fastest plain search at exactly
equal mean recall, 6 targets x 4 settings (pareto/<t>_budget_beam.json, time_speedup),
with its paired ratio over the best default rule (pareto/vs_rule_<t>_seconds.json)."""
from __future__ import annotations

from . import common as C
from . import pairs as P

ID = "T3"
CAPTION = ("Headline (quiet run 3, `pareto`, test queries): Budget Beam's time speedup over "
           "the fastest plain search at exactly equal mean recall, 95% intervals; below each, "
           "its paired time ratio over the best default rule at that target and the verdict.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for t in C.TARGETS:
        row, rule = [f"{t:.2f}"], [""]
        for exp in C.EXPS:
            rec = C.load(exp, "pareto", f"{C.tkey(t)}_budget_beam.json")
            if rec["target_in_range"]:
                r = C.ratio3(nums.add(f"{exp}.{t}.time_speedup", rec, "time_speedup"))
                row.append(f"{C.fmt(r)} ({rec['baseline']})")
            else:
                row.append("out of range")
            cell = P.default(exp, t, nums)
            rule.append(f"vs {C.LABEL.get(cell.rival, cell.rival)}: {C.fmt(cell.ratio)}, "
                        f"{cell.verdict}" if cell.ratio else cell.verdict)
        rows += [row, rule]
    path = C.write_table(ID, ["target"] + [C.EXP_LABEL[e] for e in C.EXPS], rows,
                         [CAPTION, "Each target's second row: paired ratio over the best "
                          "default rule (rival's time / Budget Beam's). The baseline in "
                          "parentheses is the fastest plain search there."])
    return C.Output(ID, "table", CAPTION, "results/<exp>/pareto/<t>_budget_beam.json, "
                    "vs_rule_<t>_seconds.json", nums, path)


if __name__ == "__main__":
    C.main(make)
