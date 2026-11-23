"""T2: the same method read two ways on msmarco1m: the calibrated view (timed/<t>_<p>.json:
knob set on half A, each rule at its own recall; quiet run 2) and the equal-recall view
(pareto/<t>_<p>.json: read at exactly the target; quiet run 3)."""
from __future__ import annotations

from . import common as C

ID = "T2"
POLICIES = ("budget_beam", "one_shot", "one_shot_staged", "recall_target", "patience")
CAPTION = ("MS MARCO 1M (HNSW) read two ways. Calibrated view (`timed`, quiet run 2): each "
           "rule at the knob set on the calibration queries, so its recall on the test "
           "queries differs from fixed ef's by the gap shown; speedup over our fixed ef. "
           "Equal-recall view (`pareto`, quiet run 3, another night): every curve read at "
           "exactly the target, speedup over the fastest plain search. The headline uses the "
           "equal-recall view; the calibrated view is higher where a rule's recall sits below "
           "fixed ef's.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for t in C.HEADLINE:
        for p in POLICIES:
            tr = C.load("msmarco1m", "timed", f"{C.tkey(t)}_{p}.json")
            pr = C.load("msmarco1m", "pareto", f"{C.tkey(t)}_{p}.json")
            a = C.ratio3(nums.add(f"{t}.{p}.timed.time_speedup_vs_fixed", tr,
                                  "time_speedup_vs_fixed"))
            gap = nums.add(f"{t}.{p}.timed.recall_gap_vs_fixed", tr, "recall_gap_vs_fixed")
            b = C.ratio3(nums.add(f"{t}.{p}.pareto.time_speedup", pr, "time_speedup")) \
                if pr["target_in_range"] else None
            rows.append([f"{t:.2f}", C.LABEL[p], f"{tr['recall_mean']:.4f}", f"{gap:+.4f}",
                         C.fmt(a), C.fmt(b)])
            nums.add(f"{t}.{p}.timed.recall_mean", tr, "recall_mean")
    files = C.write_table(ID, ["target", "rule", "recall (calibrated)", "gap vs fixed ef",
                               "calibrated: time over fixed ef", "equal recall: time over "
                               "fastest plain"], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/msmarco1m/timed/, pareto/", nums, files)


if __name__ == "__main__":
    C.main(make)
