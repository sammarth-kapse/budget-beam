"""T13: real load (realload/run.json, DECISIONS 70): capacity per method (median of the
repeats; load control not comparable) and the open-loop p99 at load 0.5 per repeat."""
from __future__ import annotations

import statistics

from . import common as C

ID = "T13"
CAPTION = ("Real-load records (this laptop, engine only, quiet machine, Nov 21; target "
           "0.97). Capacity with all requests released at once, median of 3 repeats, and "
           "over fixed ef's; load control searches less when the queue is long, so its "
           "capacity is not comparable. p99 latency at light load (0.5 of fixed ef's "
           "capacity, open loop), one value per repeat: the tuned one-shot's p99 is below "
           "Budget Beam's on MS MARCO there.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for exp in ("msmarco1m", "gist1m"):
        rec = C.load(exp, "realload", "run.json")
        caps = {}
        for m, reps in rec["capacity"].items():
            vals = [c["per_s"] for c in reps]
            caps[m] = nums.derived(f"{exp}.capacity.{m}.median_per_s", statistics.median(vals),
                                   f"median of capacity.{m}.*.per_s",
                                   [(rec, f"capacity.{m}.{i}.per_s") for i in range(len(vals))])
        for m, v in rec["methods"].items():
            p99 = []
            for i, r in enumerate(rec["runs"]):
                if r["kind"] == "open_loop" and r["method"] == m and r["load"] == 0.5:
                    p99.append(nums.add(f"{exp}.{m}.load0.5.r{r['repeat']}.p99", rec,
                                        f"runs.{i}.measures.latency_ms_p99"))
            if v["status"] != "run":
                rows.append([C.SHORT[exp], C.LABEL.get(m, m), f"not run ({v['reason']})", "", ""])
                continue
            if m == "budget_beam+load_control":
                ratio = "not comparable"
            else:
                n_m, n_f = len(rec["capacity"][m]), len(rec["capacity"]["fixed"])
                val = nums.derived(f"{exp}.capacity.{m}.over_fixed", caps[m] / caps["fixed"],
                                   f"median(capacity.{m}.*.per_s) / median(capacity.fixed.*.per_s)",
                                   [(rec, f"capacity.{m}.{i}.per_s") for i in range(n_m)]
                                   + [(rec, f"capacity.fixed.{i}.per_s") for i in range(n_f)])
                ratio = f"{val:.2f}x"
            rows.append([C.SHORT[exp], C.LABEL.get(m, m), f"{caps[m]:,.0f}", ratio,
                         ", ".join(f"{x:.2f}" for x in p99)])
    files = C.write_table(ID, ["graph", "method", "capacity, requests/s", "over fixed ef",
                               "p99 ms at load 0.5 (repeats)"], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/{msmarco1m,gist1m}/realload/run.json", nums,
                    files)


if __name__ == "__main__":
    C.main(make)
