"""T6: the cost of the method: wall-clock seconds and model sizes (cost/method.json),
labelled queries, model calls per query and the share of service time in features and
policy (timed/<t>_budget_beam.json), and counted distances against training size
(ablate/n<N>/<t>.json and v1, vs_v1, half A)."""
from __future__ import annotations

from . import common as C

ID = "T6"
SIZES = ("n500", "n1000", "n2000", "n5000", "n10000")
CAPTION = ("Cost of the method (quiet run 2, this machine): ground truth, traces and "
           "training in wall-clock seconds and the gain model's size; model calls per query "
           "and the share of service time in features and policy at 0.95 / 0.97 "
           "(instrumented pass); and, on the calibration queries in counted distances, Budget "
           "Beam fitted on the first N training queries against v1 (20,000), paired (above 1: "
           "fewer distances than v1).")


def make():
    nums = C.Numbers(ID)
    rows = []
    for exp in C.EXPS:
        rec = C.load(exp, "cost", "method.json")
        secs = rec["seconds"]
        for k in ("ground_truth_train", "ground_truth_calibration", "trace_train", "train_gain"):
            nums.add(f"{exp}.seconds.{k}", rec, f"seconds.{k}")
        nums.add(f"{exp}.gain_model_bytes", rec, "models.gain.bytes")
        cells = [C.SHORT[exp], str(rec["n_train_queries"]),
                 f"{secs['ground_truth_train']:.0f} / {secs['trace_train']:.1f} / "
                 f"{secs['train_gain']:.1f}", f"{rec['models']['gain']['trees']} x "
                 f"{rec['models']['gain']['leaves'] // rec['models']['gain']['trees']}, "
                 f"{rec['models']['gain']['bytes']:,} B"]
        tim = []
        for t in C.HEADLINE:
            tr = C.load(exp, "timed", f"{C.tkey(t)}_budget_beam.json")
            for f in ("model_calls_mean", "features_share", "policy_share"):
                nums.add(f"{exp}.{t}.{f}", tr, f)
            tim.append(f"{tr['model_calls_mean']:.1f} calls, {100 * tr['features_share']:.1f}% "
                       f"+ {100 * tr['policy_share']:.1f}%")
        cells.append(" / ".join(tim))
        for t in C.HEADLINE:
            parts = []
            for n in SIZES:
                ar = C.load(exp, "ablate", n, f"{C.tkey(t)}.json")
                r = C.ratio3(ar["vs_v1"]) if ar["target_in_range"] else None
                if r is not None:
                    nums.add(f"{exp}.{t}.{n}.vs_v1", ar, "vs_v1", C.rule_verdict(r))
                parts.append(f"{n[1:]}: {C.fmt(r)}")
            cells.append("; ".join(parts))
        rows.append(cells)
    files = C.write_table(ID, ["graph", "training queries", "seconds: ground truth / traces / "
                               "gain model", "gain model", "at 0.95 / 0.97: model calls, "
                               "features + policy share", "training size at 0.95 (vs v1)",
                               "training size at 0.97 (vs v1)"], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "results/<exp>/cost/method.json, timed/, ablate/n*/",
                    nums, files)


if __name__ == "__main__":
    C.main(make)
