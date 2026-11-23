"""T9b: real SSD reads (msmarco1m_vamana_ssd): pareto/<t>_budget_beam.json time_speedup,
pareto/vs_rule_<t>_seconds.json, tuned/caps_timed/v1_vs_one_shot_chosen_<t>_seconds.json,
disk_check/<t>_budget_beam.json ratio."""
from __future__ import annotations

from . import common as C

ID = "T9b"
EXP = "msmarco1m_vamana_ssd"
CAPTION = ("Real SSD reads on MS MARCO 1M with the Vamana graph (quiet machine, Nov 22): every "
           "expanded node read from the SSD, uncached, one at a time; distances from vectors "
           "in RAM, so not a DiskANN reproduction. Budget Beam over fixed ef in time at "
           "exactly equal mean recall; paired over the best other rule; paired over one-shot "
           "at the cap chosen per target on the calibration queries (tuned_caps_timed, "
           "another run); measured over modelled time (disk_check, point estimates of two "
           "runs). Milliseconds compare only within one run.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for t in C.TARGETS:
        k = C.tkey(t)
        bb = C.load(EXP, "pareto", f"{k}_budget_beam.json")
        sp = C.fmt(C.ratio3(nums.add(f"{t}.time_speedup", bb, "time_speedup"))) \
            if bb["target_in_range"] else "out of range"
        vr = C.load(EXP, "pareto", f"vs_rule_{k}_seconds.json")
        vv = C.ratio3(vr.get("ratio"))
        if vv is not None:
            w = C.word(vr["verdict"], vv)
            nums.add(f"{t}.vs_rule.seconds", vr, "ratio", w)
            rule = f"{C.LABEL.get(vr['rival'], vr['rival'])}: {C.fmt(vv)}, {w}"
        else:
            rule = "out of range" if not bb["target_in_range"] else "no other rule in range"
        cap = "-"
        name = f"v1_vs_one_shot_chosen_{k}_seconds.json"
        if C.exists(EXP, "tuned", "caps_timed", name):
            ch = C.load(EXP, "tuned", "caps_timed", name)
            cr = C.ratio3(ch.get("ratio"))
            if ch["status"] == "timed" and cr is not None:
                w = C.word(ch["verdict"], cr)
                nums.add(f"{t}.vs_one_shot_chosen.seconds", ch, "ratio", w)
                cap = f"cap {ch['chosen_cap']}: {C.fmt(cr)}, {w}"
            else:
                cap = f"{ch['status']}" + (f" (cap {ch['chosen_cap']})" if ch.get("chosen_cap") else "")
        dc = C.load(EXP, "disk_check", f"{k}_budget_beam.json")
        chk = f"{nums.add(f'{t}.disk_check.ratio', dc, 'ratio'):.2f}" \
            if dc["target_in_range"] and dc.get("ratio") is not None else "out of range"
        rows.append([f"{t:.2f}", sp, rule, cap, chk])
    files = C.write_table(ID, ["target", "over fixed ef (time)", "over the best other rule",
                               "over one-shot at its tuned cap", "measured / modelled"], rows,
                          [CAPTION])
    return C.Output(ID, "table", CAPTION, f"results/{EXP}/", nums, files)


if __name__ == "__main__":
    C.main(make)
