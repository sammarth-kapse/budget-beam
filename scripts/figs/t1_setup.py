"""T1: setup: per quiet run, the steps, the code commit the records were made at
(git_sha) and the commits they were committed in, read from every record of each step."""
from __future__ import annotations

from . import common as C

ID = "T1"
STEPS = (("2", "offline, timed, loaded, cost", ("offline", "timed", "loaded", "cost"), C.EXPS),
         ("3", "pareto, disk", ("pareto", "disk"), C.EXPS),
         ("4 and 6", "baselines (authors' code)", ("baselines",), ("msmarco1m", "gist1m")),
         ("5", "tuned_pareto, tuned_disk", ("tuned/pareto", "tuned/disk"), C.EXPS),
         ("6", "E3 corpus size: offline, pareto", ("offline", "pareto"), ("msmarco250k", "msmarco500k")),
         ("7", "task K: offline, pareto",
          ("offline", "pareto"), ("msmarco1m_k1", "msmarco1m_k100", "gist1m_k1", "gist1m_k100")),
         ("7 and 8", "tuned_caps_timed (T2, T2b)", ("tuned/caps_timed",), C.EXPS),
         ("8", "overhead (IMP-O)", ("overhead",), ("msmarco1m", "gist1m")),
         ("Nov 21", "real load (engine only)", ("realload",), ("msmarco1m", "gist1m")),
         ("Nov 22", "real SSD reads: pareto, tuned_caps_timed, disk_check",
          ("pareto", "tuned/caps_timed", "disk_check"), ("msmarco1m_vamana_ssd",)),
         ("counted", "diagnose, variants, ablate, tuned_caps, tuned_best, holdout",
          ("diagnose", "variants", "ablate", "tuned/caps", "tuned/best", "holdout"), C.EXPS),
         ("counted", "censored (task K-cens)", ("censored",),
          ("msmarco1m", "gist1m", "msmarco1m_k1", "msmarco1m_k100", "gist1m_k1",
           "gist1m_k100")),
         ("counted", "task G: counted on the authors' graph", ("counted",),
          ("gist1m_faissgraph",)))
CAPTION = ("Setup. Every quiet run on one Apple M1 Pro laptop (16 GB), single thread unless "
           "loaded; per run, the steps, the commit the records were made at and the commits "
           "they were committed in, read from the records themselves. \"counted\" steps "
           "time nothing.")


def make():
    nums = C.Numbers(ID)
    rows = []
    for run, steps, folders, exps in STEPS:
        made, committed, dates, n = set(), set(), set(), 0
        for exp in exps:
            for folder in folders:
                base = C.RESULTS / exp / folder
                if not base.is_dir():
                    raise C.RecordError(f"missing step folder results/{exp}/{folder}")
                for path in sorted(base.rglob("*.json")):
                    rec = C.load(*path.relative_to(C.RESULTS).parts)
                    if isinstance(rec.data, dict) and rec.get("git_sha"):
                        made.add(rec["git_sha"])
                        dates.add(rec.get("date") or rec.get("finished", "")[:10])
                    committed.add(rec.committed_in)
                    n += 1
        rows.append([run, steps, ", ".join(exps), str(n), ", ".join(sorted(made)),
                     ", ".join(sorted(committed)), ", ".join(sorted(d for d in dates if d))])
    files = C.write_table(ID, ["quiet run", "steps", "experiments", "records", "made at",
                               "committed in", "dates"], rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "every record of each step", nums, files)


if __name__ == "__main__":
    C.main(make)
