"""Makes every figure and table of the report from the committed records (task W1):

    make figs      # PYTHONPATH=python ./.venv/bin/python -m scripts.figs.all

Writes report/figs/, report/slides/, report/tables/, report/numbers.json,
report/captions.md, report/README.md and report/CHECKS.md. F1 is an illustration from the
cached traces ($BUDGET_BEAM_DATA); without them it is skipped and the README says so."""
from __future__ import annotations

import importlib
import sys

from . import checks
from . import common as C

MODULES = ("f1_illustration", "f2_oracle_stops", "f3_speedup", "f4_forest", "f5_authors",
           "f6_tail", "f7_load", "f8_oracle_share", "f9_ablations", "f10_overhead",
           "f11_ssd", "t0_related", "t1_setup", "t2_two_views", "t3_headline", "t4_authors",
           "t5_tuned", "t6_cost", "t7_ablations", "t8_promised", "t9_disk", "t9b_ssd",
           "t10_corpus", "t11_k", "t12_holdout", "t13_realload", "t14_bgebase")


def run_all(skip_f1: bool = False) -> list:
    outs = []
    for name in MODULES:
        mod = importlib.import_module(f"scripts.figs.{name}")
        if name == "f1_illustration":
            if skip_f1:
                print("F1: skipped (asked)")
                continue
            try:
                outs.append(mod.make())
            except (FileNotFoundError, OSError, RuntimeError, ValueError) as err:
                print(f"F1: not made ({err}); it needs the cached traces of msmarco1m")
            continue
        outs.append(mod.make())
        print(f"{outs[-1].ident}: done")
    return outs


def captions(outs) -> str:
    lines = ["# Captions", "", "Figures and tables of the report, made by `make figs` from "
             "the committed records under `results/` (F1 from cached traces: an illustration, "
             "not a record).", ""]
    for o in outs:
        lines += [f"## {o.ident}", "", o.caption, ""]
    return "\n".join(lines)


def readme(outs) -> str:
    lines = ["# Report figures and tables (task W1)", "",
             "Rebuild (reads only committed records under `results/`; F1 also reads the "
             "msmarco1m caches in `$BUDGET_BEAM_DATA`):", "", "```bash", "make figs",
             "# = PYTHONHASHSEED=0 PYTHONPATH=python ./.venv/bin/python -m scripts.figs.all (the seed keeps the PDFs byte-identical)", "```", "",
             "One script per figure or table in `scripts/figs/` (shared code in `common.py`, "
             "`pairs.py`, style `bb.mplstyle`); each runs alone too "
             "(`PYTHONPATH=python ./.venv/bin/python -m scripts.figs.f3_speedup`). A missing "
             "record, one with `git_dirty` true, or one git sees as uncommitted stops the "
             "script. Every printed number is in `numbers.json` with its record, field, "
             "`git_sha` and `committed_in` (derived values name every input); "
             "`tests/test_figs.py` resolves each one. `CHECKS.md` compares the numbers the "
             "text quotes with the records.", "",
             "Outputs: `figs/<ID>.pdf` and `.png` (200 dpi), slide versions "
             "`slides/<ID>.png` (16:9), `tables/<ID>.md` and `.tex`, captions in "
             "`captions.md`.", "", "| ID | kind | made from | files |", "| --- | --- | --- | --- |"]
    for o in outs:
        files = ", ".join(f"`{p.relative_to(C.OUT)}`" for p in o.files)
        lines.append(f"| {o.ident} | {o.kind}{' (illustration, not a record)' if o.illustration else ''} "
                     f"| {o.records} | {files} |")
    lines += ["", "## Captions", ""]
    for o in outs:
        lines += [f"**{o.ident}.** {o.caption}", ""]
    return "\n".join(lines)


def checks_md(results) -> str:
    bad = [r for r in results if not r[3]]
    lines = ["# Checks: numbers quoted in the text against the records", "",
             "Expected values as given with task W1; the T14 rows expect the committed "
             "`tables/T3.md` (another script on the same records). Record values read by "
             "`scripts/figs/checks.py` (two decimals). A mismatch is reported, never forced.",
             "", "| check | expected | record | match |", "| --- | --- | --- | --- |"]
    lines += [f"| {n} | {e} | {g} | {'yes' if ok else '**no**'} |" for n, e, g, ok in results]
    lines += ["", "## Mismatches", ""]
    lines += [f"- {n}: expected {e}, record {g}" for n, e, g, _ in bad] or ["None."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    outs = run_all(skip_f1="--no-f1" in argv)
    entries = [e for o in outs if not o.illustration for e in o.numbers.entries]
    C.write_numbers(entries)
    (C.OUT / "captions.md").write_text(captions(outs) + "\n")
    (C.OUT / "README.md").write_text(readme(outs) + "\n")
    results = checks.run()
    (C.OUT / "CHECKS.md").write_text(checks_md(results))
    for n, e, g, ok in results:
        print(f"check {n}: expected {e}, record {g}: {'ok' if ok else 'MISMATCH'}")
    print(f"{len(outs)} outputs, {len(entries)} numbers; "
          f"{sum(not r[3] for r in results)} check mismatches (report/CHECKS.md)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
