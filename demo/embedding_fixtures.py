"""Task UI-EB fixtures: the bge-base experiments' Results data for the UI before the real
files exist (`demo.fixtures --embedding`).

Where $BUDGET_BEAM_DATA/demo/<exp>.json exists, its meta and one target are copied as
they are (the SSD fixture's slice). Otherwise a records-only preview is written: the parts
of the export that need no workspace, made by the export's own code: `meta.embedding`,
`meta.sections`, the label and note (from the bundle's and graph's json files and
results/), the groups file's `meta.query_text` status (the same row check, against the
bundle's train and test counts), and `targets[t].recorded` (copied from the committed
records by `recorded.recorded`). Knobs, aggregates, matched fixed ef, picks, groups and
queries need the counted replays and are absent; `meta.fixture` says so.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import embedding as EB
from .load import REPO
from .recorded import recorded

TARGET = "0.95"
ABSENT = ("targets[t].knobs", "price", "oracle", "best_tuned", "aggregates", "fixed_matched",
          "picks", "queries[]", "meta.probe", "meta.config", "groups (bb.groups/1)",
          "replays (bb.replay/1)")


def preview(exp: str, target: str = TARGET, repo: Path = REPO) -> dict:
    from budget_beam.config import data_dir
    from budget_beam.experiments.setup import load_config

    from .text import TextStore
    data = data_dir()
    export = data / "demo" / f"{exp}.json"
    if export.exists():
        doc = json.loads(export.read_text())
        stored = [q["test_index"] for q in doc["queries"]]
        return {"meta": {**doc["meta"], "fixture": f"meta and target {target} of "
                         f"{export.name}; queries[] left out ({len(stored)} stored)"},
                "targets": {target: doc["targets"][target]}}
    cfg = load_config(repo / "configs" / f"{exp}.yaml")
    bundle = cfg.dataset["name"]
    meta = json.loads((data / f"{bundle}.json").read_text())
    kind = json.loads((data / exp / "graph.json").read_text())["kind"]
    sections = EB.sections(repo, exp, kind)
    with np.load(data / f"{bundle}.npz") as z:
        n_train, n_test = len(z["train"]), len(z["test"])
    store = TextStore.open(meta.get("same_rows_as", ""))
    if store is None:
        text = {"status": "unavailable", "reason": "no text file for the sibling bundle"}
    else:
        counts = dict(store.db.execute("select split, count(*) from queries group by split"))
        ok, facts = EB.query_text_check(meta, store.meta, n_train, n_test, counts)
        text = ({"status": "available", "field": "query_text", "reused_from": store.meta["bundle"],
                 "row_check": facts} if ok else
                {"status": "unavailable", "row_check": facts,
                 "reason": f"query rows not proved equal (differs in {facts['failed']})"})
    emb = EB.block(cfg, meta, int(meta["dim"]), kind)
    return {"meta": {"experiment": exp, "embedding": emb, "label": emb["label"],
                     "note": emb["note"], "embedding_note": emb["note"], "results_only": True, "sections": sections,
                     "dim": int(meta["dim"]), "k": cfg.k, "graph": {"kind": kind},
                     "groups_query_text": text,
                     "fixture": {"partial": True,
                                 "what": "records-only preview: made before "
                                         f"$BUDGET_BEAM_DATA/demo/{exp}.json existed, by the "
                                         "export's own code from the bundle and graph json "
                                         "and the committed records; every value is real",
                                 "absent": list(ABSENT),
                                 "groups_query_text": "what the groups file's meta.query_text "
                                                      "will say (the text itself left out)",
                                 "regenerate": "PYTHONPATH=python ./.venv/bin/python -m "
                                               "demo.fixtures --embedding (after demo.export)"}},
            "targets": {target: {"recorded": recorded(repo, exp, float(target), None,
                                                      sections)}}}


def write_all(out: Path) -> list[str]:
    written = []
    for exp in EB.SIBLINGS:
        path = out / f"export_{exp}_{TARGET}.json"
        path.write_text(json.dumps(preview(exp), indent=1, allow_nan=False))
        written.append(path.name)
    return written
