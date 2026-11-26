"""Task UI-EB: the Results page's data for an experiment on another embedding of the same
MS MARCO rows (bge-base, task EB1, DECISIONS 71).

msmarco1m_bgebase{,_nsg,_vamana} embed msmarco1m's passages and queries (the same rows,
checked when the bundle was written: `row_checks` in its json) with BAAI/bge-base-en-v1.5.
Their graphs, traces, models, knobs and records are their own: a separate run from
bge-small, never paired with it. So nothing is borrowed from the bge-small sibling: a
section with no record of its own is present with status "not run for this embedding"
and the reason (`SECTIONS`, from the records folder, never assumed). The one thing that
may be reused is query text, and only when `query_text_check` proves the rows equal.
These experiments are Results-only: never in the live engine, the Overview or Load Test.
"""
from __future__ import annotations

import json
from pathlib import Path

from .wording import (EMBEDDING_LABELS, EMBEDDING_NOTE, FAISS_HNSW_ONLY,
                      NOT_RUN_FOR_EMBEDDING)

# experiment -> its bge-small sibling (same rows, same graph settings, other embedding)
SIBLINGS = {"msmarco1m_bgebase": "msmarco1m", "msmarco1m_bgebase_nsg": "msmarco1m_nsg",
            "msmarco1m_bgebase_vamana": "msmarco1m_vamana"}
SHORT = {"BAAI/bge-small-en-v1.5": "bge-small", "BAAI/bge-base-en-v1.5": "bge-base",
         "BAAI/bge-large-en-v1.5": "bge-large"}
# The recipe fields a reused text file must share with the bundle (all but the model).
SAME_RECIPE = ("source", "query_prefix", "sample_seed", "normalized")


def _sections(exp: str, graph_kind: str) -> dict:
    """name -> (record folders under results/, why there is none). A section is "not run"
    only when none of its folders exists."""
    hnsw_only = "" if graph_kind == "hnsw" else "; their code searches HNSW only"
    return {
        "authors": ([f"{exp}/baselines"], "the authors' DARTH and LAET (the baselines step) "
                    f"were not run on the bge-base bundle{hnsw_only}"),
        "tuned_pareto": ([f"{exp}/tuned/pareto"], "the V3 tuned rows (tuned/pareto: grid10 and "
                         "cap256) were not run on bge-base; its one_shot_cap256 row is read "
                         "from tuned/caps_timed"),
        "holdout": ([f"{exp}/holdout"], "the holdout file msmarco1m_fresh was embedded with "
                    "bge-small only; the bge-base configs name no holdout (DECISIONS 71)"),
        "k": ([f"{exp}_k1", f"{exp}_k100"], "task K (k = 1 and 100) ran on bge-small "
              "msmarco1m and GIST1M only"),
        "loaded": ([f"{exp}/loaded"], "the loaded step (searches under load) was not run on "
                   "bge-base"),
        "realload": ([f"{exp}/realload"], "the real-load runs (DECISIONS 70) were made on "
                     "bge-small msmarco1m and GIST1M only"),
        "overhead": ([f"{exp}/overhead"], "the overhead step (IMP-O, DECISIONS 65) ran on "
                     "bge-small msmarco1m and GIST1M only"),
        "ssd": ([f"{exp}_ssd"], "task K1-a (node reads from the SSD, DECISIONS 69) ran on "
                "bge-small Vamana only"),
    }


def is_embedding(cfg) -> bool:
    return getattr(cfg, "name", None) in SIBLINGS


def sections(repo: Path, exp: str, graph_kind: str) -> dict:
    """{name: {status, reason}} for every section, from whether its records exist."""
    out = {}
    for name, (folders, why) in _sections(exp, graph_kind).items():
        found = [f"results/{f}" for f in folders if (repo / "results" / f).is_dir()]
        out[name] = ({"status": "recorded", "folders": found} if found else
                     {"status": NOT_RUN_FOR_EMBEDDING, "reason": why,
                      "looked_in": [f"results/{f}" for f in folders]})
    return out


def section(repo: Path, exp: str, graph_kind: str, name: str) -> dict:
    return sections(repo, exp, graph_kind)[name]


def _bundle_meta(bundle: str) -> dict:
    from budget_beam.config import data_dir
    path = data_dir() / f"{bundle}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def block(cfg, bundle_meta: dict, dim: int, graph_kind: str,
          sibling_meta: dict | None = None) -> dict:
    """meta.embedding: this experiment's embedding, its bge-small sibling and the notes.
    Refuses a bundle whose json does not say it holds the sibling's rows."""
    sibling = SIBLINGS[cfg.name]
    sibling_bundle = str(bundle_meta.get("same_rows_as") or "")
    if not sibling_bundle or bundle_meta.get("model") is None:
        raise ValueError(f"{cfg.dataset['name']}.json names no same_rows_as and model: not "
                         "another embedding of a known bundle")
    if int(bundle_meta.get("dim", dim)) != dim:
        raise ValueError(f"{cfg.dataset['name']}.json says dim {bundle_meta.get('dim')}, the "
                         f"bundle has {dim}")
    theirs = sibling_meta if sibling_meta is not None else _bundle_meta(sibling_bundle)
    model, their_model = str(bundle_meta["model"]), str(theirs.get("model"))
    out = {"model": model, "model_short": SHORT.get(model, model), "dim": dim,
           "bundle": cfg.dataset["name"], "same_rows_as": sibling_bundle,
           "label": EMBEDDING_LABELS[cfg.name], "results_only": True,
           "sibling": {"experiment": sibling, "bundle": sibling_bundle,
                       "model": theirs.get("model"),
                       "model_short": SHORT.get(their_model, theirs.get("model")),
                       "dim": theirs.get("dim")},
           "note": EMBEDDING_NOTE, "graph_kind": graph_kind,
           "references": list(getattr(cfg, "references", []) or [])}
    if graph_kind == "hnsw":
        out["reference_note"] = FAISS_HNSW_ONLY
    return out


# ---------------------------------------------------------------- query text, checked

def query_text_check(bundle_meta: dict, store_meta: dict, n_train: int, n_test: int,
                     store_counts: dict) -> tuple[bool, dict]:
    """Whether the sibling's verified text file holds this bundle's query rows: the
    bundle's json must say it has the text file's bundle's rows, its own row check against
    the fresh-query record must have passed, every query-row digest must be the text
    file's, the recipe (all but the model) must match, and the train / test counts must be
    the text file's. (ok, the facts compared)."""
    rows = (bundle_meta.get("row_checks") or {}).get("query_rows") or {}
    have, want = rows.get("have") or {}, rows.get("want") or {}
    recipe = store_meta.get("recipe") or {}
    digest = store_meta.get("query_rows_digest")
    checks = {
        "same_rows_as": [bundle_meta.get("same_rows_as"), store_meta.get("bundle")],
        "row_check_ok": [rows.get("ok"), True],
        "query_rows_digest": [bundle_meta.get("query_rows_digest"), digest],
        "row_check_have_digest": [have.get("query_rows_digest"), digest],
        "row_check_want_digest": [want.get("query_rows_digest"), digest],
        "n_corpus": [have.get("n_corpus"), store_meta.get("n_corpus")],
        "n_queries_source": [have.get("n_queries_source"), store_meta.get("n_queries_source")],
        "n_query_rows": [have.get("n_query_rows"),
                         (store_counts.get("train") or 0) + (store_counts.get("test") or 0)],
        "n_train": [n_train, store_counts.get("train")],
        "n_test": [n_test, store_counts.get("test")],
        **{f"recipe.{k}": [bundle_meta.get(k), recipe.get(k)] for k in SAME_RECIPE},
    }
    ok = digest is not None and all(a == b and a is not None for a, b in checks.values())
    failed = [k for k, (a, b) in checks.items() if a != b or a is None]
    return ok, {"compared": {k: {"bundle": a, "text_file": b} for k, (a, b) in checks.items()},
                "failed": failed}


def query_texts(ws, rows) -> tuple[dict | None, dict]:
    """{test_index: text} from the bge-small sibling's verified text file when the rows
    are proved equal (`query_text_check`), else None and the reason."""
    from .text import TextStore
    meta, sibling_bundle = ws.bundle.meta or {}, (ws.bundle.meta or {}).get("same_rows_as")
    unavailable = {"status": "unavailable", "embedding": meta.get("model")}
    if not sibling_bundle:
        return None, {**unavailable, "reason": "the bundle names no bundle whose rows it holds"}
    try:
        store = TextStore.open(sibling_bundle)
    except Exception as err:  # an unverified file gives no text, never wrong text
        return None, {**unavailable, "reason": f"{sibling_bundle}'s text file refused: {err}"}
    if store is None:
        return None, {**unavailable, "reason": f"no text file for {sibling_bundle}; build it "
                      f"once with `PYTHONPATH=python ./.venv/bin/python -m demo.text --bundle "
                      f"{sibling_bundle}`"}
    counts = dict(store.db.execute("select split, count(*) from queries group by split"))
    ok, facts = query_text_check(meta, store.meta, len(ws.bundle.train), len(ws.bundle.test),
                                 counts)
    if not ok:
        return None, {**unavailable, "row_check": facts,
                      "reason": f"query rows not proved equal to {sibling_bundle}'s text file "
                                f"(differs in {', '.join(facts['failed'])}): text unavailable"}
    got = store.queries(rows)
    missing = [int(i) for i in rows if int(i) not in got]
    if missing:
        raise RuntimeError(f"the text file has no text for test queries {missing[:10]}")
    return ({str(int(i)): got[int(i)]["text"] for i in rows},
            {"status": "available", "field": "query_text", "namespace": "msmarco query",
             "keys": "test_index (as a string)", "reused_from": sibling_bundle,
             "reuse": f"the text file of {sibling_bundle} (bge-small), reused because this "
                      f"bundle's query rows are proved equal to it (row_check); the text is "
                      "the same, the vectors are this embedding's",
             "row_check": facts, **store.verification()})


def add_meta(meta: dict, ws, repo: Path) -> None:
    """The embedding block, label and sections, into an export / groups / replays meta."""
    cfg, kind = ws.config, ws.graph.kind
    meta.update(embedding=block(cfg, ws.bundle.meta or {}, int(ws.bundle.base.shape[1]), kind),
                label=EMBEDDING_LABELS[cfg.name], embedding_note=EMBEDDING_NOTE,
                results_only=True, sections=sections(repo, cfg.name, kind))
    meta.setdefault("note", EMBEDDING_NOTE)  # the groups file's own note is kept
