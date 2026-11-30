"""Task UI-EB: another embedding of the same rows (bge-base, DECISIONS 71) on the Results
page only. Its export, groups and replays carry the embedding and its bge-small sibling;
a section with no record of its own says "not run for this embedding" and is never
filled; query text is reused only when the rows are proved equal; the live engine and
the Load Test page refuse it; other experiments' exports gain nothing."""
import json
import sqlite3

import pytest

from budget_beam.experiments.setup import ExperimentConfig, open_workspace

from demo import embedding as EB
from demo import export as E
from demo import groups as G
from demo import replays as R
from demo import wording as W
from demo.live import Live
from demo.text import text_path

from .conftest import CONFIG

VARIANT = dict(CONFIG, name="demo_unit_bgebase",
               dataset=dict(CONFIG["dataset"], name="synth_demo_bgebase"))
DIGEST = "0123456789abcdef0123456789abcdef"
RECIPE = {"source": "BeIR/msmarco", "query_prefix": "Represent: ", "sample_seed": 0,
          "normalized": True}
EMB_KEYS = ("embedding", "embedding_note", "label", "note", "results_only", "sections")
quiet = lambda text: None  # noqa: E731


def variant_meta(n_train: int, n_test: int, digest: str = DIGEST) -> dict:
    have = {"query_rows_digest": digest, "n_corpus": 100, "n_queries_source": 50,
            "n_query_rows": n_train + n_test}
    return {**RECIPE, "model": "BAAI/bge-base-en-v1.5", "same_rows_as": "synth_demo_unit",
            "query_rows_digest": digest,
            "row_checks": {"query_rows": {"have": have, "want": dict(have), "ok": True}}}


def write_text_store(bundle: str, n_train: int, n_test: int) -> None:
    path = text_path(bundle)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    db.executescript("create table meta (key text primary key, value text);"
                     "create table queries (split text, idx integer, source_row integer, "
                     "query_id text, text text, primary key (split, idx));")
    meta = {"bundle": bundle, "recipe": {**RECIPE, "model": "BAAI/bge-small-en-v1.5"},
            "query_rows_digest": DIGEST, "n_corpus": 100, "n_queries_source": 50,
            "verified": {"ok": True, "threshold": 0.9999,
                         "queries": {"n": 4, "cos_min": 1.0}, "passages": {"n": 4, "cos_min": 1.0}}}
    db.executemany("insert into meta values (?, ?)", [(k, json.dumps(v)) for k, v in meta.items()])
    rows = [("train", i, i, f"q{i}", f"train {i}") for i in range(n_train)]
    rows += [("test", i, n_train + i, f"t{i}", f"test query {i}") for i in range(n_test)]
    db.executemany("insert into queries values (?, ?, ?, ?, ?)", rows)
    db.commit()
    db.close()


@pytest.fixture(scope="module")
def variant(demo_data, demo_ws, tmp_path_factory):
    """A synthetic second embedding of synth_demo_unit's rows, registered as one."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(EB.SIBLINGS, VARIANT["name"], CONFIG["name"])
        mp.setitem(W.EMBEDDING_LABELS, VARIANT["name"], "Synthetic · HNSW · bge-base")
        ws = open_workspace(ExperimentConfig(**VARIANT))
        n_train, n_test = len(ws.bundle.train), len(ws.bundle.test)
        path = demo_data / f"{VARIANT['dataset']['name']}.json"
        path.write_text(json.dumps({**json.loads(path.read_text()),
                                    **variant_meta(n_train, n_test)}))
        write_text_store("synth_demo_unit", n_train, n_test)
        repo = tmp_path_factory.mktemp("eb_repo")
        (repo / "results" / VARIANT["name"] / "pareto").mkdir(parents=True)
        cfg = ExperimentConfig(**VARIANT)
        yield {"cfg": cfg, "repo": repo, "doc": E.build(cfg, repo=repo, progress=quiet),
               "n": (n_train, n_test), "meta_path": path}
        text_path("synth_demo_unit").unlink()


def test_export_carries_the_embedding_and_never_fills_a_missing_section(variant):
    meta = variant["doc"]["meta"]
    emb = meta["embedding"]
    assert emb["model"] == "BAAI/bge-base-en-v1.5" and emb["model_short"] == "bge-base"
    assert emb["dim"] == meta["dim"] and emb["sibling"]["experiment"] == CONFIG["name"]
    assert emb["sibling"]["bundle"] == "synth_demo_unit" and emb["results_only"] is True
    assert emb["note"] == meta["note"] == W.EMBEDDING_NOTE
    assert "a separate run from bge-small, not paired" in W.EMBEDDING_NOTE
    assert emb["reference_note"] == W.FAISS_HNSW_ONLY  # an HNSW graph
    assert meta["label"] == "Synthetic · HNSW · bge-base"
    assert set(meta["sections"]) == {"authors", "tuned_pareto", "holdout", "k", "loaded",
                                     "realload", "overhead", "ssd"}
    for sec in meta["sections"].values():
        assert sec["status"] == W.NOT_RUN_FOR_EMBEDDING and sec["reason"]
    for t in variant["doc"]["targets"].values():
        rec = t["recorded"]
        assert rec["sections"] == meta["sections"] and rec["embedding_note"] == W.EMBEDDING_NOTE
        assert rec["authors"]["status"] == W.NOT_RUN_FOR_EMBEDDING
        assert rec["authors"]["rows"] == []  # never borrowed from the sibling


def test_a_section_with_records_is_recorded(variant, tmp_path):
    (tmp_path / "results" / "x" / "baselines").mkdir(parents=True)
    (tmp_path / "results" / "x_k100").mkdir(parents=True)
    got = EB.sections(tmp_path, "x", "nsg")
    assert got["authors"] == {"status": "recorded", "folders": ["results/x/baselines"]}
    assert got["k"] == {"status": "recorded", "folders": ["results/x_k100"]}
    assert got["holdout"]["status"] == W.NOT_RUN_FOR_EMBEDDING
    assert "HNSW only" in EB.sections(tmp_path, "y", "nsg")["authors"]["reason"]


def test_other_exports_gain_nothing(demo_doc):
    assert not set(EMB_KEYS) & set(demo_doc["meta"])
    for t in demo_doc["targets"].values():
        assert "sections" not in t["recorded"] and "embedding_note" not in t["recorded"]
        assert t["recorded"]["authors"] is None


def test_groups_reuse_the_text_only_when_the_rows_are_proved_equal(variant):
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(EB.SIBLINGS, VARIANT["name"], CONFIG["name"])
        mp.setitem(W.EMBEDDING_LABELS, VARIANT["name"], "Synthetic · HNSW · bge-base")
        E.write(variant["doc"], VARIANT["name"])
        doc = G.build(variant["cfg"], progress=quiet)
        assert doc["meta"]["query_text"]["status"] == "available"
        assert doc["meta"]["query_text"]["reused_from"] == "synth_demo_unit"
        assert doc["meta"]["query_text"]["row_check"]["failed"] == []
        assert doc["query_text"] == {str(i): f"test query {i}" for i in doc["test_index"]}
        assert doc["meta"]["embedding"]["sibling"]["experiment"] == CONFIG["name"]
        assert doc["meta"]["note"] == G.NOTE and doc["meta"]["embedding_note"] == W.EMBEDDING_NOTE
        assert doc["meta"]["sections"]["holdout"]["status"] == W.NOT_RUN_FOR_EMBEDDING
        path, saved = variant["meta_path"], variant["meta_path"].read_text()
        try:
            n_train, n_test = variant["n"]
            path.write_text(json.dumps({**json.loads(saved),
                                        **variant_meta(n_train, n_test, "f" * 32)}))
            doc = G.build(variant["cfg"], progress=quiet)
        finally:
            path.write_text(saved)
        assert doc["meta"]["query_text"]["status"] == "unavailable"
        assert "query_rows_digest" in doc["meta"]["query_text"]["reason"]
        assert "query_text" not in doc


def test_query_text_check_refuses_any_difference():
    store = {"bundle": "b", "recipe": {**RECIPE, "model": "small"}, "query_rows_digest": DIGEST,
             "n_corpus": 100, "n_queries_source": 50}
    counts = {"train": 8, "test": 2}
    meta = {**variant_meta(8, 2), "same_rows_as": "b"}
    assert EB.query_text_check(meta, store, 8, 2, counts)[0]
    bad = [({**meta, "same_rows_as": "c"}, 8, 2, counts),
           ({**meta, "query_prefix": "other"}, 8, 2, counts),
           ({**meta, "row_checks": {"query_rows": {**meta["row_checks"]["query_rows"],
                                                    "ok": False}}}, 8, 2, counts),
           ({k: v for k, v in meta.items() if k != "row_checks"}, 8, 2, counts),
           (meta, 7, 3, counts), (meta, 8, 2, {"train": 8, "test": 3})]
    for m, n_train, n_test, c in bad:
        assert not EB.query_text_check(m, store, n_train, n_test, c)[0]


def test_replays_carry_the_embedding_and_the_live_engine_refuses_it(variant, config_file,
                                                                    tmp_path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(EB.SIBLINGS, VARIANT["name"], CONFIG["name"])
        mp.setitem(W.EMBEDDING_LABELS, VARIANT["name"], "Synthetic · HNSW · bge-base")
        index = R.build(variant["cfg"], runs=1, progress=quiet, limit=2)
        assert index["embedding"]["model_short"] == "bge-base"
        assert index["sections"]["ssd"]["status"] == W.NOT_RUN_FOR_EMBEDDING
        assert index["note"] == W.EMBEDDING_NOTE and index["label"] == R.LABEL
        assert index["graph_label"] == "Synthetic · HNSW · bge-base"
        assert not R.folder(VARIANT["name"]).exists()  # --estimate writes nothing
        import yaml
        path = tmp_path / f"{VARIANT['name']}.yaml"
        path.write_text(yaml.safe_dump(VARIANT))
        with pytest.raises(ValueError, match="Results page only"):
            Live(VARIANT["name"], path, progress=quiet)



@pytest.mark.parametrize("exp", list(EB.SIBLINGS))
def test_fixtures_copy_the_records_and_fill_no_missing_section(exp):
    from demo.load import REPO
    from demo.recorded import recorded
    path = REPO / "demo" / "fixtures" / f"export_{exp}_0.95.json"
    doc = json.loads(path.read_text())
    meta = doc["meta"]
    assert meta["embedding"]["sibling"]["experiment"] == EB.SIBLINGS[exp]
    assert meta["embedding"]["model_short"] == "bge-base" and meta["embedding"]["dim"] == 768
    assert ("reference_note" in meta["embedding"]) == (meta["graph"]["kind"] == "hnsw")
    kind = meta["graph"]["kind"]
    assert meta["sections"] == EB.sections(REPO, exp, kind)
    # A string: a slice of the real export (since 46b7f2f). A dict: the records-only preview.
    fixture = meta.get("fixture")
    assert isinstance(fixture, str) or (isinstance(fixture, dict) and fixture.get("partial"))
    rec = doc["targets"]["0.95"]["recorded"]
    assert rec == json.loads(json.dumps(recorded(REPO, exp, 0.95, None, meta["sections"])))
    if meta["sections"]["authors"]["status"] == W.NOT_RUN_FOR_EMBEDDING:
        assert rec["authors"]["rows"] == []


def test_the_five_existing_experiments_are_not_embeddings():
    from demo.load import REPO
    from budget_beam.experiments.setup import load_config
    for exp in list(W.GRAPH_LABELS):
        assert not EB.is_embedding(load_config(REPO / "configs" / f"{exp}.yaml"))
    for path in (REPO / "demo" / "fixtures").glob("*.json"):
        if "bgebase" not in path.name:
            doc = json.loads(path.read_text())
            meta = (doc.get("meta") if isinstance(doc, dict) else None) or {}
            assert not {"embedding", "results_only"} & set(meta), path.name
