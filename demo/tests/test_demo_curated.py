"""demo/curated.py: every curated id is a member of its group, lists hold no duplicates or
near-duplicates, #2193 leads Hard where it is a member, the output is deterministic and
sized as stated. The server's endpoint is tested in app/tests/test_server.py."""
import json

import numpy as np
import pytest

import demo.curated as C
from demo.export import write as write_export
from demo.groups import build as build_groups
from demo.load import REPO

from .conftest import CONFIG

FIXTURE = REPO / "demo" / "fixtures" / "curated_msmarco1m_0.95.json"


def _toy(n=2500, dim=8, seed=0):
    """A bb.groups/1-shaped doc: 2,500 test indices including 2193, texts with repeats
    and one near-identical vector, groups of every status."""
    rng = np.random.default_rng(seed)
    ids = np.sort(rng.choice(5000, n, replace=False))
    if 2193 not in ids:
        ids[0] = 2193
        ids = np.sort(ids)
    vectors = rng.normal(size=(5000, dim))
    twin = int(ids[ids != 2193][5])
    vectors[twin] = vectors[2193] + 1e-3 * rng.normal(size=dim)  # cosine ~1 to 2193
    texts = {str(int(i)): f"query {int(i)}" for i in ids}
    same = [int(i) for i in ids[ids != 2193][10:40]]
    for i in same:  # 30 queries whose texts normalise to one string
        texts[str(i)] = "What is  Seasickness?!" if i % 2 else "what is seasickness"
    extra = rng.integers(-500, 2000, n).tolist()
    pos = {int(i): p for p, i in enumerate(ids)}
    hard = sorted(set(same + [2193, twin] + [int(i) for i in ids[100:400]]))
    groups = {
        "all": {"label": "All queries", "version": "all@1", "count": n,
                "members": [int(i) for i in ids]},
        "hard": {"label": "Hard", "version": "hard@1", "count": len(hard), "members": hard},
        "later_stop": {"label": "Later stop", "version": "later_stop@1", "count": 0,
                       "members": []},
        "more_work_or_lower_recall": {"label": "More work or lower recall",
                                      "version": "more_work_or_lower_recall@1", "count": 7,
                                      "members": [int(i) for i in ids[1000:1007]]},
        "easy": {"label": "Easy", "version": "easy@1", "count": 625,
                 "members": [int(i) for i in ids[:625]]},
        "typical_savings": {"label": "Typical savings", "version": "typical_savings@1",
                            "count": None, "members": None, "reason": "no match here"}}
    doc = {"schema": "bb.groups/1", "meta": {"generated": {"git_sha": "toy"}},
           "test_index": [int(i) for i in ids],
           "need_dist": rng.integers(100, 5000, n).tolist(), "query_text": texts,
           "targets": {"0.95": {"rows": {"extra_dist": extra}, "groups": groups}}}
    return doc, vectors, twin, same, pos


def _check(doc, curated, vectors):
    ids = doc["test_index"]
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    texts = doc.get("query_text")
    for key, t in curated["targets"].items():
        src = doc["targets"][key]
        for g, block in t["groups"].items():
            members = src["groups"][g]["members"]
            assert block["group_size"] == src["groups"][g]["count"]
            assert block["count"] == len(block["ids"]) == len(block["items"])
            assert [it["test_index"] for it in block["items"]] == block["ids"]
            if members is None:
                assert block["status"] == "unavailable" and not block["ids"]
                continue
            assert set(block["ids"]) <= set(members)
            assert len(set(block["ids"])) == len(block["ids"])
            assert block["count"] <= C.LIST_MAX
            want = min(C.LIST_MAX, len(members))
            assert block["count"] == want or \
                block["count"] + len(block["rejected"]) == len(members)
            pins = block["pinned"]
            assert block["ids"][:len(pins)] == pins
            rest = block["items"][len(pins):]
            assert [(it["outcome"], it["test_index"]) for it in rest] == \
                sorted((it["outcome"], it["test_index"]) for it in rest)
            for listed in (block["ids"],):
                x = unit[listed]
                cos = x @ x.T - 2 * np.eye(len(listed))
                assert len(listed) < 2 or cos.max() < C.COSINE_MAX
                if texts is not None:
                    keys = [C.normalise(texts[str(i)]) for i in listed]
                    assert len(set(keys)) == len(keys)
        union = [i for g in C.GROUP_ORDER for i in t["groups"][g]["ids"]]
        assert set(t["all"]["ids"]) <= set(union) and len(set(t["all"]["ids"])) == \
            len(t["all"]["ids"])
        first = list(dict.fromkeys(union))
        kept = [i for i in first if i in set(t["all"]["ids"])]
        assert t["all"]["ids"] == kept  # stable order: first place in the group order
        dropped = {d["test_index"] for d in t["all"]["dropped"]}
        assert set(first) == set(t["all"]["ids"]) | dropped
    assert set(ids) >= {i for t in curated["targets"].values() for i in t["all"]["ids"]}


def test_toy_lists_pin_2193_reject_near_duplicates_and_cover_the_bins():
    doc, vectors, twin, same, _ = _toy()
    got = C.build(doc, vectors, "toy")
    _check(doc, got, vectors)
    t = got["targets"]["0.95"]
    hard = t["groups"]["hard"]
    assert hard["ids"][0] == 2193 and hard["pinned"] == [2193]
    assert twin not in hard["ids"]
    assert len({C.normalise(doc["query_text"][str(i)]) for i in hard["ids"]}) == C.LIST_MAX
    assert sum(i in same for i in hard["ids"]) <= 1
    assert hard["count"] == C.LIST_MAX and hard["bins"] == C.LIST_MAX
    bins = {it["bin"] for it in hard["items"]}
    rejected_bins = len(hard["rejected"]) > 0
    assert len(bins) >= C.LIST_MAX - 2 or rejected_bins
    assert t["groups"]["later_stop"]["status"] == "empty" and \
        t["groups"]["later_stop"]["count"] == 0
    assert t["groups"]["more_work_or_lower_recall"]["count"] == 7  # all of a small group
    assert t["groups"]["typical_savings"]["status"] == "unavailable"
    assert t["groups"]["typical_savings"]["reason"] == "no match here"
    assert t["groups"]["easy"]["pinned"] == [] and t["all"]["ids"][0] == 2193
    assert t["groups"]["easy"]["measure"]["name"] == "need_dist"
    assert json.loads(json.dumps(got)) == got


def test_no_bin_is_skipped_without_a_rejection():
    doc, vectors, *_ = _toy(seed=1)
    doc.pop("query_text")
    vectors = np.random.default_rng(5).normal(size=(5000, 64))  # no near pair at 0.92
    t = C.build(doc, vectors, "toy")["targets"]["0.95"]
    easy = t["groups"]["easy"]
    assert not easy["rejected"] and sorted(it["bin"] for it in easy["items"]) == \
        list(range(C.LIST_MAX))
    assert "vector cosine" in easy["criteria"] and "text" not in easy["items"][0]


def test_output_is_deterministic_and_seeds_differ_by_list():
    doc, vectors, *_ = _toy()
    a, b = C.build(doc, vectors, "toy"), C.build(doc, vectors, "toy")
    assert a == b
    seeds = {g["seed"] for g in a["targets"]["0.95"]["groups"].values()}
    assert len(seeds) == len(C.GROUP_ORDER)
    other = C.build(doc, vectors, "toy2")["targets"]["0.95"]["groups"]["easy"]["ids"]
    assert other != a["targets"]["0.95"]["groups"]["easy"]["ids"]


def test_normalise():
    assert C.normalise("  What_is  SEASICKNESS?! ") == "what is seasickness"
    assert C.normalise("ﬁle") == "file"  # NFKC


def test_synthetic_experiment(demo_doc, demo_ws, demo_data, tmp_path):
    write_export(demo_doc, CONFIG["name"])
    doc = build_groups(demo_ws.config, progress=lambda text: None)
    got = C.build(doc, demo_ws.bundle.test, CONFIG["name"])
    _check(doc, got, np.asarray(demo_ws.bundle.test, np.float64))
    assert set(got["targets"]) == set(doc["targets"])
    path = C.write(got, CONFIG["name"], tmp_path)
    assert json.loads(path.read_text()) == got
    with pytest.raises(ValueError, match="bb.groups/1"):
        C.build({"schema": "x"}, demo_ws.bundle.test, "x")


@pytest.mark.skipif(not FIXTURE.exists(), reason="fixture not generated")
def test_fixture_slice():
    doc = json.loads(FIXTURE.read_text())
    assert doc["schema"] == C.SCHEMA and list(doc["targets"]) == ["0.95"]
    t = doc["targets"]["0.95"]
    assert t["groups"]["hard"]["ids"][0] == 2193 and t["all"]["ids"][0] == 2193
    assert t["groups"]["hard"]["items"][0]["text"] == "define seasickness"
    for g in C.GROUP_ORDER:
        assert t["groups"][g]["count"] == min(C.LIST_MAX, t["groups"][g]["group_size"])
