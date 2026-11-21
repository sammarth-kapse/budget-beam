"""demo/groups.py: group membership, paired means and the distance ratio over matched
fixed ef, checked against the export on the synthetic space, plus the edge cases the
Results page must tell apart (empty, unavailable, both flags, legacy exports)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from budget_beam.evaluate import paired_ratio_ci

from demo.export import write as write_export
from demo.groups import (GROUPS, INTERVAL_MIN_N, SCHEMA, build, legacy_group_count,
                         need_work, target_block, write)

from .conftest import CONFIG


@pytest.fixture(scope="module")
def groups_doc(demo_doc, demo_ws, demo_data):
    write_export(demo_doc, CONFIG["name"])
    return build(demo_ws.config, progress=lambda text: None)


def test_groups_follow_their_rules_and_equal_the_export(groups_doc, demo_doc):
    assert groups_doc["schema"] == SCHEMA
    assert groups_doc["meta"]["checks"]["status"] == "equal"
    ids = np.array(groups_doc["test_index"])
    n = len(ids)
    assert n == demo_doc["meta"]["n"] and len(set(ids.tolist())) == n
    need = np.array(groups_doc["need_dist"])
    for key, t in groups_doc["targets"].items():
        g, rows = t["groups"], t["rows"]
        assert g["all"]["count"] == n and g["all"]["members"] == ids.tolist()
        q = n // 4
        easy = ids[np.lexsort((ids, need))[:q]]
        assert g["easy"]["members"] == sorted(easy.tolist())
        if t["matched"]["status"] != "available":
            for name, spec in GROUPS.items():
                if spec["needs_match"]:
                    assert g[name]["status"] == "unavailable" and g[name]["count"] is None
            continue
        bb_stop, fm_stop = np.array(rows["bb_stop"]), np.array(rows["fm_stop"])
        bb_d, fm_d = np.array(rows["bb_dist"]), np.array(rows["fm_dist"])
        bb_r, fm_r = np.array(rows["bb_recall"]), np.array(rows["fm_recall"])
        assert np.array_equal(np.array(rows["extra_dist"]), bb_d - fm_d)
        assert np.allclose(np.array(rows["recall_change"]), bb_r - fm_r)
        hard = ids[(bb_stop > fm_stop) & (bb_r > fm_r)]
        flagged = ids[(bb_d > fm_d) | (bb_r < fm_r)]
        assert g["hard"]["members"] == hard.tolist()
        assert g["more_work_or_lower_recall"]["members"] == flagged.tolist()
        assert g["later_stop"]["members"] == ids[bb_stop > fm_stop].tolist()
        saving = fm_d - bb_d
        assert g["typical_savings"]["members"] == sorted(
            ids[np.lexsort((ids, saving))[q:n - q]].tolist())
        picks = demo_doc["targets"][key]["picks"]
        for name, pick in (("hard", "hard"), ("more_work_or_lower_recall", "loss"),
                           ("later_stop", "hard_median")):
            assert g[name]["count"] == (picks[pick]["pool"] if picks[pick] else 0)
        fc = t["flag_counts"]
        assert fc["either"] == len(flagged) == fc["more_work"] + fc["lower_recall"] - fc["both"]
        for name in GROUPS:
            members = g[name]["members"]
            if not members:
                continue
            pos = np.searchsorted(ids, members)
            m = g[name]["means"]
            assert m["budget_beam"]["n"] == len(members)
            assert m["budget_beam"]["dist_mean"] == pytest.approx(bb_d[pos].mean())
            assert m["fixed_matched"]["recall_mean"] == pytest.approx(fm_r[pos].mean())
            r = g[name]["vs_fixed_matched"]["budget_beam"]
            assert r["estimate"] == pytest.approx(fm_d[pos].mean() / bb_d[pos].mean())
            assert g[name]["vs_fixed_matched"]["fixed_matched"]["status"] == "reference"
            if len(members) >= INTERVAL_MIN_N:
                assert (r["estimate"], r["low"], r["high"]) == pytest.approx(
                    paired_ratio_ci(fm_d[pos].astype(float), bb_d[pos].astype(float)))
            else:
                assert r["low"] is None and r["high"] is None
            assert g[name]["time"]["status"] == "unavailable"


def test_written_and_served_shape(groups_doc, demo_data):
    path = write(groups_doc, CONFIG["name"])
    assert path.parent.name == "groups" and path.parent.parent.name == "demo"
    back = json.loads(path.read_text())
    assert back["targets"].keys() == groups_doc["targets"].keys()


def _runs(bb, fm):
    def run(stop, nd, rec):
        n = len(stop)
        return {"stop": np.array(stop), "ndist": np.array(nd), "nexp": np.array(nd) // 10,
                "recall": np.array(rec, float), "calls": np.zeros(n, int)}
    return {"budget_beam": run(*bb), "fixed_matched": run(*fm)}


MATCHED = {"budget_beam_in_range": True, "list_size": 40}


def test_eligible_empty_group_is_empty_not_unknown():
    ids = np.arange(8) * 3
    runs = _runs(([16] * 8, [100] * 8, [1.0] * 8), ([40] * 8, [300] * 8, [1.0] * 8))
    t = target_block(ids, runs, ["fixed_matched", "budget_beam"], MATCHED,
                     np.arange(8), np.zeros(8, bool), paired_ratio_ci)
    for name in ("hard", "later_stop", "more_work_or_lower_recall"):
        g = t["groups"][name]
        assert (g["status"], g["count"], g["members"]) == ("empty", 0, [])
        assert g["vs_fixed_matched"]["budget_beam"]["status"] == "empty"
    assert t["groups"]["all"]["vs_fixed_matched"]["budget_beam"]["estimate"] == 3.0


def test_unavailable_match_keeps_all_and_easy():
    ids = np.arange(8)
    runs = _runs(([16] * 8, [100] * 8, [1.0] * 8), ([40] * 8, [300] * 8, [1.0] * 8))
    del runs["fixed_matched"]
    t = target_block(ids, runs, ["budget_beam"], {"budget_beam_in_range": False,
                                                  "list_size": 1012},
                     np.arange(8), np.zeros(8, bool), paired_ratio_ci)
    assert t["matched"]["status"] == "budget_beam_out_of_range"
    assert t["matched"]["list_size"] == 1012
    assert t["groups"]["hard"]["status"] == "unavailable"
    assert t["groups"]["hard"]["count"] is None
    assert t["groups"]["all"]["count"] == 8 and t["groups"]["easy"]["count"] == 2
    assert t["groups"]["all"]["vs_fixed_matched"]["status"] == "unavailable"
    assert "fm_dist" not in t["rows"]


def test_both_flags_on_one_query_count_once_and_hard_overlaps():
    ids = np.array([5, 9, 12, 20])
    # 5: more work and lower recall; 9: hard (later, more work, more recall); 12, 20: saving
    runs = _runs(([64, 96, 16, 16], [900, 1500, 100, 120], [0.8, 1.0, 1.0, 1.0]),
                 ([40, 40, 40, 40], [500, 500, 500, 500], [0.9, 0.7, 1.0, 1.0]))
    t = target_block(ids, runs, ["fixed_matched", "budget_beam"], MATCHED,
                     np.array([3, 1, 4, 2]), np.array([False, True, False, False]),
                     paired_ratio_ci)
    g = t["groups"]
    assert g["more_work_or_lower_recall"]["members"] == [5, 9]
    assert t["flag_counts"] == {"more_work": 2, "lower_recall": 1, "both": 1, "either": 2}
    assert g["hard"]["members"] == [9] and t["overlap"]["hard_and_more_work_or_lower_recall"] == 1
    assert g["hard"]["replay_members"] == [9]
    assert t["rows"]["more_work"] == [True, True, False, False]
    assert t["rows"]["lower_recall"] == [True, False, False, False]
    assert g["easy"]["members"] == [9]  # q = 1, the least need_dist
    # ties broken by test index: savings are -400, -1000, 400, 380 -> central half
    assert g["typical_savings"]["members"] == [5, 20]


def test_need_work_from_list_curves():
    nan = np.nan
    rec = np.array([[nan, nan, 0.5, 1.0, 1.0], [nan, nan, 0.5, 0.5, 0.5]])
    work = np.zeros((2, 5, 2), int)
    work[:, :, 0] = [[0, 0, 10, 20, 30], [0, 0, 11, 21, 31]]
    lists, dist = need_work(rec, work, k=2)
    assert lists.tolist() == [3, 2] and dist.tolist() == [20, 11]


@pytest.mark.parametrize("meta,target,group,status,count", [
    ({"n": 2500, "picks": ["hard"]}, {"fixed_matched": {"budget_beam_in_range": True,
     "list_size": 100, "losses": 3}, "picks": {"hard": None, "loss": {"pool": 3}}},
     "hard", "known", 0),
    ({"n": 2500, "picks": ["hard"]}, {"fixed_matched": {"budget_beam_in_range": True,
     "list_size": 100, "losses": 22}, "picks": {"hard": {"pool": 17}, "loss": {"pool": 19}}},
     "more_work_or_lower_recall", "known", 19),
    ({"n": 2500, "picks": ["hard"]}, {"fixed_matched": {"budget_beam_in_range": True,
     "list_size": 100, "losses": 0}, "picks": {"hard": None, "loss": None}},
     "more_work_or_lower_recall", "known", 0),
    ({"n": 2500, "picks": ["hard"]}, {"fixed_matched": {"budget_beam_in_range": False,
     "list_size": 1012, "losses": 7}, "picks": {"hard": None}}, "hard", "unavailable", None),
    ({"n": 500}, {"fixed_matched": {"budget_beam_in_range": True, "list_size": 100},
     "picks": {"hard": None}}, "hard", "unknown", None),
    ({"n": 2500, "picks": ["hard"]}, {"fixed_matched": {"budget_beam_in_range": True,
     "list_size": 100}, "picks": {}}, "easy", "unknown", None),
    ({"n": 2500}, {"fixed_matched": {}}, "all", "known", 2500),
])
def test_legacy_counts(meta, target, group, status, count):
    got = legacy_group_count({"meta": meta, "targets": {"0.95": target}}, "0.95", group)
    assert (got["status"], got["count"]) == (status, count)


def test_at_target_and_text_say_why_they_are_missing(groups_doc):
    """The synthetic space has no committed quiet-run records and no source text: every
    group keeps every method with a status and a reason, never a number, and the group's
    time stays unavailable; no query_text, with the reason in meta."""
    meta = groups_doc["meta"]
    assert "query_text" not in groups_doc
    assert meta["query_text"]["status"] == "unavailable" and meta["query_text"]["reason"]
    assert meta["at_target"]["min_n"] == INTERVAL_MIN_N
    assert meta["checks"]["at_target"]["values_checked"] == 0
    assert "demo.replays --exp" in meta["replay_store"]["generate"]
    for t in groups_doc["targets"].values():
        for name, g in t["groups"].items():
            if g["members"] is None or not g["count"]:
                assert g["at_target"] is None and g["time"]["status"] == "unavailable"
                continue
            assert set(g["at_target"]) == set(t["methods"])
            for m, block in g["at_target"].items():
                assert block["status"] != "available" and block["reason"], (name, m)
            fm = g["at_target"]["fixed_matched"]
            if t["matched"]["status"] == "available":
                assert fm["status"] == "not_a_curve"
            else:
                assert (fm["status"], fm["reason"]) == ("unavailable", t["matched"]["reason"])
            assert g["time"]["status"] == "unavailable"
        all_at = t["groups"]["all"]["at_target"]
        for m in ("one_shot_best", "one_shot_chosen"):
            assert all_at[m]["pair_vs_budget_beam"] is None
            assert all_at[m]["pair_vs_budget_beam_reason"].startswith("no same-night pair")
    for spec in GROUPS.values():
        assert "half-B" not in spec["rule"] and "held-out" not in spec["rule"]


def test_no_method_is_dropped(groups_doc):
    """Every method is listed at every target; one with no counted run says why, and has
    no means or counted ratio rather than a made-up one."""
    from demo.methods import METHODS
    for t in groups_doc["targets"].values():
        assert t["methods"] == list(METHODS)
        for m, why in t["not_run"].items():
            assert m in METHODS and why
        for g in t["groups"].values():
            if g["members"] is None:
                continue
            assert set(g["means"]) == set(METHODS) - set(t["not_run"])
            if g["count"] and g["at_target"] is not None:
                assert set(g["at_target"]) == set(METHODS)


def test_every_representative_is_a_member(groups_doc):
    for key, t in groups_doc["targets"].items():
        for name, g in t["groups"].items():
            rep = g.get("representative")
            if rep is None:
                assert name == "all" or g.get("representative_reason"), (key, name)
                continue
            assert g["members"] and rep["test_index"] in g["members"], (key, name)
            assert rep["in_group"] is True


def test_a_representative_outside_its_group_follows_the_rule_among_members():
    """The export's Easy pick ranks Budget Beam's distances over all queries; where that
    query is not in Easy (the plain-search ranking), the rule is applied to Easy's
    members: smallest Budget Beam distances, ties by test index."""
    ids = np.arange(8)
    runs = _runs(([16] * 8, [50, 400, 300, 300, 900, 900, 900, 900], [1.0] * 8),
                 ([40] * 8, [500] * 8, [1.0] * 8))
    need = np.array([9, 1, 2, 3, 5, 6, 7, 8])  # query 0 is not in the easiest quarter
    picks = {"easy": {"test_index": 0, "rule": "smallest Budget Beam distances; ties by "
                      "test index"}, "hard": None, "hard_median": None, "loss": None,
             "typical": None}
    t = target_block(ids, runs, ["fixed_matched", "budget_beam"], MATCHED, need,
                     np.zeros(8, bool), paired_ratio_ci, picks)
    easy = t["groups"]["easy"]
    assert easy["members"] == [1, 2]
    assert easy["representative"]["test_index"] == 2  # 300 < 400
    assert easy["representative"]["replaces"]["test_index"] == 0
    assert t["groups"]["hard"]["representative"] is None
    assert t["groups"]["hard"]["representative_reason"]


REAL_DATA = Path(os.environ.get("BUDGET_BEAM_DATA", "data"))  # before conftest's tmp dir
REPO = Path(__file__).resolve().parents[2]
REAL_FILES = [("fixture", p) for p in sorted((REPO / "demo/fixtures").glob("groups_*_0.*.json"))
              if not p.name.startswith("groups_at_target")
              ] + [("data", REAL_DATA / "demo/groups" / f"{e}.json") for e in
                   ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m")]


@pytest.mark.parametrize("kind,path", REAL_FILES, ids=lambda v: getattr(v, "name", v))
def test_real_groups_keep_methods_pairs_and_representatives(kind, path):
    """The committed fixtures and the generated groups files: every method listed, group
    all's pair_vs_budget_beam equal to the committed pair records exactly, and every
    representative a member of its group."""
    from demo.methods import METHODS
    if not path.exists():
        pytest.skip(f"{path} not generated")
    doc = json.loads(path.read_text())
    exp = doc["meta"]["experiment"]
    seen = 0
    for t in doc["targets"].values():
        assert t["methods"] == list(METHODS)
        for name, g in t["groups"].items():
            rep = g.get("representative")
            if rep is not None:
                assert rep["test_index"] in g["members"], (name, rep)
            elif name != "all":
                assert g["representative_reason"]
    for key, t in doc["targets"].items():
        assert t["methods"][0] == "fixed_matched" and "one_shot_best" in t["methods"]
        at = t["groups"]["all"]["at_target"]
        for m in ("one_shot_best", "one_shot_chosen"):
            pair = at[m]["pair_vs_budget_beam"]
            if pair is None:
                assert at[m]["pair_vs_budget_beam_reason"]
                continue
            assert "above 1 = Budget Beam is cheaper" in pair["direction"]
            for cost, suffix in (("time", "seconds"), ("dist", "ndist")):
                rel = f"results/{exp}/tuned/caps_timed/v1_vs_{m}_{key}_{suffix}.json"
                rec = json.loads((REPO / rel).read_text())
                ratio = [None if v is None or v != v else v for v in rec["ratio"]]
                got = pair[cost]
                assert [got["ratio"], got["low"], got["high"]] == ratio
                assert got["verdict"] == rec["verdict"] and got["record"] == rel
                assert got["made_at"] == rec["git_sha"]
                seen += 1
    assert seen > 0 or kind == "fixture"  # every whole file has timed pairs


def test_wording_says_test_queries_and_notes_the_match(groups_doc, demo_doc):
    """Round 2 wording: the backend's screen strings carry the agreed phrases."""
    from pathlib import Path

    from demo.wording import MATCHED_NOTE, TEST_QUERIES
    root = Path(__file__).resolve().parents[2]
    for path in [*root.glob("demo/*.py"), *root.glob("app/server/*.py")]:
        assert "never used to train" not in path.read_text(), path
    assert TEST_QUERIES.replace("test queries", "test query") in GROUPS["all"]["rule"]
    meta = groups_doc["meta"]
    assert meta["ratio"]["note"] == MATCHED_NOTE and MATCHED_NOTE in meta["note"]
    assert meta["method_notes"] == {"fixed_matched": MATCHED_NOTE}
    for t in groups_doc["targets"].values():
        assert t["matched"]["note"] == MATCHED_NOTE
    for t in demo_doc["targets"].values():
        assert t["fixed_matched"]["note"] == MATCHED_NOTE
    assert demo_doc["meta"]["method_notes"]["fixed_matched"] == MATCHED_NOTE


@pytest.mark.parametrize("raw,status,reason", [
    ("not timed (grid at32)", "not_timed", "not timed (rule on the at32 grid)"),
    ("not timed (cap 512)", "not_timed", "not timed (cap 512)"),
    ("no rule (rival_choice reached nothing on half A)", "unavailable",
     "no rule chosen at this target"),
    ("no cap reaches the target on half A", "unavailable",
     "no cap chosen at this target (none reaches it on the calibration queries)"),
])
def test_untimed_tuned_rows_get_plain_reasons(raw, status, reason):
    from demo.quiet_runs import plain_status
    assert plain_status(raw) == (status, reason)
    assert "half A" not in reason and "rival_choice" not in reason
