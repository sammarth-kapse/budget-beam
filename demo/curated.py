"""Curated Live Search lists: for every target and group, up to 25 test queries that
cover the group's range of outcomes and vary in topic.

    PYTHONPATH=python ./.venv/bin/python -m demo.curated --exp msmarco1m [msmarco1m_nsg ...]

Reads the groups file ($BUDGET_BEAM_DATA/demo/groups/<exp>.json, bb.groups/1: members,
per-query outcomes, MS MARCO query texts) and the bundle's test query vectors (only the
`test` array of $BUDGET_BEAM_DATA/<bundle>.npz); writes
$BUDGET_BEAM_DATA/demo/curated/<exp>.json and nothing else. Nothing is searched or timed:
every list is a deterministic selection from the groups file's own members and values,
so it changes only when the groups file does (its sha256 is recorded).

Selection (CRITERIA below): members sorted by the group's own outcome measure (MEASURES),
ties by test index, cut into min(25, n) equal-count quantile bins; bins are visited in
order, one query per bin per round, each bin's queries in a seeded random order
(numpy default_rng(seed), seed = crc32 of "<exp>|<target>|<group>"); a query whose
normalised text equals, or whose vector cosine to, an already chosen one is >= 0.92 is
rejected (GIST1M: vectors only). #2193 is chosen first in Hard wherever it is a member.
Each list is ordered by the measure, ties by test index, with the pinned query first.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import unicodedata
import zlib
from datetime import date
from pathlib import Path

import numpy as np

SCHEMA, VERSION = "bb.curated/1", "curated@1"
LIST_MAX = 25
COSINE_MAX = 0.92
PINNED = {"hard": (2193,)}  # the talk's example query
GROUP_ORDER = ("hard", "later_stop", "more_work_or_lower_recall", "easy", "typical_savings")
MEASURES = {
    "hard": ("extra_dist", "extra distances: Budget Beam's distances minus fixed ef "
                           "(matched)'s (positive = Budget Beam did more work)"),
    "later_stop": ("extra_dist", "extra distances: Budget Beam's distances minus fixed ef "
                                 "(matched)'s"),
    "more_work_or_lower_recall": ("extra_dist", "extra distances: Budget Beam's distances "
                                                "minus fixed ef (matched)'s"),
    "easy": ("need_dist", "the distances a plain search needs to reach its own final "
                          "recall (the group's own ranking)"),
    "typical_savings": ("saving", "distances saved: fixed ef (matched)'s distances minus "
                                  "Budget Beam's"),
}
NORMALISE = ("Unicode NFKC, case-folded, every run of characters that are not letters or "
             "digits replaced by one space, trimmed")
CRITERIA = (
    "Up to {n} test queries from this group's members at this graph and target (all of "
    "them, less near-duplicates, if the group has fewer). To cover the range of outcomes, "
    "members are sorted by {measure}, ties by test index, and cut into min({n}, group "
    "size) equal-count bins; one query is drawn from each bin in turn, in a seeded random "
    "order within the bin. To vary the topic, a query is skipped when its normalised text "
    "equals that of a query already chosen or its {space} cosine to one is {cos} or more. "
    "{pin}The list is ordered by {measure_short}, ties by test index{pin_order}.")
ALL_ORDER = ("the lists of this target in the order hard, later_stop, "
             "more_work_or_lower_recall, easy, typical_savings, each in its own order; a "
             "query already listed, or a near-duplicate of one listed (same rules), is "
             "kept only at its first place")


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


def list_seed(exp: str, target: str, group: str) -> int:
    return zlib.crc32(f"{exp}|{target}|{group}".encode())


class Dedupe:
    """Already chosen queries, and the rule that rejects a near-duplicate of one."""

    def __init__(self, vectors: dict[int, np.ndarray], texts: dict[int, str] | None):
        self.vectors, self.texts = vectors, texts
        self.ids: list[int] = []
        self.seen: dict[str, int] = {}

    def why_not(self, i: int) -> dict | None:
        if self.texts is not None:
            key = normalise(self.texts[i])
            if key in self.seen:
                return {"test_index": i, "reason": "same normalised text",
                        "near": self.seen[key]}
        if self.ids:
            cos = np.stack([self.vectors[j] for j in self.ids]) @ self.vectors[i]
            j = int(np.argmax(cos))
            if cos[j] >= COSINE_MAX:
                return {"test_index": i, "reason": f"cosine >= {COSINE_MAX}",
                        "near": self.ids[j], "cosine": round(float(cos[j]), 6)}
        return None

    def add(self, i: int) -> None:
        self.ids.append(i)
        if self.texts is not None:
            self.seen.setdefault(normalise(self.texts[i]), i)


def select(members: list[int], value: dict[int, float], vectors: dict, texts: dict | None,
           seed: int, pinned: tuple = (), n_max: int = LIST_MAX) -> dict:
    """The curated ids (ordered), each one's bin and the rejected near-duplicates."""
    order = sorted(members, key=lambda i: (value[i], i))
    n_bins = min(n_max, len(order))
    bins = [list(b) for b in np.array_split(np.asarray(order, np.int64), n_bins)] \
        if n_bins else []
    rng = np.random.default_rng(seed)
    queues = [[int(i) for i in rng.permutation(b)] for b in bins]
    bin_of = {int(i): b for b, ids in enumerate(bins) for i in ids}
    dedupe, rejected, used = Dedupe(vectors, texts), [], set()
    pins = [p for p in pinned if p in bin_of]
    for p in pins:
        dedupe.add(p)
        queues[bin_of[p]].remove(p)
        used.add(bin_of[p])
    while len(dedupe.ids) < n_max and any(queues):
        for b, queue in enumerate(queues):
            if len(dedupe.ids) >= n_max:
                break
            if b in used:  # the pinned query was this bin's draw in the first round
                continue
            while queue:
                i = queue.pop(0)
                why = dedupe.why_not(i)
                if why is None:
                    dedupe.add(i)
                    break
                rejected.append(why)
        used = set()
    rest = sorted((i for i in dedupe.ids if i not in pins), key=lambda i: (value[i], i))
    ids = pins + rest
    return {"ids": ids, "bins": n_bins, "bin": {i: bin_of[i] for i in ids},
            "rejected": rejected}


def _criteria(group: str, texts: dict | None, pinned: tuple) -> str:
    _, measure = MEASURES[group]
    pin = (f"Test query #{pinned[0]} (the talk's example) is chosen first wherever it is a "
           "member. " if pinned else "")
    return CRITERIA.format(n=LIST_MAX, measure=measure, measure_short=measure.split(":")[0],
                           space="embedding" if texts is not None else "vector",
                           cos=COSINE_MAX, pin=pin,
                           pin_order=", with the pinned query first" if pinned else "")


def target_lists(doc: dict, key: str, vectors: dict, texts: dict | None, exp: str) -> dict:
    t = doc["targets"][key]
    pos = {int(i): p for p, i in enumerate(doc["test_index"])}
    rows = t["rows"]
    out = {}
    for g in GROUP_ORDER:
        block, (measure, what) = t["groups"][g], MEASURES[g]
        pinned = PINNED.get(g, ())
        seed = list_seed(exp, key, g)
        base = {"group": g, "label": block["label"], "group_version": block["version"],
                "version": VERSION, "measure": {"name": measure, "what": what},
                "criteria": _criteria(g, texts, pinned), "seed": seed,
                "group_size": block["count"]}
        if block["members"] is None:
            out[g] = {**base, "status": "unavailable", "reason": block.get("reason"),
                      "count": 0, "ids": [], "items": [], "pinned": [], "rejected": []}
            continue
        if measure == "need_dist":
            column = doc["need_dist"]
        elif measure == "extra_dist":
            column = rows["extra_dist"]
        else:
            column = [-v for v in rows["extra_dist"]]
        members = [int(i) for i in block["members"]]
        value = {i: column[pos[i]] for i in members}
        got = select(members, value, vectors, texts, seed, pinned)
        items = [{"test_index": i, "outcome": value[i], "bin": got["bin"][i],
                  **({"text": texts[i]} if texts is not None else {})} for i in got["ids"]]
        out[g] = {**base, "status": "available" if members else "empty",
                  "reason": None if members else "the group has no members here",
                  "count": len(got["ids"]), "ids": got["ids"], "items": items,
                  "pinned": [p for p in pinned if p in got["ids"]], "bins": got["bins"],
                  "rejected": got["rejected"]}
    dedupe, ids, dropped, source = Dedupe(vectors, texts), [], [], {}
    for g in GROUP_ORDER:
        for i in out[g]["ids"]:
            if i in source:
                continue
            why = dedupe.why_not(i)
            if why is None:
                dedupe.add(i)
                ids.append(i)
                source[i] = g
            else:
                dropped.append({**why, "group": g})
    return {"groups": out,
            "all": {"group": "all", "label": "All queries", "version": VERSION,
                    "status": "available" if ids else "empty", "count": len(ids),
                    "ids": ids, "first_listed_in": {str(i): source[i] for i in ids},
                    "order": ALL_ORDER, "dropped": dropped,
                    "group_size": t["groups"]["all"]["count"]}}


def build(doc: dict, test_vectors: np.ndarray, exp: str, source: dict | None = None) -> dict:
    """The curated file of one experiment from its groups file and its bundle's test
    query vectors (rows indexed by test index)."""
    if doc.get("schema") != "bb.groups/1":
        raise ValueError(f"not a bb.groups/1 file: {doc.get('schema')}")
    ids = [int(i) for i in doc["test_index"]]
    if max(ids) >= len(test_vectors):
        raise ValueError("the groups file names test rows the bundle does not have")
    x = np.asarray(test_vectors[ids], np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    vectors = {i: x[p] for p, i in enumerate(ids)}
    raw = doc.get("query_text")
    texts = {int(i): v for i, v in raw.items()} if raw is not None else None
    if texts is not None and set(texts) != set(ids):
        raise ValueError("the groups file's query_text does not cover every test query")
    from budget_beam.records import code_state
    state = code_state()
    return {"schema": SCHEMA, "experiment": exp, "version": VERSION,
            "meta": {"generated": {"date": date.today().isoformat(),
                                   "git_sha": state["git_sha"],
                                   "git_dirty": state["git_dirty"],
                                   "command": f"PYTHONPATH=python ./.venv/bin/python -m "
                                              f"demo.curated --exp {exp}"},
                     "source": source or {},
                     "groups_generated": doc["meta"].get("generated", {}).get("git_sha"),
                     "n_test_queries": len(ids),
                     "params": {"list_max": LIST_MAX, "cosine_max": COSINE_MAX,
                                "pinned": {g: list(p) for g, p in PINNED.items()},
                                "bins": "min(list_max, group size) equal-count bins of the "
                                        "members sorted by (measure, test index), "
                                        "numpy.array_split",
                                "seed": "zlib.crc32('<exp>|<target>|<group>'), numpy "
                                        "default_rng(seed).permutation within each bin",
                                "text": NORMALISE if texts is not None else
                                        "no text (vectors only)",
                                "cosine": "on the bundle's test query vectors, each scaled "
                                          "to unit length, float64"},
                     "measures": {g: {"name": m, "what": w} for g, (m, w) in MEASURES.items()},
                     "all_order": ALL_ORDER,
                     "fields": {"ids": "test indices, the list's order",
                                "items": "per id: test_index, outcome (the measure's value "
                                         "from the groups file), bin (0 = lowest), text "
                                         "(MS MARCO)",
                                "rejected": "near-duplicates skipped while drawing, with "
                                            "the chosen query they matched",
                                "status": "available | empty | unavailable (the group "
                                          "itself is unavailable at this target, reason "
                                          "from the groups file)"},
                     "note": "a selection for the Live Search picker, not a sample for any "
                             "statistic; every test query stays searchable"},
            "targets": {key: target_lists(doc, key, vectors, texts, exp)
                        for key in doc["targets"]}}


def folder() -> Path:
    from budget_beam.config import data_dir
    return data_dir() / "demo" / "curated"


def write(doc: dict, name: str, out: Path | None = None) -> Path:
    out = out or folder()
    out.mkdir(parents=True, exist_ok=True)
    path, tmp = out / f"{name}.json", out / f".{name}.json.tmp"
    tmp.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
    os.replace(tmp, path)
    return path


def run(exp: str) -> Path:
    from budget_beam.config import data_dir
    groups_path = data_dir() / "demo" / "groups" / f"{exp}.json"
    if not groups_path.is_file():
        raise SystemExit(f"no groups file {groups_path}; run `PYTHONPATH=python "
                         f"./.venv/bin/python -m demo.groups --exp {exp}` first")
    raw = groups_path.read_bytes()
    doc = json.loads(raw)
    bundle = doc["meta"]["dataset"]["name"]
    with np.load(data_dir() / f"{bundle}.npz") as z:
        test = np.ascontiguousarray(z["test"])
    source = {"groups": f"demo/groups/{exp}.json",
              "groups_sha256": hashlib.sha256(raw).hexdigest(),
              "bundle": bundle, "vectors": f"{bundle}.npz: test",
              "vectors_sha256": hashlib.sha256(test.tobytes()).hexdigest()}
    out = build(doc, test, exp, source)
    if doc["meta"].get("storage"):  # an SSD experiment's groups file (task K1-b)
        out["meta"]["storage_note"] = doc["meta"]["note"]
    return write(out, exp)


def summary(doc: dict) -> str:
    lines = [f"{doc['experiment']}:"]
    for key, t in doc["targets"].items():
        parts = [f"{g} {b['count']}/{b['group_size']}" for g, b in t["groups"].items()]
        lines.append(f"  {key}: {', '.join(parts)}; all {t['all']['count']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--exp", nargs="+", required=True)
    args = parser.parse_args(argv)
    for exp in args.exp:
        path = run(exp)
        print(summary(json.loads(path.read_text())))
        print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
