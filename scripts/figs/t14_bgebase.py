"""T14 (appendix): bge-base beside bge-small on the three MS MARCO graphs, read only from
the committed records: pareto time_speedup and dist_speedup_vs_fixed at 0.95 and 0.97, the
per-cell class of the reading rule's section 1 (claude/budget-beam-bgebase-reading-rule.md,
fixed before any result) computed from the two record intervals, the default-rule tally
(pareto vs_rule_<t>_seconds) and the tuned one-shot tally (tuned/caps_timed) over 0.90 to
0.99 on the same cells. No ratio or interval is computed here; tallies count record verdicts."""
from __future__ import annotations

from . import common as C
from . import pairs as P

ID = "T14"
GRAPHS = (("HNSW", "msmarco1m", "msmarco1m_bgebase"),
          ("NSG", "msmarco1m_nsg", "msmarco1m_bgebase_nsg"),
          ("Vamana", "msmarco1m_vamana", "msmarco1m_bgebase_vamana"))
EMB = ("bge-small", "bge-base")
VERDICTS = ("win", "marginal win", "tie", "loss", "unknown")
NOTE = ("bge-base (BAAI/bge-base-en-v1.5, 768-d): same passages and queries as bge-small row "
        "for row, default configuration unchanged, nothing tuned for the new data; separate "
        "runs, not paired; bge-base HNSW checks plain search against Faiss HNSW only "
        "(DECISIONS 72); bge-large not run.")
CAPTION = (
    "MS MARCO 1M with two embedding models, bge-small (384-d) and bge-base (768-d), on the "
    "HNSW, NSG and Vamana graphs, test queries. Time and distance speedups of Budget Beam at "
    "exactly equal mean recall from `pareto` (bge-small: quiet run 3; bge-base: EB quiet "
    "runs 1 (NSG, Vamana) and 2 (HNSW)), 95% intervals; time over the fastest plain search "
    "(named in parentheses), distances over fixed ef. Class of the bge-base time cell against "
    "bge-small's interval (reading rule, section 1): larger if its lower end is above "
    "bge-small's upper end; holds if its lower end is above 1 and its upper end above "
    "bge-small's lower end; smaller if its lower end is above 1 and its upper end at or below "
    "bge-small's lower end; gone if the interval holds 1 or the target is out of range; "
    "reversed if its upper end is at or below 1 (on a boundary the less favourable class). "
    "Default-rule tally over the six targets 0.90 to 0.99: the verdict of Budget Beam's paired "
    "time ratio over the best default rule (`pareto/vs_rule_<t>_seconds`); marginal: a win "
    "whose lower end rounds to 1.00; out of range: Budget Beam, or every other rule, has no "
    "cost at the target. Tuned one-shot tally over the same cells (`tuned_caps_timed --best`; "
    "bge-small: quiet runs 7 and 8; bge-base: EB quiet run 3): per cell the lower point "
    "estimate of Budget Beam's paired time ratio over one-shot at its per-target cap and over "
    "the best one-shot found, or the one record with a ratio; not timed: the chosen cap or "
    "rule was not timed; unreached: no candidate reaches the target on the calibration "
    "queries. Last column: the cells of that tally where the rival is faster (upper end "
    "below 1).")


def rule_class(base: list | None, small: list | None) -> str:
    """The reading rule's section 1, from the [est, low, high] of the bge-base and bge-small
    time speedups. Equalities fall to the less favourable class: an upper end at 1 is
    reversed, a lower end at 1 is gone, a lower end at bge-small's upper end holds, an upper
    end at bge-small's lower end is smaller. A cell without an interval has no class."""
    if base is None:
        return "gone"
    lo, hi = base[1], base[2]
    if lo is None or hi is None:
        return "no class (no interval)"
    if hi <= 1.0:
        return "reversed"
    if lo <= 1.0:
        return "gone"
    if small is None or small[1] is None or small[2] is None:
        return "no class (no bge-small interval)"
    if lo > small[2]:
        return "larger"
    if hi > small[1]:
        return "holds"
    return "smaller"


def speedup(nums, exp, t, field):
    rec = C.load(exp, "pareto", f"{C.tkey(t)}_budget_beam.json")
    if not rec["target_in_range"]:
        return rec, None
    return rec, C.ratio3(nums.add(f"{exp}.{t}.{field}", rec, field))


def time_cell(nums, exp, t):
    rec, r = speedup(nums, exp, t, "time_speedup")
    if r is None:
        return rec, None, "out of range"
    nums.add(f"{exp}.{t}.baseline", rec, "baseline")
    return rec, r, f"{C.fmt(r)} ({rec['baseline']})"


def default_cell(nums, exp, t) -> tuple[str, P.Cell | None, list]:
    cell = P.default(exp, t, nums)
    if cell.ratio is not None:
        return cell.verdict, cell, [cell]
    return ("out of range (Budget Beam)" if cell.status == "out of range"
            else "out of range (every other rule)"), None, [cell]


def _status(s: str) -> str:
    if s.startswith("not timed"):
        return "not timed"
    if s.startswith("no cap reaches") or s.startswith("no rule"):
        return "unreached"
    if s.startswith("out of range"):
        return "out of range"
    return s


def tuned_cell(nums, exp, t) -> tuple[str, P.Cell | None, list]:
    """The less favourable of the per-target cap and the best one-shot found: the lower
    point estimate where both have a ratio, the one with a ratio where one has; otherwise
    the records' status. A record that does not exist (best at 0.98, 0.99) is left out."""
    cells = []
    for which, get in (("chosen", P.chosen), ("best", P.best)):
        name = f"v1_vs_one_shot_{which}_{C.tkey(t)}_seconds.json"
        if C.exists(exp, "tuned", "caps_timed", name):
            cells.append(get(exp, t, nums))
    timed = [c for c in cells if c.ratio is not None]
    if timed:
        pick = min(timed, key=lambda c: c.ratio[0])
        return pick.verdict, pick, cells
    states = sorted({_status(c.status) for c in cells}) or ["no record"]
    return " / ".join(states), None, cells


def tally(words: list[str], extra: tuple[str, ...]) -> str:
    n = {w: words.count(w) for w in set(words)}
    known = set(VERDICTS) | set(extra)
    other = sorted(w for w in n if w not in known)
    head = ", ".join(f"{w.replace(' win', '')} {n.get(w, 0)}" for w in VERDICTS)
    tail = ", ".join(f"{e} {n.get(e, 0)}" for e in extra + tuple(other))
    return f"{head}; {tail}"


DEFAULT_EXTRA = ("out of range (Budget Beam)", "out of range (every other rule)")
TUNED_EXTRA = ("not timed", "unreached", "out of range")


def make():
    nums = C.Numbers(ID)
    rows, tallies = [], {}
    for graph, small_exp, base_exp in GRAPHS:
        row = [graph]
        for t in C.HEADLINE:
            s_rec, s_r, s_txt = time_cell(nums, small_exp, t)
            b_rec, b_r, b_txt = time_cell(nums, base_exp, t)
            cls = rule_class(b_r, s_r)
            nums.derived(f"{base_exp}.{t}.class", None,
                         "reading rule section 1 on the two time_speedup intervals",
                         [(b_rec, "time_speedup" if b_r else "target_in_range"),
                          (s_rec, "time_speedup" if s_r else "target_in_range")], verdict=cls)
            row += [s_txt, b_txt, cls]
        for t in C.HEADLINE:
            txt = []
            for exp in (small_exp, base_exp):
                _, r = speedup(nums, exp, t, "dist_speedup_vs_fixed")
                txt.append(C.fmt(r))
            row.append(" / ".join(txt))
        for kind, get, extra in (("default", default_cell, DEFAULT_EXTRA),
                                 ("tuned", tuned_cell, TUNED_EXTRA)):
            parts, wins = [], []
            for emb, exp in zip(EMB, (small_exp, base_exp)):
                words, inputs = [], []
                for t in C.TARGETS:
                    verdict, pick, seen = get(nums, exp, t)
                    words.append(verdict)
                    used = [c for c in seen if c.rec is not None]
                    if not used:
                        raise C.RecordError(f"T14: no {kind} record for {exp} at {t}")
                    inputs += [(c.rec, "ratio") for c in used]
                    if kind == "tuned" and verdict == "loss" and pick is not None:
                        wins.append(f"{emb} {t:.2f}: {pick.rival} {C.fmt(pick.ratio)}")
                    if kind == "tuned":
                        nums.derived(f"{exp}.{t}.tuned_cell", None,
                                     "lower point estimate of the timed chosen and best "
                                     "ratios, or their status",
                                     [(c.rec, "best_status" if c.kind == "best" else "status")
                                      for c in used], verdict=verdict)
                assert len(words) == len(C.TARGETS)
                tallies[kind, graph, emb] = words
                for w in sorted(set(words)):
                    nums.derived(f"{exp}.tally_{kind}.{w.replace(' ', '_')}", words.count(w),
                                 f"count of {kind} cells with verdict {w!r}, 0.90 to 0.99",
                                 inputs)
                parts.append(f"{emb}: {tally(words, extra)}")
            row.append(" · ".join(parts))
            if kind == "tuned":
                row.append("; ".join(wins) or "none")
        rows.append(row)
    header = ["graph"]
    for t in C.HEADLINE:
        header += [f"time {t:.2f} bge-small", f"time {t:.2f} bge-base", f"class {t:.2f}"]
    header += [f"distances {t:.2f} (bge-small / bge-base)" for t in C.HEADLINE]
    header += ["default-rule tally 0.90 to 0.99", "tuned one-shot tally 0.90 to 0.99",
               "rival faster (tuned one-shot)"]
    files = C.write_table(ID, header, rows, [CAPTION, NOTE])
    out = C.Output(ID, "table", CAPTION + " " + NOTE,
                   "results/{msmarco1m,msmarco1m_bgebase}{,_nsg,_vamana}/pareto/, "
                   "tuned/caps_timed/", nums, files)
    out.tallies = tallies
    return out


if __name__ == "__main__":
    C.main(make)
