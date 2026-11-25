"""Shared reading, numbers and drawing for the report's figures and tables (task W1).

Every number comes from a committed record under results/: `load` refuses a missing
record, one with git_dirty true and one git sees as changed or untracked. Every printed
number goes through `Numbers.add` (a record field, copied) or `Numbers.derived` (a stated
arithmetic of record fields, each input named), so report/numbers.json can be checked
field by field (tests/test_figs.py)."""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
OUT = REPO / "report"
STYLE = Path(__file__).with_name("bb.mplstyle")

EXPS = ("msmarco1m", "msmarco1m_nsg", "msmarco1m_vamana", "gist1m")
EXP_LABEL = {"msmarco1m": "MS MARCO 1M · HNSW", "msmarco1m_nsg": "MS MARCO 1M · NSG",
             "msmarco1m_vamana": "MS MARCO 1M · Vamana", "gist1m": "GIST1M · HNSW",
             "msmarco1m_vamana_ssd": "MS MARCO 1M · Vamana · real SSD reads",
             "msmarco250k": "MS MARCO 250K · HNSW", "msmarco500k": "MS MARCO 500K · HNSW",
             "gist1m_faissgraph": "GIST1M · the authors' Faiss HNSW graph"}
SHORT = {"msmarco1m": "HNSW", "msmarco1m_nsg": "NSG", "msmarco1m_vamana": "Vamana",
         "gist1m": "GIST1M"}
TARGETS = (0.9, 0.92, 0.95, 0.97, 0.98, 0.99)
HEADLINE = (0.95, 0.97)

COLOR = {"budget_beam": "#D55E00", "fixed": "#0072B2", "one_shot": "#009E73",
         "one_shot_staged": "#009E73", "oracle": "black", "recall_target": "#CC79A7",
         "patience": "#999999", "authors": "#56B4E9"}
LABEL = {"budget_beam": "Budget Beam", "fixed": "fixed ef", "one_shot": "one-shot",
         "one_shot_staged": "one-shot (staged)", "recall_target": "recall-target",
         "patience": "patience", "oracle": "oracle (bound)",
         "one_shot_cap256": "one-shot, cap 256 (tuned)",
         "one_shot_chosen": "one-shot, per-target cap (tuned)",
         "one_shot_best": "best one-shot found (tuned)",
         "budget_beam+load_control": "Budget Beam + load control"}
AXIS_TIME = "time speedup over the fastest plain search at equal mean recall"


class RecordError(RuntimeError):
    """A record that is missing, dirty or not committed: the figure is not made."""


def tkey(t: float) -> str:
    return f"{t}"


SHA_WIDTH = 7


def short(sha: str | None) -> str | None:
    """A sha at a fixed width: git's own short form grows with the repository (7 to 8
    characters on Nov 25), which would change every printed sha."""
    return None if sha is None else sha[:SHA_WIDTH]


@lru_cache(maxsize=1)
def _git_state() -> tuple[dict, frozenset]:
    """{path: short sha of the last commit touching it} and the paths git sees changed
    or untracked under results/, from one `git log` and one `git status`."""
    log = subprocess.check_output(["git", "log", "--format=%x00%H", "--name-only", "--",
                                   "results"], cwd=REPO, text=True)
    last: dict = {}
    for chunk in log.split("\x00")[1:]:
        lines = chunk.strip().splitlines()
        if not lines:
            continue
        sha, paths = short(lines[0]), lines[1:]
        for p in paths:
            last.setdefault(p.strip(), sha)
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all",
                                      "--", "results"], cwd=REPO, text=True)
    changed = frozenset(line[3:].strip() for line in status.splitlines() if line.strip())
    return last, changed


@dataclass
class Rec:
    path: str          # relative to the repository root
    data: object

    @property
    def git_sha(self) -> str | None:
        d = self.data
        return short(d.get("git_sha")) if isinstance(d, dict) else None

    @property
    def committed_in(self) -> str:
        return _git_state()[0][self.path]

    def at(self, dotted: str):
        return resolve(self.data, dotted)

    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def __getitem__(self, key):
        return self.data[key]

    def __contains__(self, key):
        return key in self.data


def resolve(data, dotted: str):
    """A field by its dotted path; list items by index ("runs.3.measures.latency_ms_p99")."""
    out = data
    for part in dotted.split("."):
        if isinstance(out, list):
            out = out[int(part)]
        elif isinstance(out, dict) and part in out:
            out = out[part]
        else:
            raise KeyError(f"no field {dotted!r} (at {part!r})")
    return out


@lru_cache(maxsize=None)
def _load(relative: str) -> Rec:
    path = REPO / relative
    if not path.exists():
        raise RecordError(f"missing record {relative}")
    last, changed = _git_state()
    if relative in changed:
        raise RecordError(f"record {relative} has uncommitted changes (git status)")
    if relative not in last:
        raise RecordError(f"record {relative} is not committed")
    data = json.loads(path.read_text())
    if isinstance(data, dict) and data.get("git_dirty") is True:
        raise RecordError(f"record {relative} was made on a dirty tree (git_dirty true)")
    return Rec(relative, data)


def load(*parts) -> Rec:
    """results/<parts...>; refuses missing, dirty or uncommitted records."""
    rel = "/".join(["results", *[str(p) for p in parts]])
    return _load(rel)


def exists(*parts) -> bool:
    return (RESULTS.joinpath(*[str(p) for p in parts])).exists()


def text(*parts) -> str:
    """A committed text file under results/ (curves.csv, table.txt), checked as `load`."""
    rel = "/".join(["results", *[str(p) for p in parts]])
    path = REPO / rel
    last, changed = _git_state()
    if not path.exists():
        raise RecordError(f"missing file {rel}")
    if rel in changed or rel not in last:
        raise RecordError(f"file {rel} is not committed as it is")
    return path.read_text()


# ---- numbers -------------------------------------------------------------------------

def ratio3(value) -> list | None:
    """[estimate, low, high] with NaN as None, or None when there is no estimate."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return [None if not math.isfinite(value) else float(value), None, None]
    out = [None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)
           for v in value]
    return None if out[0] is None else out


def rule_verdict(r: list | None) -> str:
    """The records' rule (`evaluate.verdict`): win above 1, loss below, tie holding 1,
    unknown without an interval; with "marginal win" where the low end rounds to 1.00."""
    if r is None:
        return "out of range"
    if r[1] is None or r[2] is None:
        return "unknown"
    if r[1] <= 1.0 <= r[2]:
        return "tie"
    if r[1] > 1.0:
        return "marginal win" if f"{r[1]:.2f}" == "1.00" else "win"
    return "loss"


def word(record_verdict: str | None, r: list | None) -> str:
    """The record's own verdict word, refined to "marginal win" by its low end; where a
    record has no verdict field the records' rule gives it."""
    if record_verdict is None:
        return rule_verdict(r)
    if record_verdict == "win" and r is not None and r[1] is not None \
            and f"{r[1]:.2f}" == "1.00":
        return "marginal win"
    return record_verdict


def fmt(r: list | None, digits: int = 2, unit: str = "x") -> str:
    if r is None:
        return "out of range"
    est = f"{r[0]:.{digits}f}{unit}"
    if r[1] is None or r[2] is None:
        return f"{est} [no interval]"
    return f"{est} [{r[1]:.{digits}f}, {r[2]:.{digits}f}]"


def num(x, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


@dataclass
class Numbers:
    """report/numbers.json entries of one script."""
    owner: str
    entries: list = field(default_factory=list)

    def add(self, key: str, rec: Rec, dotted: str, verdict: str | None = None):
        """A copied field; a [est, low, high] list gives value and interval. Returns the
        value as read (the list itself for a ratio)."""
        raw = rec.at(dotted)
        r = ratio3(raw) if isinstance(raw, list) and len(raw) == 3 else None
        value = r[0] if r else raw
        self.entries.append({"key": f"{self.owner}.{key}", "value": value,
                             "interval": None if not r or r[1] is None else [r[1], r[2]],
                             "verdict": verdict, "record": rec.path, "field": dotted,
                             "git_sha": rec.git_sha, "committed_in": rec.committed_in})
        return raw

    def derived(self, key: str, value: float | None, how: str, inputs: list[tuple[Rec, str]],
                verdict: str | None = None, interval=None):
        """A stated arithmetic of record fields (a median of repeats, a ratio of two
        copied values); `how` says which, each input is named."""
        first = inputs[0][0]
        self.entries.append({"key": f"{self.owner}.{key}", "value": value,
                             "interval": interval, "verdict": verdict, "record": first.path,
                             "field": how, "git_sha": first.git_sha,
                             "committed_in": first.committed_in,
                             "inputs": [{"record": r.path, "field": f, "git_sha": r.git_sha,
                                         "committed_in": r.committed_in} for r, f in inputs]})
        return value


# ---- outputs -------------------------------------------------------------------------

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use(str(STYLE))
    return plt


def save(fig, ident: str) -> list[Path]:
    """report/figs/<ID>.pdf (vector) and .png (200 dpi), with no dates in the files."""
    folder = OUT / "figs"
    folder.mkdir(parents=True, exist_ok=True)
    pdf, png = folder / f"{ident}.pdf", folder / f"{ident}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(png, dpi=200, metadata={"Software": None})
    return [pdf, png]


def save_slide(fig, ident: str) -> Path:
    """report/slides/<ID>.png: 16:9, large type."""
    folder = OUT / "slides"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{ident}.png"
    fig.savefig(path, dpi=120, metadata={"Software": None})
    return path


def slide_rc() -> dict:
    return {"font.size": 20, "axes.labelsize": 20, "axes.titlesize": 22,
            "xtick.labelsize": 18, "ytick.labelsize": 18, "legend.fontsize": 17,
            "lines.markersize": 10, "lines.linewidth": 2.6, "figure.figsize": (16, 9)}


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("~", r"\~{}"), ("^", r"\^{}"),
                 ("×", r"$\times$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("·", r"$\cdot$"),
                 ("−", "-"), ("λ", r"$\lambda$")):
        s = s.replace(a, b)
    return s


def write_table(ident: str, header: list[str], rows: list[list], notes: list[str] = ()) \
        -> list[Path]:
    """report/tables/<ID>.md and .tex; every cell already a string."""
    folder = OUT / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    cells = [[str(c) for c in r] for r in rows]
    md = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    md += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in cells]
    md += [""] + [f"{n}" for n in notes] + ([""] if notes else [])
    tex = [r"\begin{tabular}{" + "l" * len(header) + "}", r"\hline",
           " & ".join(_tex(h) for h in header) + r" \\", r"\hline"]
    tex += [" & ".join(_tex(c) for c in r) + r" \\" for r in cells]
    tex += [r"\hline", r"\end{tabular}"]
    tex += [f"% {n}" for n in notes]
    md_path, tex_path = folder / f"{ident}.md", folder / f"{ident}.tex"
    md_path.write_text("\n".join(md).rstrip() + "\n")
    tex_path.write_text("\n".join(tex) + "\n")
    return [md_path, tex_path]


def panels(plt, n: int = 4, figsize=(10, 6.2), sharey=False):
    fig, axes = plt.subplots(2, 2, figsize=figsize, sharey=sharey) if n == 4 else \
        plt.subplots(1, n, figsize=figsize, sharey=sharey)
    return fig, list(getattr(axes, "flat", [axes]))


def gap(ax, x, y, label: str, **kw):
    """A labelled gap ("out of range", "refused", "no interval") at (x, y)."""
    ax.annotate(label, (x, y), ha="center", va="bottom", fontsize=kw.pop("fontsize", 7),
                color=kw.pop("color", "#555555"), rotation=kw.pop("rotation", 90), **kw)


def interval_point(ax, x, r, color, marker="o", hollow=False, label=None, size=5, z=3):
    """An estimate with its interval; no interval draws a hollow marker and no bar."""
    if r is None:
        return
    face = "white" if hollow or r[1] is None else color
    if r[1] is not None and r[2] is not None:
        ax.errorbar([x], [r[0]], yerr=[[r[0] - r[1]], [r[2] - r[0]]], fmt="none",
                    ecolor=color, elinewidth=1.1, capsize=2.5, zorder=z)
    ax.plot([x], [r[0]], marker=marker, ls="none", mfc=face, mec=color, ms=size,
            mew=1.3, zorder=z + 1, label=label)


@dataclass
class Output:
    ident: str
    kind: str                     # "figure" or "table"
    caption: str
    records: str                  # what it is made from
    numbers: Numbers
    files: list = field(default_factory=list)
    checks: list = field(default_factory=list)   # (name, expected, got, ok)
    illustration: bool = False


def write_numbers(entries: list, path: Path | None = None) -> Path:
    path = path or OUT / "numbers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = sorted(entries, key=lambda e: e["key"])
    keys = [e["key"] for e in entries]
    if len(keys) != len(set(keys)):
        dup = sorted({k for k in keys if keys.count(k) > 1})
        raise RuntimeError(f"duplicate numbers keys: {dup[:5]}")
    path.write_text(json.dumps(entries, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return path


def merge_numbers(out: Output) -> Path:
    """Running one script alone replaces its own keys in report/numbers.json."""
    path = OUT / "numbers.json"
    old = json.loads(path.read_text()) if path.exists() else []
    keep = [e for e in old if not e["key"].startswith(out.ident + ".")]
    return write_numbers(keep + out.numbers.entries, path)


def main(make) -> None:
    out = make()
    if not out.illustration:
        merge_numbers(out)
    for name, expected, got, ok in out.checks:
        print(f"check {name}: expected {expected}, record {got}: {'ok' if ok else 'MISMATCH'}")
    print(f"{out.ident}: wrote " + ", ".join(str(p.relative_to(REPO)) for p in out.files))


def panel_label(ax, label: str) -> None:
    """The graph's name inside the panel (no titles in the PDFs)."""
    ax.text(0.0, 1.015, label, transform=ax.transAxes, ha="left", va="bottom", fontsize="small",
            fontweight="bold", color="#333333")


def offsets(n: int, width: float = 0.004) -> list[float]:
    """Small x offsets so that several methods at one target do not overlap."""
    return [(i - (n - 1) / 2) * width for i in range(n)]


def out_of_range(ax, x, color, size=6, y=0.04):
    """A rule with no cost at a target: an x in its colour at the bottom of the panel."""
    import matplotlib.transforms as mt
    trans = mt.blended_transform_factory(ax.transData, ax.transAxes)
    ax.plot([x], [y], marker="x", color=color, ms=size, mew=1.4, transform=trans,
            clip_on=False, zorder=5)


def target_axis(ax, targets=TARGETS, label=True):
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([f"{t:.2f}" for t in targets])
    ax.set_xlim(-0.5, len(targets) - 0.5)
    if label:
        ax.set_xlabel("target mean recall")


# Which quiet run made each step's committed records (CLAUDE.md "Known gaps").
QUIET_RUN = {"offline": "2", "timed": "2", "loaded": "2", "cost": "2", "pareto": "3",
             "disk": "3", "baselines": "4 and 6", "tuned/pareto": "5", "tuned/disk": "5",
             "overhead": "8"}
CAPS_TIMED_RUN = {"msmarco1m": "7", "msmarco1m_nsg": "7", "msmarco1m_vamana": "8",
                  "gist1m": "8"}
