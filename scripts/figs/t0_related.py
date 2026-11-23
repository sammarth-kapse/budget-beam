"""T0: related work, copied from the table in docs/SCOPE.md ("How it differs from the
closest work"). No numbers."""
from __future__ import annotations

from . import common as C

ID = "T0"
CAPTION = "Closest work and what it leaves open (docs/SCOPE.md)."


def make():
    lines = (C.REPO / "docs" / "SCOPE.md").read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("| Work |"))
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    header = [c.strip() for c in lines[start].strip().strip("|").split("|")]
    files = C.write_table(ID, header, rows, [CAPTION])
    return C.Output(ID, "table", CAPTION, "docs/SCOPE.md", C.Numbers(ID), files)


if __name__ == "__main__":
    C.main(make)
