#!/usr/bin/env python3
"""Write the published proto-forms that are quoted from STEDT as a source of Jambu.

Each table here (``RB-PB.csv``, named like the source in STEDT) has all forms of one publication, with the entry of
Jambu that a form belongs to.  A form without an entry stays here, as the note beside it says why.

    uv run python data/other/forms/raw_data/stedt_proto_forms/build.py --install
    uv run python data/other/forms/raw_data/stedt_proto_forms/build.py            # are the installed files up to date?
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
STEM = "20270101-stedt-proto-forms"
SOURCES = {"RB-PB": "burling1959protobodo"}


def table(code: str) -> list[dict[str, str]]:
    with (HERE / f"{code}.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def installed() -> dict[Path, str]:
    forms, entries = [], []
    for code, key in SOURCES.items():
        for row in table(code):
            if not row["Entry"]:
                continue
            source = f"{key}[p. {row['Page']}]"
            forms.append([row["Language_ID"], row["Entry"], "*" + row["Form"], row["Gloss"], "", "", "", source,
                          "", "", f"stedt-{row['Record']}", "", "", "", ""])
            entries.append([row["Entry"], row["Language_ID"], "*" + row["Form"], row["Entry_Gloss"], source])

    def text(rows: list[list[str]]) -> str:
        out = io.StringIO(newline="")
        csv.writer(out, lineterminator="\n").writerows(rows)
        return out.getvalue()

    return {ROOT / f"data/other/forms/{STEM}.csv": text(forms), ROOT / f"data/other/params/{STEM}.csv": text(entries)}


def main() -> None:
    files = installed()
    if sys.argv[1:] == ["--install"]:
        for path, text in files.items():
            path.write_text(text, encoding="utf-8")
    elif sys.argv[1:]:
        sys.exit(__doc__)
    stale = [path for path, text in files.items() if not path.exists() or path.read_text(encoding="utf-8") != text]
    print(*(f"{path.relative_to(ROOT)}: {'out of date' if path in stale else 'up to date'}" for path in files), sep="\n")
    sys.exit(1 if stale else 0)


if __name__ == "__main__":
    main()
