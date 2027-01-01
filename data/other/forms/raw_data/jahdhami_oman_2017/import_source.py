#!/usr/bin/env python3
"""Install the Zadjali words of Al Jahdhami 2017 that the older list in Jambu does not have.

words.tsv holds the Zadjali column of the article's 100-word list (pp. 51-53) as printed. A row with a number in
Older_Row stands in data/other/forms/20220913-zadjali.csv, which this importer checks and leaves as it is; the
others are installed.

    python3 data/other/forms/raw_data/jahdhami_oman_2017/import_source.py --install
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import FORMS, arguments, finish, row, sha256, tabbed  # noqa: E402

STEM = "20261231-jahdhami-oman"
SOURCE = "zadjali"
SEED = 2017
OLDER = FORMS / "20220913-zadjali.csv"


def prepare() -> tuple[list[list[str]], list[dict]]:
    with OLDER.open(encoding="utf-8", newline="") as handle:
        older = [line[5].replace("ː", ":") for line in csv.reader(handle)]
    rows: list[list[str]] = []
    audit: list[dict] = []
    for line in tabbed(HERE / "words.tsv"):
        key = f"{SOURCE}:{line['Number']}"
        record = {"record": key, "raw": f"{line['English']} | {line['Zadjali']}"}
        if line["Older_Row"]:
            if older[int(line["Older_Row"]) - 1] != line["Zadjali"]:
                raise ValueError(f"{key}: row {line['Older_Row']} of {OLDER.name} is another word")
            audit.append({**record, "status": f"in {OLDER.name}", "older_row": int(line["Older_Row"])})
            continue
        rows.append(row("Zadj", line["Zadjali"], line["Gloss"], f"{SOURCE}[p. {line['Page']}]", key, tags=line["Tags"].split()))
        audit.append({**record, "status": "ingested", "keys": [key]})
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"article": "https://ijllnet.thebrpi.org/journals/Vol_4_No_3_September_2017/6.pdf",
              "words.tsv": sha256(HERE / "words.tsv"), OLDER.name: sha256(OLDER)}
    summary = finish(STEM, HERE, "jahdhami-oman", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
