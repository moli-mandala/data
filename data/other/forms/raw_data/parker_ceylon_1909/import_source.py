#!/usr/bin/env python3
"""Install Henry Parker's word lists of Vedda and of the Kǣlē-bāsa, the hunters' language of Ceylon (1909).

``words.tsv`` has one line for each word and is the place to correct a reading.  ``ID`` is the word's name in
Jambu: its column, ``vedda`` or ``kaele-basa``, and the word as printed.  ``Form`` is in Parker's letters, and
``Printed`` has the English headword and the cell of each line of the table that gives the word.  ``Kind`` and
``Of`` say that a word is a ``variant`` of another one of the two lists or ``derived`` from it.

    python3 data/other/forms/raw_data/parker_ceylon_1909/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The links to Sinhala words and to the other Vedda sources are in
``data/other/forms/etymologies/20270101-parker-ceylon.csv``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "munda_batch_2026"), str(HERE.parents[4])]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM, KEY = "20270101-parker-ceylon", "parker1909ceylon"
LANGUAGES = {"vedda": ("Vedda", []),
             "kaele-basa": ("Si", [dialect_tag("Si", "parker1909-kaelebasa", "Kaele-basa")])}
SCAN = {"url": "https://archive.org/details/ancientceylonacc00park", "pages": "125-132 (images 158-165)",
        "file": "ancientceylonacc00park_djvu.txt", "retrieved": "2027-01-01",
        "sha256": "b974e3665302676d7f313929f42fe243bd8eb0a57c068e7b40f5c2019be56f35"}
WORDS = ["ID", "Page", "Form", "Gloss", "Kind", "Of", "Note", "Printed"]
LEFT_OUT = ["Page", "Entry", "Reason"]


def read_table(name: str, fields: list[str]) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != fields:
            raise ValueError(f"{name}: unexpected columns {reader.fieldnames}")
        return list(reader)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table("words.tsv", WORDS):
        key, of = f"{KEY}:{record['ID']}", f"{KEY}:{record['Of']}" if record["Of"] else ""
        if bool(of) != (record["Kind"] != "word") or record["Kind"] not in {"word", "variant", "derived"}:
            raise ValueError(f"{record['ID']}: {record['Kind']} of {of or 'nothing'}")
        language, tags = LANGUAGES[record["ID"].partition(":")[0]]
        pages = f"{'pp.' if ',' in record['Page'] else 'p.'} {record['Page']}"
        rows.append(row(language, record["Form"], record["Gloss"], f"{KEY}[{pages}]", key, notes=record["Note"],
                        variant_of=of if record["Kind"] == "variant" else "",
                        parents=[of] if record["Kind"] == "derived" else (), tags=tags))
        audit.append({"record": key, "status": "ingested", "raw": {field: value for field, value in record.items() if value},
                      "keys": [key]})
    for record in read_table("left_out.tsv", LEFT_OUT):
        audit.append({"record": f"p. {record['Page']}, {record['Entry']}", "status": "left out", "raw": record, "keys": []})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "parker-ceylon", rows, audit, seed=1909, install=options.install,
                     inputs={"scan": SCAN, **{name: sha256(HERE / name) for name in ("words.tsv", "left_out.tsv")}})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
