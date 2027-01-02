#!/usr/bin/env python3
"""Install two older Kusunda word lists: Hodgson's table (1857) and the Swadesh list of the Rosetta Project.

``words.tsv`` has one line for each word and is the place to correct a reading.  ``ID`` is the word's name in
Jambu: the page and line of Hodgson's table, with a number where a cell holds several words, or the first line
of ``rosetta-kgg.txt`` that has the word.  ``Place`` has all pages or lines, ``Form`` is in the letters of the
source, and ``Printed`` is the whole cell where it differs.  ``Kind`` and ``Of`` say that a word is a ``variant``
of another one of the two lists or ``derived`` from it.  ``left_out.tsv`` has the lines without a word of their own.

    python3 data/other/forms/raw_data/kusunda_lists_2027/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The links to other Kusunda sources and the loans are in
``../kusunda_links_2026/``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "munda_batch_2026"))

from common import arguments, finish, row, sha256  # noqa: E402

STEM, KEY = "20270101-kusunda-lists", "kusunda-lists-2027"
LISTS = {"hodgson": ("hodgson1857kusunda", "p.", "pp."), "rosetta": ("rosetta2010kusunda", "line", "lines")}
SCAN = {"url": "https://archive.org/details/journalofasiatic2689asia", "file": "journalofasiatic2689asia_jp2.zip",
        "sha256": "6e3700250f61ed8e7d40c436ebf61a4a738b450592c9fee4b9b7da8c575d692b", "retrieved": "2027-01-01"}
WORDS = ["ID", "Place", "Form", "Gloss", "Kind", "Of", "Etymology", "Note", "Printed"]
LEFT_OUT = ["List", "Place", "Entry", "Reason"]


def read_table(name: str, fields: list[str]) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != fields:
            raise ValueError(f"{name}: unexpected columns {reader.fieldnames}")
        return list(reader)


def citation(record: dict[str, str]) -> str:
    source, one, several = LISTS[record["ID"].partition(":")[0]]
    return f"{source}[{several if ',' in record['Place'] else one} {record['Place']}]"


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table("words.tsv", WORDS):
        key, of = f"{KEY}:{record['ID']}", f"{KEY}:{record['Of']}" if record["Of"] else ""
        if bool(of) != (record["Kind"] != "word") or record["Kind"] not in {"word", "variant", "derived"}:
            raise ValueError(f"{record['ID']}: {record['Kind']} of {of or 'nothing'}")
        rows.append(row("Kusunda", record["Form"], record["Gloss"], citation(record), key, notes=record["Note"],
                        etymology=record["Etymology"], variant_of=of if record["Kind"] == "variant" else "",
                        parents=[of] if record["Kind"] == "derived" else ()))
        audit.append({"record": key, "status": "ingested", "raw": {field: value for field, value in record.items() if value},
                      "keys": [key]})
    for record in read_table("left_out.tsv", LEFT_OUT):
        audit.append({"record": f"{record['List']}:{record['Place']}", "status": "left out", "raw": record, "keys": []})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "kusunda-lists", rows, audit, seed=1857, install=options.install,
                     inputs={"scan of 1857": SCAN, **{name: sha256(HERE / name) for name in
                                                      ("words.tsv", "left_out.tsv", "rosetta-kgg.txt")}})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
