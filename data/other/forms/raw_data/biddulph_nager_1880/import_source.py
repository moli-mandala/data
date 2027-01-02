#!/usr/bin/env python3
"""Install John Biddulph's Burushaski words of Nager (1880).

``words.tsv`` has one line for each word and is the place to correct a reading.  ``ID`` is the word's name in
Jambu, its printed form with the number of a homonym, and stays as it is when the form is corrected.  ``Form`` is
in Biddulph's spelling, ``Page`` are the pages of Appendix A that have the word, and ``Printed`` is the English
headword and the cell of each of its lines.  ``Kind`` says what the word is to the word in ``Of``: a ``variant``,
a word ``derived`` from it, or a ``compound`` or phrase of several.

    python3 data/other/forms/raw_data/biddulph_nager_1880/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The links to Berger's words are in ``../burushaski_links_2026/``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM, BOOK = "20270101-biddulph-nager", "biddulph1880"
KEY = f"{BOOK}:nager"  # the book's nine other vocabularies are in ../biddulph_hindukush_1880/
NAGER = dialect_tag("Bur", "biddulph1880-nager", "Nager")
SCAN = {"url": "https://archive.org/details/dli.pahar.0973", "pages": "Appendix A, pp. iii-xxxix (images 197-233)",
        "file": "1880 Tribes Of The Hindoo Koosh By Biddulph S_djvu.txt", "retrieved": "2027-01-01",
        "sha256": "351bdf42a7793b5475ece22e6ce0f2a13a4a8921e230e87a90afc37bf7ed00d7"}
FIELDS = ["ID", "Page", "Form", "Gloss", "Tags", "Plural", "Kind", "Of", "Note", "Printed"]


def read_table() -> list[dict[str, str]]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"words.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table():
        key = f"{KEY}:{record['ID']}"
        targets = [f"{KEY}:{target}" for target in record["Of"].split("|") if target]
        if (len(targets) > 1) != (record["Kind"] == "compound") or (not targets) != (record["Kind"] == "word"):
            raise ValueError(f"{record['ID']}: {record['Kind']} of {targets}")
        variant = targets[0] if record["Kind"] == "variant" else ""
        plural = f"Plural: {record['Plural']}." if record["Plural"] else ""
        pages = f"{'pp.' if ',' in record['Page'] else 'p.'} {record['Page']}"
        rows.append(row("Bur", record["Form"], record["Gloss"], f"{BOOK}[{pages}]", key,
                        notes=" ".join(filter(None, (plural, record["Note"]))), variant_of=variant,
                        parents=() if variant else targets, tags=[*record["Tags"].split(), NAGER]))
        audit.append({"record": key, "status": "ingested", "raw": {field: value for field, value in record.items() if value},
                      "keys": [key]})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "biddulph-nager", rows, audit, seed=1880, install=options.install,
                     inputs={"scan": SCAN, "words.tsv": sha256(HERE / "words.tsv")})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
