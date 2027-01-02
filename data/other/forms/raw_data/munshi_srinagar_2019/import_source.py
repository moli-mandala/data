#!/usr/bin/env python3
"""Install the Burushaski words of Srinagar from Sadaf Munshi's grammar (2019) and dissertation (2006).

``words.tsv`` has one line for each word and is the place to correct a reading.  ``ID`` is the word's name in
Jambu, its form with the number of a homonym, and stays as it is when the form is corrected.  ``Work`` and
``Page`` say where it stands, with at most two pages, ``Gloss`` is a short wording of the meaning, and
``Printed`` has the spelling of the dissertation, which writes the sounds differently.  ``Kind`` says what the
word is to the word in ``Of``: a ``variant``, a word or phrase ``derived`` from it, or a ``compound`` of several.

    python3 data/other/forms/raw_data/munshi_srinagar_2019/import_source.py [--install]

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

STEM, KEY = "20270101-munshi-srinagar", "munshi-srinagar-2019"
SOURCES = {"2019": "munshi2019burushaski", "2006": "munshi2006burushaski"}
SRINAGAR = dialect_tag("Bur", "munshi2019-srinagar", "Srinagar")
BOOKS = {
    "2019": {"url": "https://archive.org/details/srinagar-burushaski-a-descriptive-and-comparative-account-by-sadaf-munshi",
             "sha256": "ad1b687733be7a940104694f81951ac73880e3d7fe42b8bb0557047a30291883", "retrieved": "2026-12-31"},
    "2006": {"url": "https://archive.org/details/jammu-and-kashmir-burushaski-language-language-contact-and-change-by-munshi-sadaf",
             "sha256": "96d83978a39e2e631b601d9d07d3090dcc94977bf7dbf33cceabb27588e03728", "retrieved": "2026-12-31"},
}
FIELDS = ["ID", "Work", "Page", "Form", "Number", "Gloss", "Tags", "Plural", "Kind", "Of", "Etymology", "Note", "Printed"]


def read_table() -> list[dict[str, str]]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"words.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def citation(record: dict[str, str]) -> str:
    return f"{SOURCES[record['Work']]}[{'pp.' if ',' in record['Page'] else 'p.'} {record['Page']}]"


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table():
        key = f"{KEY}:{record['ID']}"
        targets = [f"{KEY}:{target}" for target in record["Of"].split("|") if target]
        if (len(targets) > 1) != (record["Kind"] == "compound") or (not targets) != (record["Kind"] == "word"):
            raise ValueError(f"{record['ID']}: {record['Kind']} of {targets}")
        variant = targets[0] if record["Kind"] == "variant" else ""
        plural = f"Plural: {record['Plural']}." if record["Plural"] else ""
        rows.append(row("Bur", record["Form"], record["Gloss"], citation(record), key,
                        notes=" ".join(filter(None, (plural, record["Note"]))), etymology=record["Etymology"],
                        variant_of=variant, parents=() if variant else targets, tags=[*record["Tags"].split(), SRINAGAR]))
        audit.append({"record": key, "status": "ingested", "raw": {field: value for field, value in record.items() if value},
                      "keys": [key]})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "munshi-srinagar", rows, audit, seed=2019, install=options.install,
                     inputs={**{f"book of {year}": book for year, book in BOOKS.items()},
                             "words.tsv": sha256(HERE / "words.tsv")})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
