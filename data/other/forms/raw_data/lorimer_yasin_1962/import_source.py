#!/usr/bin/env python3
"""Install D. L. R. Lorimer's Burushaski words of Yasin (1962).

``words.tsv`` has one line for each form and is the place to correct a reading.  ``ID`` is the word's name in
Jambu, its printed form without the stress and with the number of a homonym, and stays as it is when the form is
corrected.  ``Form`` is in Lorimer's letters, ``Present`` is the base of the present tense of a verb, ``Gloss`` a
short wording of the meaning, ``Etymology`` what Lorimer says of other languages, and ``Printed`` the headword with
all its forms as the book has it.  ``Kind`` says what the word is to the word in ``Of``: a ``variant``, a word
``derived`` from it, or a ``compound`` or phrase of several.

    python3 data/other/forms/raw_data/lorimer_yasin_1962/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The links to Berger's words and to the foreign sources of loanwords are in
``../burushaski_links_2026/``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM, BOOK = "20270101-lorimer-yasin", "lorimer1962"
YASIN = dialect_tag("Bur", "lorimer1962-yasin", "Yasin")
SCAN = {"url": "https://archive.org/details/werchikwar-english-vocubalry", "pages": "pp. 1-272 and the index, pp. 343-391, two on each image",
        "file": "the PDF, 204 images without text", "retrieved": "2026-12-31",
        "sha256": "afac05dbd723cd8c030ae9632b89080432578ea1dc33f7b819c4df59a9fc3a3c"}
FIELDS = ["ID", "Page", "Form", "Present", "Gloss", "Tags", "Plural", "Kind", "Of", "Etymology", "Note", "Printed"]


def read_table() -> list[dict[str, str]]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"words.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table():
        key = f"{BOOK}:{record['ID']}"
        targets = [f"{BOOK}:{target}" for target in record["Of"].split("|") if target]
        if (len(targets) > 1) != (record["Kind"] == "compound") or (not targets) != (record["Kind"] == "word"):
            raise ValueError(f"{record['ID']}: {record['Kind']} of {targets}")
        variant = targets[0] if record["Kind"] == "variant" else ""
        forms = [f"{label}: {record[field]}." for field, label in (("Plural", "Plural"), ("Present", "Present base")) if record[field]]
        rows.append(row("Bur", record["Form"], record["Gloss"], f"{BOOK}[p. {record['Page']}]", key,
                        notes=" ".join(filter(None, (*forms, record["Note"]))), etymology=record["Etymology"],
                        variant_of=variant, parents=() if variant else targets, tags=[*record["Tags"].split(), YASIN]))
        audit.append({"record": key, "status": "ingested", "raw": {field: value for field, value in record.items() if value},
                      "keys": [key]})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "lorimer-yasin", rows, audit, seed=1962, install=options.install,
                     inputs={"scan": SCAN, "words.tsv": sha256(HERE / "words.tsv")})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
