#!/usr/bin/env python3
"""Install I. I. Zarubin's Burushaski words of Yasin (1927).

``words.tsv`` has one line for each form and is the place to correct a reading.  ``ID`` is the word's name in
Jambu, its printed form without the stress and the signs of palatal consonants and with the number of a homonym, and
stays as it is when the form is corrected.  ``Form`` is in Zarubin's letters, ``Present`` and ``Past`` are the first
or third person that the book gives beside a verb, ``Gloss`` our English for the Russian meaning, and ``Etymology``
what Zarubin says of other languages.  ``Kind`` says what the word is to the word in ``Of``: a ``variant``, a word
``derived`` from it, or a ``compound`` of several.

    python3 data/other/forms/raw_data/zarubin_yasin_1927/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The links to Berger's and Lorimer's words and to the foreign sources of
loanwords are in ``../burushaski_links_2026/``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM, BOOK = "20270101-zarubin-yasin", "zarubin1927"
YASIN = dialect_tag("Bur", "zarubin1927-yasin", "Yasin")
SCAN = {"url": "https://www.orientalstudies.ru/rus/images/pdf/journals/zkv_2_1927_23_zarubin.pdf",
        "pages": "pp. 327-341 and the index, pp. 342-349; printed page = page of the PDF + 273",
        "file": "the PDF, 91 pages with a text layer", "retrieved": "2027-01-01",
        "sha256": "e64f68d896f7a39fd9d3d91192f0f6d32dda75a4aeac936d409ad98a7f661761"}
FIELDS = ["ID", "Page", "Form", "Present", "Past", "Gloss", "Tags", "Plural", "Kind", "Of", "Etymology", "Note"]
FORMS = (("Plural", "Plural"), ("Present", "Present-future"), ("Past", "Past"))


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
        forms = [f"{label}: {record[field]}." for field, label in FORMS if record[field]]
        rows.append(row("Bur", record["Form"], record["Gloss"], f"{BOOK}[p. {record['Page']}]", key,
                        notes=" ".join(filter(None, (*forms, record["Note"]))), etymology=record["Etymology"],
                        variant_of=variant, parents=() if variant else targets, tags=[*record["Tags"].split(), YASIN]))
        audit.append({"record": key, "status": "ingested", "raw": {field: value for field, value in record.items() if value},
                      "keys": [key]})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "zarubin-yasin", rows, audit, seed=1927, install=options.install,
                     inputs={"scan": SCAN, "words.tsv": sha256(HERE / "words.tsv")})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
