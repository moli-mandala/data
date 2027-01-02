#!/usr/bin/env python3
"""Install the word table of George Hayward's letters from Gilgit and Yasin (1871).

``words.tsv`` has one line for each word of each list and is the place to correct a reading.  ``List`` is the column
of the book that the word belongs to, and ``ID`` its name there: its form with the number of a homonym.  It stays as
it is when the form is corrected.  ``Form`` is in Hayward's spelling, without capitals and without the commas that cut
a word into syllables; ``Page`` are the pages that have the word, and ``Printed`` is the page, the English headword
and the cell of each of its lines.  ``Kind`` says what the word is to the word in ``Of``: ``derived`` from it, or a
``compound`` or phrase of several.  The book does not say so.

    python3 data/other/forms/raw_data/hayward_1871/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The origins are in ``links.tsv``, which ``build_links.py`` reads, and for the
two Burushaski lists in ``../burushaski_links_2026/``.  Both have to run after this script, because a word that no
release has yet gets its address from its row.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import FORMS, arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM, BOOK, NAME = "20270102-hayward-dardistan", "hayward1871", "hayward-dardistan"
# The six columns: language, and the place where the book names more than the language.
LISTS = {
    "shina": ("Sh", dialect_tag("Sh", f"{BOOK}-gilgit", "Gilgit, Chilas, Darel")),
    "hunza-nager": ("Bur", dialect_tag("Bur", f"{BOOK}-hunza-nager", "Hunza and Nager")),
    "yasin": ("Bur", dialect_tag("Bur", f"{BOOK}-yasin", "Yasin")),
    "khowar": ("Kho", ""),
    "wakhi": ("Wkh", ""),
    "shughni": ("Shgh", dialect_tag("Shgh", f"{BOOK}-shughnan-roshan", "Shughnan and Roshan")),
}
SCAN = {"url": "https://archive.org/details/dli.pahar.0699", "pages": "18-30 (pages 23-35 of the PDF)",
        "file": "1871 Explorations in Gilgit and Yassin by Hayward from JRGSv41 s.pdf", "retrieved": "2027-01-01",
        "sha256": "227a665bab523611336e0797a4e01f15700c64a4fa5a8e604fce199f31f86c46"}
FIELDS = ["List", "ID", "Page", "Form", "Gloss", "Tags", "Other_Spelling", "Kind", "Of", "Note", "Printed"]
# Who found the relations within the lists (data/cognate-sets/README.md).
CLAUDE = "claude-opus-5-6"


def key(column: str, name: str) -> str:
    """The Entry_Key of a word."""
    return f"{BOOK}:{column}:{name}"


def read_table() -> list[dict[str, str]]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"words.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table():
        column, kind = record["List"], record["Kind"]
        language, dialect = LISTS[column]
        targets = [key(column, target) for target in record["Of"].split("|") if target]
        if kind != ("word" if not targets else "derived" if len(targets) == 1 else "compound"):
            raise ValueError(f"{column} {record['ID']}: {kind} of {targets}")
        other = f"Also written {record['Other_Spelling']}." if record["Other_Spelling"] else ""
        pages = f"{'pp.' if ',' in record['Page'] else 'p.'} {record['Page']}"
        rows.append(row(language, record["Form"], record["Gloss"], f"{BOOK}[{pages}]", key(column, record["ID"]),
                        notes=" ".join(filter(None, (other, record["Note"]))), parents=targets,
                        tags=[*record["Tags"].split(), dialect]))
        audit.append({"record": rows[-1][10], "status": "ingested",
                      "raw": {field: value for field, value in record.items() if value}, "keys": [rows[-1][10]]})
    return rows, audit


def credited(rows: list[list[str]]) -> list[list[str]]:
    """The rows with their sixteenth column, Link_Source: who made the link to another word of the list."""
    return [[*line, CLAUDE if line[13] else ""] for line in rows]


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, NAME, rows, audit, seed=1871, install=options.install,
                     inputs={"scan": SCAN, "words.tsv": sha256(HERE / "words.tsv")})
    if options.install:
        with (FORMS / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(credited(rows))
    print({field: value for field, value in summary.items() if field != "inputs"})


if __name__ == "__main__":
    main()
