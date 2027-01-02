#!/usr/bin/env python3
"""Install the nine vocabularies of Biddulph's book of 1880 that stand beside the Burushaski one.

``words.tsv`` has one line for each word and is the place to correct a reading.  ``Language`` is Jambu's, and ``ID``
the word's name within it: its printed form with the number of a homonym.  It stays as it is when the form is
corrected.  ``Form`` is in Biddulph's spelling, ``Page`` are the pages that have the word, and ``Printed`` is the
English headword and the cell of each of its lines.  ``Kind`` says what the word is to the word in ``Of``: a
``variant``, a word ``derived`` from it, or a ``compound`` or phrase of several.  Biddulph does not say so himself.

    python3 data/other/forms/raw_data/biddulph_hindukush_1880/import_source.py [--install]

Offline; nothing here touches ``cldf/``.  The origins are in ``links.tsv``, which ``build_links.py`` reads.  It has to
run after this script, because a word that no release has yet gets its address from its row.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import FORMS, arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM, BOOK, NAME = "20270101-biddulph-hindukush", "biddulph1880", "biddulph-hindukush"
# Biddulph's own names are Shina (Gilgit dialect), Chiliss, Torwâlâk, Bushkarik, Gowro, Narisati, Khowar, Bushgali
# and Yidghah.
NAMES = {"Sh": "shina", "Chil": "chilisso", "Tor": "torwali", "Bshk": "kalami", "Gowro": "gowro",
         "Gaw": "gawar-bati", "Kho": "khowar", "Kt": "kati", "Yid": "yidgha"}
DIALECTS = {"Sh": dialect_tag("Sh", f"{BOOK}-gilgit", "Gilgit")}
SCAN = {"url": "https://archive.org/details/dli.pahar.0973", "pages": "Appendices B-J, pp. xl-clxix (images 234-363)",
        "file": "1880 Tribes Of The Hindoo Koosh By Biddulph S_djvu.txt", "retrieved": "2027-01-01",
        "sha256": "351bdf42a7793b5475ece22e6ce0f2a13a4a8921e230e87a90afc37bf7ed00d7"}
FIELDS = ["Language", "ID", "Page", "Form", "Gloss", "Tags", "Feminine", "Plural", "Other_Spelling", "Kind", "Of", "Note",
          "Printed"]
# Who found the relations within the lists (data/cognate-sets/README.md).
CLAUDE = "claude-opus-5-6"


def key(language: str, name: str) -> str:
    """The Entry_Key of a word."""
    return f"{BOOK}:{NAMES[language]}:{name}"


def read_table() -> list[dict[str, str]]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"words.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table():
        language, kind = record["Language"], record["Kind"]
        targets = [key(language, target) for target in record["Of"].split("|") if target]
        if (len(targets) > 1) != (kind == "compound") or (not targets) != (kind == "word"):
            raise ValueError(f"{language} {record['ID']}: {kind} of {targets}")
        forms = [f"{label}: {record[field]}." for label, field in (("Feminine", "Feminine"), ("Plural", "Plural")) if record[field]]
        if record["Other_Spelling"]:
            forms.append(f"Also written {record['Other_Spelling']}.")
        pages = f"{'pp.' if ',' in record['Page'] else 'p.'} {record['Page']}"
        rows.append(row(language, record["Form"], record["Gloss"], f"{BOOK}[{pages}]", key(language, record["ID"]),
                        notes=" ".join(filter(None, (*forms, record["Note"]))),
                        variant_of=targets[0] if kind == "variant" else "",
                        parents=() if kind == "variant" else targets,
                        tags=[*record["Tags"].split(), DIALECTS.get(language, "")]))
        audit.append({"record": rows[-1][10], "status": "ingested",
                      "raw": {field: value for field, value in record.items() if value}, "keys": [rows[-1][10]]})
    return rows, audit


def credited(rows: list[list[str]]) -> list[list[str]]:
    """The rows with their sixteenth column, Link_Source: who made the link to another word of the list."""
    return [[*line, CLAUDE if line[11] or line[13] else ""] for line in rows]


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, NAME, rows, audit, seed=1880, install=options.install,
                     inputs={"scan": SCAN, "words.tsv": sha256(HERE / "words.tsv")})
    if options.install:
        with (FORMS / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(credited(rows))
    print({field: value for field, value in summary.items() if field != "inputs"})


if __name__ == "__main__":
    main()
