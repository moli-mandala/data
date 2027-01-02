#!/usr/bin/env python3
"""Install volume 5, R to Y, of Bodding, *A Santal Dictionary* (Oslo: Det Norske Videnskaps-Akademi, 1936).

``records.csv`` is the volume as a table, one line to an entry: its headwords ("sahĩt | sahĩt́"), the book's
grammatical label, the meaning, and Bodding's remarks on use and on origin in a few words.  README.md says how
the table was made from the scan.  Bodding explains many words by another one ("the same as rabać ribić"); the
table names the entry whose meaning is meant, and the entries that a phrase or a formed word is made of.  Where
that word stands in one of his other four volumes, Campbell's dictionary of 1899 supplies it.  The column
``Unnamed_Parts`` has the words of a phrase to which Bodding himself does not refer; such a row says in its
``Link_Source`` that Claude Opus 5.6 found them.

    python3 data/other/forms/raw_data/bodding_santal_5_1936/import_source.py --install
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import FORMS, arguments, finish, read_rows, row, sha256  # noqa: E402

STEM = "20270102-bodding-santal-5"
SOURCE = "BSDV5"  # the siglum under which Rau 2019 cites it
PREFIX = "bodding1936santali"
LANGUAGE = "sa"
SEED = 1936
VERSION = "claude-opus-5-6"
CAMPBELL = "20261231-campbell-santali"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def build(records: list[dict]) -> tuple[list[list[str]], list[dict]]:
    """The rows, in the order of the book, and what became of each entry."""
    own = {record["Record"]: f"{PREFIX}:{record['Record']}" for record in records}
    rows, audit = [], []
    for record in records:
        key = own[record["Record"]]
        printed = ", ".join(filter(None, [record["Headwords"], record["Grammar"]]))
        item = {"record": record["Record"], "page": int(record["Page"]), "status": "installed", "keys": [],
                "raw": f"{printed}: {record['Meaning']}"}
        audit.append(item)
        if not record["Meaning"]:  # explained only in another volume
            item.update(status="no meaning", raw=printed)
            continue
        if record["Meaning_From"]:
            item["meaning_from"] = record["Meaning_From"]
        variant_of = own.get(record["Variant_Of"], record["Variant_Of"])
        parents = [own.get(name, name) for name in record["Parents"].split("|") if name]
        for place, word in enumerate(record["Headwords"].split(" | ")):
            word_key = f"{key}:v{place + 1}" if place else key
            page = f"{SOURCE}[p. {record['Page']}]"
            rows.append(row(
                LANGUAGE, word.lower(), record["Meaning"], page, word_key,
                notes=record["Note"], etymology=record["Origin"],
                variant_of=variant_of or (key if place else ""), parents=[] if place else parents,
                tags=record["Tags"].split(),
                link_source=f"{page};{VERSION}" if record["Unnamed_Parts"] and not place else ""))
            item["keys"].append(word_key)
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = build(read(HERE / "records.csv"))
    summary = finish(STEM, HERE, "bodding", rows, audit, seed=SEED, install=options.install,
                     inputs={"records.csv": sha256(HERE / "records.csv")},
                     elsewhere={item[10] for item in read_rows(FORMS / f"{CAMPBELL}.csv")})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
