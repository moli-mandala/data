#!/usr/bin/env python3
"""Install the word lists of South Asian language isolates that were read for Jambu on 2026-12-31.

Each source has one table here, ``<name>.tsv``, with one line per word: this is the place to
correct a reading.  Its columns are the record of the source (``ID``; ``12v2`` is the second spelling
of record 12, ``12s1`` a synonym that the source gives there, ``12.1`` a phrase or a further sense),
the printed page, the form, the record of which the form is a variant, the meaning, the source's word
class, a note, and the source's own definition where the meaning is a shorter wording of it.

    python3 data/other/forms/raw_data/isolates_2026/import_source.py --install [name ...]

Offline; nothing here touches ``cldf/``.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

FIELDS = ["ID", "Page", "Form", "Variant_Of", "Gloss", "Class", "Note", "Printed"]
# De Silva's word classes; the number is his declension or conjugation.
VEDDA_CLASSES = {
    "AnN": ("noun", "animate noun, declension "), "InanN": ("noun", "inanimate noun, declension "),
    "PrN": ("pron", "pronoun, declension "), "Nm": ("num", ""), "VIrr": ("verb", "irregular verb"),
    "Irr": ("", ""), "InVpp": ("postp", ""), "InVpl": ("part", ""), "InVa": ("adv", ""),
    "InVd": ("", "demonstrative"), "InV": ("part", ""), "V": ("verb", "verb, conjugation "),
    "personified": ("noun", ""), "phrase": ("", ""), "prefix": ("prefix", ""), "name": ("", ""),
}
SOURCES = {
    "mohan-nihali": {
        "stem": "20261231-mohan-nihali", "source": "mohan2018nihali", "prefix": "mohan-nihali-2018",
        "language": "Ni", "tag": dialect_tag("Ni", "mohan2018-nihali-jamod", "Jamod"), "seed": 2018,
        "input": {"url": "https://archive.org/details/20240404_20240404_1326",
                  "sha256": "8ec6bb1c8fe59d093e758f4abba5fdc22354e3ac641cd9314f7fdae36063d0cd", "retrieved": "2026-12-31"},
    },
    "desilva-vedda": {
        "stem": "20261231-desilva-vedda", "source": "desilva1972vedda", "prefix": "desilva-vedda-1972",
        "language": "Vedda", "tag": "", "seed": 1972,
        "input": {"url": "https://archive.org/details/m-w-sugathapala-de-silva-1972-vedda-language-of-ceylon-texts-and-lexicon",
                  "sha256": "de47318644a83665fff4a1834cf2aaa192774d70fd7a5bd527e3f2de4887b8f3", "retrieved": "2026-12-31"},
    },
}


def read_table(name: str) -> list[dict[str, str]]:
    with (HERE / f"{name}.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{name}.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def vedda_class(label: str) -> tuple[str, str]:
    """The tag and the explained label of a class such as ``InanN4`` or ``Va3``."""
    if label in VEDDA_CLASSES:
        return VEDDA_CLASSES[label]
    stem = next(stem for stem in ("InanN", "AnN", "PrN", "V") if label.startswith(stem))
    tag, words = VEDDA_CLASSES[stem]
    return tag, words + label.removeprefix(stem)


def prepare(name: str) -> tuple[list[list[str]], list[dict]]:
    source = SOURCES[name]
    rows, audit = [], []
    for record in read_table(name):
        key = f"{source['prefix']}:{record['ID']}"
        raw = {field: value for field, value in record.items() if value}
        if record["Class"] == "name":
            audit.append({"record": key, "status": "excluded", "reason": "name of a person, clan or place", "raw": raw})
            continue
        notes, parents, tags = [record["Note"]], (), record["Class"].split()
        if name == "desilva-vedda":
            tag, label = vedda_class(record["Class"])
            tags = [tag]
            if label:
                notes.insert(0, f"{label[0].upper()}{label[1:]}.")
            if record["Class"] == "phrase":
                parents = (f"{source['prefix']}:{record['ID'].split('.')[0]}",)
        variant = f"{source['prefix']}:{record['Variant_Of']}" if record["Variant_Of"] else ""
        rows.append(row(source["language"], record["Form"], record["Gloss"], f"{source['source']}[p. {record['Page']}]",
                        key, notes=" ".join(filter(None, notes)), variant_of=variant, parents=parents,
                        tags=[*tags, source["tag"]]))
        audit.append({"record": key, "status": "ingested", "raw": raw, "keys": [key]})
    return rows, audit


def main() -> None:
    arguments = sys.argv[1:]
    install = "--install" in arguments
    for name in [item for item in arguments if item in SOURCES] or SOURCES:
        rows, audit = prepare(name)
        source = SOURCES[name]
        summary = finish(source["stem"], HERE, name, rows, audit, seed=source["seed"], install=install,
                         inputs={"book": source["input"], f"{name}.tsv": sha256(HERE / f"{name}.tsv")})
        print(name, {key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
