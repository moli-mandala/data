#!/usr/bin/env python3
"""Install Quwat K. Sunny's Burushaski dictionary of Yasin (2023; the letter B, 39 pages).

``words.tsv`` has one line for each headword and is the place to correct a reading.  ``ID`` is the printed
page and the number of the headword on it (``18.13v2`` is the second of two forms printed as one headword),
``Number`` Sunny's number of a homonym, ``Phonemic`` the printed pronunciation, ``Gloss`` a short wording of
the meaning.  ``Kind`` says what the word is to the headword in ``Of``: an inflected ``form``, a ``variant``, a
word or phrase ``derived`` from it, or a compound of several headwords (``component``).  An ``excluded`` line
gives the reason in ``Note``.

    python3 data/other/forms/raw_data/sunny_yasin_2023/import_source.py [--install]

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

STEM, KEY, SOURCE = "20270101-sunny-yasin", "sunny-yasin-2023", "sunny2023burushaski"
YASIN = dialect_tag("Bur", "sunny2023-yasin", "Yasin")
BOOK = {"url": "https://archive.org/details/burushaski-barken-burushaski-dictionary",
        "sha256": "4f90ba7f11cf0ba7c0508c807b82ff0ae1bb20ec2fced2dd2a5e0903194dbe93", "retrieved": "2026-12-31"}
FIELDS = ["ID", "Page", "Form", "Number", "Phonemic", "Plural", "Class", "Gloss", "Kind", "Of", "Etymology", "Note"]
# Sunny's labels.  He puts NP, VP and IDM before phrases of every kind, so these three say nothing here.
CLASSES = {
    "N": "noun", "ADJ": "adj", "AdjP": "adj", "ADV": "adv", "AdvP": "adv", "INT.ADV": "adv interr", "INT": "interr",
    "V": "verb", "V./GER": "verb ger", "COP": "verb", "IMP": "verb impv", "IMP.PL": "verb impv pl",
    "IMP.PL2": "verb impv pl", "PRO": "pron", "Indf.PRON": "pron indef", "INDF": "indef", "indf": "indef",
    "QNT": "", "DET": "", "NUM": "num", "CONJ": "conj", "EXCL": "interj", "POST.P": "postp", "DAT": "dat",
    "LOC": "loc", "ABL": "abl", "GEN": "gen", "NP": "", "VP": "", "IDM": "", "": "",
}


def read_table() -> list[dict[str, str]]:
    with (HERE / "words.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != FIELDS:
            raise ValueError(f"words.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


def tags(label: str) -> list[str]:
    """The tags of a label such as ``N y``, a noun of the class y."""
    word_class, _, noun_class = label.partition(" ")
    return [*CLASSES[word_class].split(), {"x": "Burushaski-class-X", "y": "Burushaski-class-Y", "": ""}[noun_class], YASIN]


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in read_table():
        key = f"{KEY}:{record['ID']}"
        raw = {field: value for field, value in record.items() if value}
        if record["Kind"] == "excluded":
            audit.append({"record": key, "status": "excluded", "reason": record["Note"], "raw": raw})
            continue
        targets = [f"{KEY}:{target}" for target in record["Of"].split("|") if target]
        if (len(targets) > 1) != (record["Kind"] == "component") or (not targets) != (record["Kind"] == "word"):
            raise ValueError(f"{record['ID']}: {record['Kind']} of {targets}")
        variant = targets[0] if record["Kind"] in ("form", "variant") else ""
        rows.append(row("Bur", record["Form"], record["Gloss"], f"{SOURCE}[p. {record['Page']}]", key,
                        phonemic=record["Phonemic"], notes=" ".join(filter(None, (record["Plural"], record["Note"]))),
                        etymology=record["Etymology"], variant_of=variant, parents=() if variant else targets,
                        tags=tags(record["Class"])))
        audit.append({"record": key, "status": "ingested", "raw": raw, "keys": [key]})
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = prepare()
    summary = finish(STEM, HERE, "sunny-yasin", rows, audit, seed=2023, install=options.install,
                     inputs={"book": BOOK, "words.tsv": sha256(HERE / "words.tsv")})
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
