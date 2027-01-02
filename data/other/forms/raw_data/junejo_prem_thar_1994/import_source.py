#!/usr/bin/env python3
"""Install the words of Junejo and Prem 1994, Thar jī Bolī (The Language of Thar).

words.tsv has the words as the book spells them, with a reading in Latin letters and the meaning in
English; links.csv has their origins. README.md explains the readings.

    python3 data/other/forms/raw_data/junejo_prem_thar_1994/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-junejo-prem-thar"
SOURCE = "junejoprem1994thar"
SEED = 1994
# The name that words.tsv has for a variety: its language in Jambu, and its dialect if it has one.
VARIETIES = {
    "Sindhi": ("S", ""),
    "Dhatki": ("thar", ""),
    "Thari": ("thar", dialect_tag("thar", "brohi-thar-thari", "Thari")),
    "Sodhki": ("thar", dialect_tag("thar", "junejoprem-thar-sodhki", "Sodhki")),
    "Marwari": ("Marw", dialect_tag("Marw", "junejoprem-marw-thar", "Thar (Sindh)")),
    "Gujarati": ("G", dialect_tag("G", "junejoprem-g-thar", "Thar (Sindh)")),
    "Parkari": ("parkari_koli", ""),
    "Lasi": ("lasi", ""),
    "Kachchhi": ("kcch", ""),
}
CLASSES = {
    "noun": ["noun"], "noun m": ["noun", "m"], "noun f": ["noun", "f"],
    "noun pl": ["noun", "pl"], "noun m pl": ["noun", "m", "pl"], "noun f pl": ["noun", "f", "pl"],
    "adj": ["adj"], "adj f": ["adj", "f"], "adv": ["adv"], "verb": ["verb"], "pron": ["pron"], "num": ["num"],
    "postp": ["postp"], "conj": ["conj"], "interj": ["interj"], "interr": ["interr"], "neg": ["neg"], "phrase": [],
}
GUESSED = "The book does not show the short vowels, so they are a guess."
# Sindhi writes every nasal before a stop with the letter n; it is spoken at the place of that stop.
# An h after l, ṛ, n or m is the breath of that sound, as in the one Sindhi letter for bʰ.
PLACES = (("k g ɠ", "ŋ"), ("c j ʄ", "ñ"), ("ṭ ḍ ᶑ", "ṇ"), ("p b ɓ", "m"))


def spoken(reading: str) -> str:
    for stops, nasal in PLACES:
        reading = re.sub(f"n(?=[{stops.replace(' ', '')}])", nasal, reading)
    return re.sub(r"(?<=[lṛnm])h", "ʰ", reading)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: dict[str, dict] = {}
    words = {line["Number"]: line for line in tabbed(HERE / "words.tsv")}
    for number, line in words.items():
        first = words.get(line["Variant_Of"], line)
        key = f"{SOURCE}:{number}"
        language, dialect = VARIETIES[line["Variety"]]
        place = f"p. {line['Page']}" + f", no. {line['Item']}" * bool(line["Item"])
        rows.append(row(
            language, spoken(line["Reading"]), first["Meaning"], f"{SOURCE}[{place}]", key,
            native=line["Printed"], notes=" ".join(filter(None, [line["Note"], GUESSED * bool(line["Vowels"])])),
            variant_of=f"{SOURCE}:{line['Variant_Of']}" if line["Variant_Of"] else "",
            tags=[*CLASSES[first["Class"]], *["multiword-expression"] * (" " in line["Reading"]), *filter(None, [dialect])]))
        item = audit.setdefault(first["Number"], {"record": f"{SOURCE}:{first['Number']}", "raw": "",
                                                  "status": "ingested", "keys": []})
        item["raw"] = " | ".join(filter(None, [item["raw"], line["Printed"], line["Reading"], line["Meaning"]]))
        item["keys"].append(key)
    return rows, list(audit.values())


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": "https://archive.org/details/san_0346", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "junejo-prem-thar", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
