#!/usr/bin/env python3
"""Install the words of Thalho 2019, a dictionary of Lari, the Sindhi of the south.

words.tsv has the words as the book spells them, with a reading in Latin letters and the meaning in
English; links.csv has their origins, left-out.tsv the names that are not in. README.md explains the readings.

    python3 data/other/forms/raw_data/thalho_lari_2019/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-thalho-lari"
SOURCE = "thalho2019"
SEED = 2019
LARI = dialect_tag("S", "la", "Lari")
# Whom the book names as the speakers of a word: their dialect, and what the dialect alone does not say.
PEOPLE = {
    "": (LARI, ""),
    "Lar": (LARI, ""),
    "boatmen": (LARI, "Said by the boatmen and fishermen."),
    "Kharo": (LARI, "Said in Kharo Chhan, in the delta of the Indus."),
    "coast": (dialect_tag("S", "thalho-s-coast", "Coast of Sindh"), ""),
    "Rehri": (dialect_tag("S", "thalho-s-rehri", "Rehri"), ""),
    "Jats": (dialect_tag("jatki_sindh", "thalho-jatki-coast", "Coast of Sindh"), ""),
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
        people = line["Speakers"].split(", ")
        classes = [] if line["Class"] == "phrase" else line["Class"].split()
        rows.append(row(
            "jatki_sindh" if "Jats" in people else "S", spoken(line["Reading"]), line["Meaning"],
            ";".join(f"{SOURCE}[p. {page}]" for page in line["Page"].split()), key, native=line["Printed"],
            notes=" ".join(filter(None, [*(PEOPLE[name][1] for name in people), line["Note"], GUESSED * bool(line["Vowels"])])),
            variant_of=f"{SOURCE}:{line['Variant_Of']}" if line["Variant_Of"] else "",
            tags=[*classes, *["multiword-expression"] * (" " in line["Reading"]),
                  *dict.fromkeys(PEOPLE[name][0] for name in people)]))
        item = audit.setdefault(first["Number"], {"record": f"{SOURCE}:{first['Number']}", "raw": "",
                                                  "status": "ingested", "keys": []})
        item["raw"] = " | ".join(filter(None, [item["raw"], line["Printed"], line["Reading"], line["Meaning"]]))
        item["keys"].append(key)
    return rows, list(audit.values())


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": "https://archive.org/details/san_0844", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "thalho-lari", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
