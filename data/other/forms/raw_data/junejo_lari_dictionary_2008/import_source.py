#!/usr/bin/env python3
"""Install the dictionary of Lari words in Junejo 2008, Lari and Kachchhi, pp. 32-61.

words.tsv has the words as printed, with a reading in Latin letters and the meaning in English;
links.csv has their origins. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/junejo_lari_dictionary_2008/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-junejo-lari-dictionary"
SOURCE = "junejo2008dictionary"
SEED = 2008
LARI = dialect_tag("S", "la", "Lari")
CLASSES = {
    "noun": ["noun"], "noun m": ["noun", "m"], "noun f": ["noun", "f"],
    "noun m pl": ["noun", "m", "pl"], "noun f pl": ["noun", "f", "pl"],
    "adj": ["adj"], "adj f": ["adj", "f"], "adj f pl": ["adj", "f", "pl"],
    "verb": ["verb"], "adv": ["adv"], "pron": ["pron"], "pron interr": ["pron", "interr"],
    "num": ["num"], "postp": ["postp"], "interj": ["interj"], "phrase": [],
}
# Sindhi writes every nasal before a stop with the letter n; it is spoken at the place of that stop.
# An h after l, ṛ, n or m is the breath of that sound, as in the one Sindhi letter for bʰ.
PLACES = (("k g ɠ", "ŋ"), ("c j ʄ", "ñ"), ("ṭ ḍ ᶑ", "ṇ"), ("p b ɓ", "m"))


def spoken(reading: str) -> str:
    for stops, nasal in PLACES:
        reading = re.sub(f"n(?=[{stops.replace(' ', '')}])", nasal, reading)
    return re.sub(r"(?<=[lṛnm])h", "ʰ", reading)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    for line in tabbed(HERE / "words.tsv"):
        key = f"{SOURCE}:lari:{line['Number']}"
        forms = [(line["Reading"], line["Printed"])]
        if line["Also_Reading"]:
            forms.append((line["Also_Reading"], line["Also_Printed"]))
        keys = []
        for turn, (reading, printed) in enumerate(forms):
            tags = [*CLASSES[line["Class"]], *["multiword-expression"] * (" " in reading), LARI]
            keys.append(key + (":also" if turn else ""))
            rows.append(row("S", spoken(reading), line["Meaning"], f"{SOURCE}[p. {line['Page']}]", keys[-1],
                            native=printed, notes="" if turn else line["Note"],
                            variant_of=key if turn else "", tags=tags))
        audit.append({"record": key, "raw": " | ".join([line["Printed"], line["Reading"], line["Meaning"]]),
                      "status": "ingested", "keys": keys})
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"text": "https://library.sindhila.org/book/25", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "junejo-lari-dictionary", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
