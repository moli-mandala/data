#!/usr/bin/env python3
"""Install the words of Raknai 2007, The Riverine Dialect of Sindhi.

words.tsv has the words as the book spells them, with a reading in Latin letters and the meaning in
English; links.csv has their origins. README.md explains the readings.

    python3 data/other/forms/raw_data/raknai_river_2007/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from typed_book import GUESSED, spoken  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-raknai-river"
SOURCE = "raknai2007"
SEED = 2007
BOATMEN = dialect_tag("S", "raknai-s-boatmen", "Boatmen of the Indus")
CLASSES = {
    "noun": ["noun"], "noun m": ["noun", "m"], "noun f": ["noun", "f"],
    "noun m pl": ["noun", "m", "pl"], "noun f pl": ["noun", "f", "pl"],
    "adj": ["adj"], "adj f": ["adj", "f"], "adv": ["adv"], "verb": ["verb"], "interj": ["interj"], "phrase": [],
}


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: dict[str, dict] = {}
    words = {line["Number"]: line for line in tabbed(HERE / "words.tsv")}
    for number, line in words.items():
        first = words.get(line["Variant_Of"], line)
        key = f"{SOURCE}:{number}"
        rows.append(row(
            "S", spoken(line["Reading"]), first["Meaning"], f"{SOURCE}[chapter {line['Chapter']}]", key,
            native=line["Printed"], notes=" ".join(filter(None, [line["Note"], GUESSED * bool(line["Vowels"])])),
            variant_of=f"{SOURCE}:{line['Variant_Of']}" if line["Variant_Of"] else "",
            tags=[*CLASSES[first["Class"]], *["multiword-expression"] * (" " in line["Reading"]), BOATMEN]))
        item = audit.setdefault(first["Number"], {"record": f"{SOURCE}:{first['Number']}", "raw": "",
                                                  "status": "ingested", "keys": []})
        item["raw"] = " | ".join(filter(None, [item["raw"], line["Printed"], line["Reading"], line["Meaning"]]))
        item["keys"].append(key)
    return rows, list(audit.values())


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"text": "https://library.sindhila.org/book/45", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "raknai-river", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
