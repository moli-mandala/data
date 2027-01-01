#!/usr/bin/env python3
"""Install the Lasi words of Amin and Ali 2021, "Phonological and morphological variations between Lasi and Standard Sindhi".

words.tsv holds the 114 rows of the article's 17 tables (pp. 187-191) as printed, up to the column Meaning.
The columns after it say how a row is read: gloss, tags, a note, or the row that has the same word.
README.md explains the spelling.

    python3 data/other/forms/raw_data/amin_lasi_2021/import_source.py --install
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402

STEM = "20261231-amin-lasi"
SOURCE = "amin2021lasi"
SEED = 2021
NO_PHONETIC_FORM = "The article gives no phonetic form."


def phonetic(printed: str) -> str:
    """The article puts capitals and a capital Ʌ into its phonetic column; they are ordinary signs."""
    return unicodedata.normalize("NFC", printed.lower())


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    lines = {line["Row"]: line for line in tabbed(HERE / "words.tsv")}
    for number, line in lines.items():
        record = {"record": f"{SOURCE}:{number}",
                  "raw": " | ".join(line[name] for name in ("Lasi", "Lasi_Phonetic", "Sindhi", "Sindhi_Phonetic", "Meaning"))}
        if first := line["Same_As"]:
            if not lines[first]["Gloss"]:
                raise ValueError(f"row {number}: row {first} has no word of its own")
            audit.append({**record, "status": f"the same word as {first}"})
            continue
        same = [number, *(other for other, item in lines.items() if item["Same_As"] == number)]
        places = dict.fromkeys(f"p. {lines[item]['Page']}, table {item.split('.')[0]}" for item in same)
        sindhi = f"Standard Sindhi: {line['Sindhi'].lower()}" + (f" ({phonetic(line['Sindhi_Phonetic'])})" if line["Sindhi_Phonetic"] else "")
        keys = []
        for turn, form in enumerate(line["Lasi"].lower().split("/"), 1):
            keys.append(record["record"] + (f":{turn}" if turn > 1 else ""))
            heard = phonetic(line["Lasi_Phonetic"]) if turn == 1 else ""
            rows.append(row("lasi", form, line["Gloss"], ";".join(f"{SOURCE}[{place}]" for place in places), keys[-1], phonemic=heard,
                            notes=" ".join(filter(None, [line["Note"], "" if heard else NO_PHONETIC_FORM, sindhi + "."])),
                            tags=[*line["Tags"].split(), "multiword-expression" if " " in form else ""]))
        audit.append({**record, "status": "ingested", "keys": keys})
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"article": "https://doi.org/10.37534/bp.jhssr.2021.v3.n2.id1109.p181", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "amin-lasi", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
