#!/usr/bin/env python3
"""Install the Odki of Kutch from the Linguistic Survey of India, vol. XI (Gipsy Languages).

list.tsv            the column "Odki (Cutch)" of the Survey's 241 words and sentences, pp. 178-210
sentence-words.tsv  words taken out of the sentences 220-241 and the postpositions

README.md explains the spelling and what is left out.

    python3 data/other/forms/raw_data/grierson_odki_1922/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from survey_list import answers, from_sentences  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-grierson-odki"
SOURCE = "grierson1922lsi11"
SCAN = "https://archive.org/details/in.ernet.dli.2015.76303"
SEED = 1922
KUTCH = dialect_tag("od", "grierson-od-kutch", "Kutch")
# The first number on each page that has the column.
PAGES = {1: 178, 26: 182, 53: 186, 80: 190, 107: 194, 134: 198, 161: 202, 188: 206, 215: 210}


def page(item: int, _variety: str = "") -> int:
    return PAGES[max(first for first in PAGES if first <= item)]


def survey_list(rows: list, audit: list) -> None:
    lines = {int(line["Item"]): line for line in tabbed(HERE / "list.tsv")}
    for item, line in lines.items():
        printed = line["Odki"]
        record = {"record": f"{SOURCE}:list:{item}:odki", "raw": f"{line['English']} | {printed}"}
        prompt, forms = answers(item, lines, "Odki")
        if prompt["Not_Installed"]:
            audit.append({**record, "status": f"not installed: {prompt['Not_Installed']}"})
            continue
        bracketed = {form.lower() for form in re.findall(r"\(([^()]+)\)", printed)}
        keys = []
        for number, form in enumerate(forms, 1):
            keys.append(record["record"] + (f":{number}" if number > 1 else ""))
            rows.append(row("od", form, prompt["Gloss"], f"{SOURCE}[p. {page(item)}, item {item}]", keys[-1],
                            notes="Printed in brackets." if form in bracketed else "",
                            tags=[*prompt["Tags"].split(), "multiword-expression" if " " in form else "", KUTCH]))
        audit.append({**record, "status": "ingested", "keys": keys})


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    survey_list(rows, audit)
    from_sentences(HERE / "sentence-words.tsv", {"Odki": ("od", KUTCH)}, SOURCE, page, rows, audit)
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": SCAN, **{path.name: sha256(path) for path in sorted(HERE.glob("*.tsv"))}}
    summary = finish(STEM, HERE, "grierson-odki", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
