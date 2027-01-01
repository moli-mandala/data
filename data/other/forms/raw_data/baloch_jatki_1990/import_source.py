#!/usr/bin/env python3
"""Install the Jatki words of Baloch 1990, History of the Sindhi language and literature, pp. 39-46.

words.tsv has the words that the section on the speech of the Jats names, and sentences.tsv its short
sentences, which are the forms of "to come"; of each sentence at most one word is installed.
README.md explains the reading of the print.

    python3 data/other/forms/raw_data/baloch_jatki_1990/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-baloch-jatki"
SOURCE = "baloch1990sindhi"
SEED = 1990
VARIETIES = {
    "Jatki": ("jatki_sindh", ""),
    "Sindhi of Kohistan": ("S", dialect_tag("S", "baloch-s-kohistan", "Kohistan (Sindh)")),
    "Sindhi of Lar (country speech)": ("S", dialect_tag("S", "la", "Lari")),
    "Dhatki": ("thar", ""),
}


def native(printed: str) -> str:
    """``^`` stands for the small sign over a letter that has no vowel after it."""
    return printed.replace("^", "")


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    words = [(line["Number"], line, line["Reading"]) for line in tabbed(HERE / "words.tsv")]
    sentences = [(f"sentence:{line['Number']}", line, line["Word"]) for line in tabbed(HERE / "sentences.tsv")]
    for number, line, forms in [*words, *sentences]:
        record = {"record": f"{SOURCE}:{number}", "raw": " | ".join([line["Printed"], line["Reading"], line["Sindhi"]])}
        if line["Not_Installed"]:
            audit.append({**record, "status": f"not installed: {line['Not_Installed']}"})
            continue
        language, dialect = VARIETIES[line.get("Variety", "Jatki")]
        printed = [native(item) for item in line["Printed"].split(", ")]
        readings = forms.split(", ")
        pages = line["Page"]
        note = f"Baloch’s Sindhi equivalent: {line['Sindhi']}."
        if number.startswith("sentence"):  # the word stands in a sentence, so the cell of the print is that sentence
            printed = []
            note = f"From the sentence {line['Reading']} “{line['Meaning']}”."
        keys = []
        for turn, form in enumerate(readings):
            keys.append(record["record"] + (f":{turn + 1}" if turn else ""))
            rows.append(row(language, form, line["Gloss"], f"{SOURCE}[{'pp.' if ',' in pages else 'p.'} {pages}]", keys[-1],
                            native=printed[turn] if turn < len(printed) else "", notes=" ".join(filter(None, [line["Note"], note])),
                            variant_of=keys[0] if turn else "", tags=[*line["Tags"].split(), dialect]))
        audit.append({**record, "status": "ingested", "keys": keys})
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": "https://archive.org/details/san2020-95",
              **{name: sha256(HERE / name) for name in ("words.tsv", "sentences.tsv")}}
    summary = finish(STEM, HERE, "baloch-jatki", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
