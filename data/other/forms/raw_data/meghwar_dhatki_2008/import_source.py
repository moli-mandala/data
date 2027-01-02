#!/usr/bin/env python3
"""Install the words of Meghwar 2008, an article on Dhatki and what has been written about it.

words.tsv has the words as the article spells them, with a reading in Latin letters and the meaning
in English; links.csv has their origins, left-out.tsv what is not in. README.md explains the readings.

    python3 data/other/forms/raw_data/meghwar_dhatki_2008/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402

STEM = "20270102-meghwar-dhatki-2008"
SOURCE = "meghwar2008dhatki"
SEED = 2008
PEOPLE = {"Dhatki": ("thar", "", "")}
# The web page has no page numbers, so a row cites the part of the article, the first number of its key.
PARTS = {"1": "on the land of Dhat", "2": "on Grierson's first sample", "3": "on Grierson's second sample",
         "4": "on Grierson's third sample", "5": "on Grierson's results", "6": "table of Grierson's forms",
         "7": "on Baloch's remarks"}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    for item in rows:
        item[7] = f"{SOURCE}[{PARTS[item[10].split(':')[1]]}]"
    inputs = {"article": "https://library.sindhila.org/book/32/read/1086",
              "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "meghwar-dhatki-2008", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
