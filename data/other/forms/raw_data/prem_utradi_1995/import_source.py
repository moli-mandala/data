#!/usr/bin/env python3
"""Install the words of Prem 1995, a book on Utradi, the Sindhi of the north.

words.tsv has the words of its glossary and of its tables of forms as the book spells them, with a
reading in Latin letters and the meaning in English; links.csv has their origins, left-out.tsv the
entries that are not in. README.md explains the readings.

    python3 data/other/forms/raw_data/prem_utradi_1995/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270102-prem-utradi"
SOURCE = "prem1995utradi"
SEED = 1995
NORTH = dialect_tag("S", "mewaram1910-upper-sind", "Upper Sind")
# Whom the book names as the speakers of a word: their language, their dialect, and what the two do not say.
PEOPLE = {
    "north": ("S", NORTH, ""),
    "Shikarpur": ("S", dialect_tag("S", "memon-s-shikarpur", "Shikarpur"), ""),
    "Jacobabad": ("S", NORTH, "Said around Jacobabad."),
    "Lar": ("S", dialect_tag("S", "la", "Lari"), ""),
    "Kachchhi": ("kcch", "", ""),
    "Siraiki": ("srk", "", ""),
    "Balochi": ("Bal", "", ""),
    "Brahui": ("Brahui", "", ""),
}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    inputs = {"scan": "https://archive.org/details/san_0345", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "prem-utradi", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
