#!/usr/bin/env python3
"""Install the words of Memon 1993, a book on the Sindhi of Shikarpur, in the north.

words.tsv has the words of its glossary and of its tables of forms as the book spells them, with a
reading in Latin letters and the meaning in English; links.csv has their origins, left-out.tsv the
examples that are not in. README.md explains the readings.

    python3 data/other/forms/raw_data/memon_shikarpur_1993/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270102-memon-shikarpur"
SOURCE = "memon1993shikarpur"
SEED = 1993
NORTH = dialect_tag("S", "mewaram1910-upper-sind", "Upper Sind")
# Whom the book names as the speakers of a word: their language, their dialect, and what the two do not say.
PEOPLE = {
    "Shikarpur": ("S", dialect_tag("S", "memon-s-shikarpur", "Shikarpur"), ""),
    "north": ("S", NORTH, ""),
    "Larkana": ("S", NORTH, "Said in Larkana."),
    "Jacobabad": ("S", NORTH, "Said around Jacobabad."),
    "Lar": ("S", dialect_tag("S", "la", "Lari"), ""),
    "Kohistan": ("S", dialect_tag("S", "baloch-s-kohistan", "Kohistan (Sindh)"), ""),
    "Machki": ("S", dialect_tag("S", "brohi-s-machki", "Machki"), ""),
    "Firaki": ("S", dialect_tag("S", "brohi-s-firaki", "Firaki"), ""),
    "Jaghdali": ("S", dialect_tag("S", "brohi-s-jaghdali", "Jaghdali"), ""),
    "Thari": ("thar", dialect_tag("thar", "brohi-thar-thari", "Thari"), ""),
    "Kachchhi": ("kcch", "", ""),
}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    inputs = {"scan": "https://archive.org/details/san_0347", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "memon-shikarpur", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
