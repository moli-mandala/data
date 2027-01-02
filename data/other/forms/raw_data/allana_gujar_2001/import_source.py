#!/usr/bin/env python3
"""Install the words of Allana's sentences in Jatki, Kohistani of Sindh, Lasi and Jadgali (2001).

words.tsv has each word of the sentences once for each variety, with a reading in Latin letters, the
meaning in English and, in the note, the sentences that it stands in; links.csv has the origins,
left-out.tsv what is not in. README.md explains the readings.

    python3 data/other/forms/raw_data/allana_gujar_2001/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270102-allana-sentences"
SOURCE = "allana2001gujar"
SEED = 2001
# Whose speech each column of the tables gives: the language, the dialect, and what the two do not say.
PEOPLE = {
    "Jatki": ("jatki_sindh", "", ""),
    "Kohistan": ("S", dialect_tag("S", "baloch-s-kohistan", "Kohistan (Sindh)"), ""),
    "Lasi": ("lasi", "", ""),
    "Jadgali": ("Zadj", dialect_tag("Zadj", "allana-zadj-jadgali", "Jadgali (no place given)"), ""),
}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    inputs = {"scan": "https://archive.org/details/1_20210107", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "allana-sentences", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
