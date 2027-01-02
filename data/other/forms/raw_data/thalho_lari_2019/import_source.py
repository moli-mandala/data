#!/usr/bin/env python3
"""Install the words of Thalho 2019, a dictionary of Lari, the Sindhi of the south.

words.tsv has the words as the book spells them, with a reading in Latin letters and the meaning in
English; links.csv has their origins, left-out.tsv the names that are not in. README.md explains the readings.

    python3 data/other/forms/raw_data/thalho_lari_2019/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-thalho-lari"
SOURCE = "thalho2019"
SEED = 2019
LARI = dialect_tag("S", "la", "Lari")
# Whom the book names as the speakers of a word: their language, their dialect, and what the two do not say.
PEOPLE = {
    "": ("S", LARI, ""),
    "Lar": ("S", LARI, ""),
    "boatmen": ("S", LARI, "Said by the boatmen and fishermen."),
    "Kharo": ("S", LARI, "Said in Kharo Chhan, in the delta of the Indus."),
    "coast": ("S", dialect_tag("S", "thalho-s-coast", "Coast of Sindh"), ""),
    "Rehri": ("S", dialect_tag("S", "thalho-s-rehri", "Rehri"), ""),
    "Jats": ("jatki_sindh", dialect_tag("jatki_sindh", "thalho-jatki-coast", "Coast of Sindh"), ""),
}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    inputs = {"scan": "https://archive.org/details/san_0844", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "thalho-lari", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
