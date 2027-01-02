#!/usr/bin/env python3
"""Install the words of Meghwar 2022, an article that compares Dhatki with Sindhi and its neighbours.

words.tsv has the words as the article spells them, with a reading in Latin letters and the meaning
in English; links.csv has their origins, left-out.tsv what is not in. README.md explains the readings.

    python3 data/other/forms/raw_data/meghwar_dhatki_2022/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270102-meghwar-dhatki"
SOURCE = "meghwar2022dhatki"
SEED = 2022
# Whom the article names as the speakers of a word: their language, their dialect, and what the two do not say.
PEOPLE = {
    "Dhatki": ("thar", "", ""),
    "Thari": ("thar", dialect_tag("thar", "brohi-thar-thari", "Thari"), ""),
    "Kachchhi": ("kcch", "", ""),
    "Parkari": ("parkari_koli", "", ""),
    "Lari": ("S", dialect_tag("S", "la", "Lari"), ""),
}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    inputs = {"article": "https://journal.sindhila.org/index.php/boli-journal/article/view/42",
              "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "meghwar-dhatki", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
