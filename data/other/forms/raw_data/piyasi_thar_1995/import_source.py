#!/usr/bin/env python3
"""Install the words of Piyasi's essay on the Thari of Shah Latif's verse (1995).

words.tsv has each word of the 54 sentences once for each dialect, and the 31 words with which the
essay shows the sounds of Thari, with a reading in Latin letters, the meaning in English and, in the
note, the sentences that the word stands in; links.csv has the origins, left-out.tsv what is not in.
README.md explains the readings.

    python3 data/other/forms/raw_data/piyasi_thar_1995/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from typed_book import typed_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270102-piyasi-thar"
SOURCE = "piyasi1995thar"
SEED = 1995
# Which speech the essay names for a sentence: the language, the dialect, and what the two do not say.
PEOPLE = {
    "Dhatki": ("thar", "", ""),
    "Thari": ("thar", dialect_tag("thar", "brohi-thar-thari", "Thari"), "The essay names no single dialect for it."),
    "Marwari": ("Marw", "", ""),
    "Parkari": ("parkari_koli", "", ""),
}


def main() -> None:
    args = arguments(__doc__)
    rows, audit = typed_words(HERE / "words.tsv", SOURCE, PEOPLE)
    inputs = {"scan": "https://archive.org/details/san_0210", "words.tsv": sha256(HERE / "words.tsv")}
    summary = finish(STEM, HERE, "piyasi-thar", rows, audit, seed=SEED, inputs=inputs, install=args.install,
                     version="claude-opus-5-6")
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
