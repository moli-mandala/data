#!/usr/bin/env python3
"""Install the word list of Rohra 1966, "Descriptive analysis of Kachi", for the speech of Mandvi.

words.tsv    the list of the thesis, pp. 337-421, 2,162 entries
grammar.tsv  numerals, pronouns and postpositions that stand only in the chapters on grammar

README.md explains the spelling, the columns and what is left out.

    python3 data/other/forms/raw_data/rohra_kachi_1966/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from thesis import thesis_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-rohra-kachi"
SOURCE = "rohra1966kachi"
SCAN = "https://archive.org/details/20240517_20240517_1933"
SEED = 1966
MANDVI = dialect_tag("kcch", "rohra-kcch-mandvi", "Mandvi")


def prepare() -> tuple[list[list[str]], list[dict]]:
    return thesis_words(HERE, SOURCE, MANDVI, ("Form", "Meaning", "Remark"))


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": SCAN, **{path.name: sha256(path) for path in sorted(HERE.glob("*.tsv"))}}
    summary = finish(STEM, HERE, "rohra-kachi", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
