#!/usr/bin/env python3
"""Install the word list of Neela 1977, "Descriptive analysis of Halai Bhatia (a sub-dialect of Kacchi)".

words.tsv    the list of the thesis, pp. 312-434, 3,118 entries
grammar.tsv  pronouns, postpositions and forms of "to be" from pp. 261-300

README.md explains the spelling, the columns and what is left out.

    python3 data/other/forms/raw_data/neela_halai_1977/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, sha256  # noqa: E402
from thesis import thesis_words  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-neela-halai"
SOURCE = "neela1977halai"
SCAN = "https://archive.org/details/20240512_20240512_1426"
SEED = 1977
HALAI = dialect_tag("kcch", "neela-kcch-halai", "Halai Bhatia (Jamnagar)")


def prepare() -> tuple[list[list[str]], list[dict]]:
    return thesis_words(HERE, SOURCE, HALAI, ("Form", "Class", "Meaning", "Remark"))


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"scan": SCAN, **{path.name: sha256(path) for path in sorted(HERE.glob("*.tsv"))}}
    summary = finish(STEM, HERE, "neela-halai", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
