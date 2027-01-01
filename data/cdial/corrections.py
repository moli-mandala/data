"""Places in the text of CDIAL that no rule of the importer reads rightly, and how to read them.

``loan-lists.csv`` holds the lists of borrowed words, ``text-corrections.csv`` the rest: misprints, slips
of the digital text, meanings that Turner leaves to the reader, words that are listed inside a sentence
and words that a list only names.
"""

import csv
import re
from pathlib import Path

TABLES = [Path(__file__).with_name(name) for name in ("loan-lists.csv", "text-corrections.csv")]


def corrections():
    """{entry: [(table, printed, read as)]} in the order in which they apply."""
    table = {}
    for path in TABLES:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                table.setdefault(row["Entry_ID"], []).append((path.name, row["Printed"], row["Read_As"]))
    return table


def of_headwords(readings):
    """The readings that respell a headword and nothing else."""
    return [reading for reading in readings if re.fullmatch("<b>[^<]*</b>[¹²³⁴⁵]?", reading[1])]


def corrected(entry, readings):
    """The entry with its readings; ``↛`` in a reading stands for an arrow that names no loan."""
    for table, printed, read_as in readings:
        if entry.count(printed) != 1:
            raise ValueError(f"{table}: {printed!r} stands {entry.count(printed)} times in its entry")
        entry = entry.replace(printed, read_as)
    return entry
