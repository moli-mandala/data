"""Census words that stand on the line of another meaning.

The words of a census volume come from sheets that the informants' languages filled one by one. Where a sheet had its prompts in
another order than the printed table, or one line more or less, the words were copied line by line all the same:

* Himachal Pradesh: Bhateali and Bilaspuri stand one line too low from item 185 on, three lines from item 249 and two lines from
  item 343 to 475, so that the word for "four" is printed under "five". Gaddi stands one line too high from item 343 to 436. Item
  244 prints "blind" for "bind" in all columns.
* Tamil Nadu: the Paniya words follow the English alphabet within each group of meanings, and the table does not. "Star" has
  kallu 'stone', and "spine" has paḷḷə 'belly', because "stomach" is no meaning of the table.

``census_displaced.csv`` has a line for each such cell: its key, its text, the meaning printed on its line, and the meaning that it
belongs to, read beside the other columns; two meanings divided by " | " are those of two words in one cell. The words keep a note of
the printed meaning.
"""

from __future__ import annotations

import csv
from pathlib import Path

TABLE = Path(__file__).with_suffix(".csv")
NOTE = "Printed under the meaning “{}”"


def _plain(text: str) -> str:
    return " ".join(text.split())


def load(path: Path = TABLE) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    cells = {row["Cell"]: row for row in rows}
    if len(cells) != len(rows):
        raise ValueError("a displaced cell is listed twice")
    return cells


DISPLACED = load()


def place(cell: str, text: str, printed: str, words: int) -> list[tuple[str, str]] | None:
    """The meaning and the note of each word of a displaced cell, or None for a cell on its own line."""
    row = DISPLACED.get(cell)
    if row is None or not words:
        return None
    if (_plain(text), printed) != (row["Text"], row["Printed"]):
        raise ValueError(f"{cell}: the table of displaced cells has {row['Text']!r} under {row['Printed']!r}")
    meant = row["Meaning"].split(" | ")
    if len(meant) not in (1, words):
        raise ValueError(f"{cell}: {len(meant)} meanings for {words} words")
    return [(meaning, NOTE.format(printed)) for meaning in (meant * words)[:words]]
