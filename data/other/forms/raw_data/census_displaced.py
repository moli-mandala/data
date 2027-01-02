"""Census words that stand on the line of another meaning.

The words of a census volume come from sheets that the informants' languages filled one by one. Where a sheet had its prompts in
another order than the printed table, or one line more or less, the words were copied line by line all the same:

* Himachal Pradesh: Bhateali and Bilaspuri stand one line too low from item 185 on, three lines from item 249 and two lines from
  item 343 to 475, so that the word for "four" is printed under "five". Gaddi stands one line too high from item 343 to 436. Item
  244 prints "blind" for "bind" in all columns.
* Tamil Nadu: the Paniya words follow the English alphabet within each group of meanings, and the table does not. "Star" has
  kallu 'stone', and "spine" has paḷḷə 'belly', because "stomach" is no meaning of the table.
* The questionnaire exists in two versions, and the volumes print the later one. Awadhi, Khariboli, Pratapgarhi, Rathodi, Malham
  and Urtia in Uttar Pradesh and Maliyad and a few others in Tamil Nadu answer the older one at some 45 places: "to vomit" is printed
  as "visit", "fly" as "hen", "island" as "pond". In Uttar Pradesh the printed English is wrong for most columns at the items "tall"
  (the answers mean 'guest'), "hide" ('lie down'), "some" ('empty') and "smooth" ('kind').
* In all volumes single questions were misheard: "weep" for "wipe", "aunt" for "ant", "hat" for "hot", "house" for "louse", "widow"
  for "window", "lean" for "clean", "say", "see" and "sew" for "saw".

``census_displaced.csv`` has a line for each such cell: its key, its text, the meaning printed on its line, and the meaning that it
belongs to, read beside the other columns of its table and the other words of its own column; meanings divided by " | " are those of
several words in one cell. A word with another meaning than the printed one keeps a note of that.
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
    return [(meaning, NOTE.format(printed) if meaning != printed else "") for meaning in (meant * words)[:words]]
