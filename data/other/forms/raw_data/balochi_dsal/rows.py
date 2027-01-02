"""One row of the source table, before it is written."""
from __future__ import annotations

import collections
import re
from dataclasses import dataclass, field


@dataclass
class Row:
    book: str
    form: str
    gloss: str = ""
    native: str = ""
    notes: list[str] = field(default_factory=list)
    source: str = ""
    etymology: str = ""
    tags: list[str] = field(default_factory=list)
    variant: "Row | None" = None
    borrowed: str = ""
    parents: list["Row"] = field(default_factory=list)
    link_source: str = ""
    key: str = ""
    place: str = ""

    def note(self, text: str) -> None:
        if text and text not in self.notes:
            self.notes.append(text)

    def tag(self, *names: str) -> None:
        for name in names:
            if name and name not in self.tags:
                self.tags.append(name)


def name_all(rows: list[Row], book: str) -> None:
    """Entry keys: the spelling and the number of the word among those of the book that are spelled alike, always present."""
    count = collections.Counter()
    for row in rows:
        stem = re.sub(r"\s+", "_", re.sub(r"[\[\]]", "", row.form).strip())
        count[stem] += 1
        row.key = f"{book}:{stem}-{count[stem]}"


def main_form(row: Row) -> Row:
    """The word behind a chain of variants."""
    seen = []
    while row.variant is not None:
        assert row not in seen, f"variants in a circle: {[r.form for r in seen]}"
        seen.append(row)
        row = row.variant
    return row
