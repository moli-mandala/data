"""Which old text each quotation of the dictionary comes from, for ``attestations.py``.

The source stands in brackets after a quotation: ``"অনুজীৱি নেদেখিয়া সেনাপতি গণ" (মা. ক., অযোধ্যাকাণ্ড)``. ``titles.csv``
says which text each bracket names, or that it names none; ``data/texts/`` says what the text is and when it was written.
"""

from __future__ import annotations

import re

from rows import Rows, Unit, letters, loose

FIELDS = "Entry_Key Siglum Locator Role".split()
CHRONICLES = "বুৰঞ্জী"                                    # a label too: a word of the chronicles


def plain(title: str) -> str:
    return loose(re.sub(r"[.,;:'\"।‘’]", "", title))


def cited(rows: Rows, unit: Unit) -> tuple[str, str]:
    """The key of the row that a quotation under this word belongs to, and its role.

    A phrase has no row. Its quotations count for the headword if the phrase contains it.
    """
    if unit.kind != "phrase":
        return unit.key or rows.row_of(unit), ""
    return cited(rows, unit.main)[0], "" if any(letters(head) in letters(unit.native) for head in unit.main.heads) else "phrase"


def citations(rows: Rows, titles: list[dict[str, str]]) -> list[dict[str, str]]:
    known = {plain(row["title"]): row for row in titles}
    used, unknown, out = set(), set(), {}
    for unit in rows.units:
        for sense in unit.part.senses:
            found = [source for _, source in sense.examples if source]
            unknown |= {source for source in found if plain(source) not in known}
            found += [name for name in re.findall(r"\(([^()]*)\)", sense.definition) if plain(name) in known]
            found += [name for name in sense.fields if name == CHRONICLES]
            key, role = cited(rows, unit) if found else ("", "")
            for title in map(plain, found):
                used.add(title)
                if key and title in known and known[title]["sign"]:
                    row = known[title]
                    out[key, row["sign"], row["part"], role] = None
    if unknown or used != set(known):
        raise ValueError(f"titles.csv lacks {sorted(unknown)[:5]} and has {sorted(set(known) - used)[:5]}, which nothing quotes")
    return [dict(zip(FIELDS, row)) for row in out]
