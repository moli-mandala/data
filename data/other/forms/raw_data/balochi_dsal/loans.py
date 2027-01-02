"""Origins outside Balochi.

Dames names a Sindhi, Panjabi, Hindi, Persian or Arabic word beside many of his. ``dames_loans.txt`` and ``dames_persian.txt``
say which word of Mewaram's, Singh's, McGregor's, Jukes's or Steingass's dictionary that is; the same word of the other books
(``same_words.csv``) gets the same origin. ``course_loans.txt`` has the loans that he does not name and the words that must not
get the origin of their group; ``alone`` there marks a loan beside which the other books have the inherited word (Persian *haft*
'seven' in one, *hapt* in the others).
"""
from __future__ import annotations

import csv

from rows import Row, main_form
from tables import CLAUDE, HERE, rows_of

# Words that Dames lists as another form of a word, or that could be formed from one, and that have a source word of their own.
OWN = {"āditwār", "khaṭra", "pholaɣ", "joraɣ", "lekho"}


def groups(books: dict[str, list[Row]]) -> dict[str, list[Row]]:
    """Entry key → the words of all books that are the same word."""
    by_key = {row.key: row for rows in books.values() for row in rows}
    sets: dict[str, list[Row]] = {}
    with (HERE / "same_words.csv").open(encoding="utf-8", newline="") as file:
        for line in csv.DictReader(file):
            sets.setdefault(line["Group"], []).append(by_key[line["Entry_Key"]])
    return {row.key: rows for rows in sets.values() for row in rows}


def stands_behind(row: Row) -> str:
    """The edition of Dames's vocabulary that names the source word, and Claude, who found it in a dictionary."""
    return f"{'dames1922balochi' if 'dames1922' in row.source else 'dames1881balochi'};{CLAUDE}"


class Names(dict):
    """Word by word: ``form@place`` of Dames's, ``book:form@place``, or the Entry_Key where a page has the same form twice."""

    def __missing__(self, name: str) -> Row:
        raise KeyError(f"no word, or more than one: {name}")


def named(books: dict[str, list[Row]]) -> Names:
    """All names by which the tables call a word; a name that fits two words is left out."""
    found: dict[str, list[Row]] = {}
    for book, rows in books.items():
        for row in rows:
            names = {row.key, f"{book}:{row.form}@{row.place.split(' ')[-1]}"}
            if book == "dames":
                names.add(f"{row.form}@{row.place}")
            for name in names:
                found.setdefault(name, []).append(row)
    return Names({name: rows[0] for name, rows in found.items() if len(rows) == 1})


def give(books: dict[str, list[Row]]) -> list[str]:
    """Give every word its source word; returns what does not fit."""
    place = named(books)
    same, odd = groups(books), []
    special = {}
    for name, key, who, *_ in rows_of("course_loans.txt"):
        row = place[name]
        special[row.key] = None
        if key != "-":
            row.borrowed, row.link_source = key, {"jambu": CLAUDE, "alone": CLAUDE}.get(who, f"{who};{CLAUDE}")
            special[row.key] = (key, row.link_source) if who != "alone" else None
    for name, key, *_ in rows_of("dames_loans.txt") + rows_of("dames_persian.txt"):
        row = place[name]
        who = stands_behind(row)
        if row.form in OWN:
            row.variant, row.parents = None, []
        word = main_form(row)
        for other in [word, *(r for r in same.get(word.key, []) if r is not word)]:
            if other.key in special or other.variant is not None or other.parents:
                continue
            if other.borrowed and other.borrowed != key:
                odd.append(f"{other.key} ‘{other.gloss[:30]}’: {other.borrowed} and {key} ({name})")
                continue
            other.borrowed, other.link_source = key, who
    for key, value in list(special.items()):                                     # what is said of one word holds for its group too
        if value and value[1] == CLAUDE:
            for other in same.get(key, []):
                if other.key not in special and not (other.borrowed or other.variant or other.parents):
                    other.borrowed, other.link_source = value
    return odd
