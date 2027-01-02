"""File the words of other dictionaries under the section of Turner's entry that has them.

Turner divides many entries into numbered sections with an ancestor each: 9297 is *būṭa, 9297-2 is
*būṭṭa. Most works are linked to the number of the entry alone, so that Hindi būṭā of another dictionary
would hang on *būṭa while Turner's own Hindi būṭā stands under *būṭṭa. Where Turner prints the same word
of the same language in one section and not under the main number, every such word goes to that section.

The rule reads the finished links, so it follows Turner's words wherever unify_cldf.py files them, also
in a section that infer_extensions.py has found. A link that names a section stays as it is, and so does
an origin that Jambu gives the word itself (data/cognate-sets).

data/cdial/section-choices.csv has the words for which that would be wrong, because another word is
spelled the same way, and those that Turner prints in two sections. Section is the place of the word, or
empty where it stays under the main number.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLE = "data/cdial/section-choices.csv"
FIELDS = ["Entry", "Language_ID", "Word", "Section", "Note", "By"]
PLACE = re.compile(r"(\d+[a-z]?)(-\d+x?)?")
KINDS = ("reflex", "borrowed")


def read_choices(root=ROOT):
    """(entry, language, word) -> section, or "" for the main number."""
    path = Path(root) / TABLE
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{path} columns are {reader.fieldnames!r}, expected {FIELDS!r}")
        choices = {}
        for row in reader:
            key = (row["Entry"], row["Language_ID"], row["Word"])
            if key in choices or not (row["Note"] and row["By"]):
                raise ValueError(f"{path}: {key} stands there twice, or has no note or no name")
            if row["Section"] and not re.fullmatch(re.escape(row["Entry"]) + r"-\d+x?", row["Section"]):
                raise ValueError(f"{path}: {row['Section']} is no section of {row['Entry']}")
            choices[key] = row["Section"]
    return choices


def places(forms, edges):
    """Read the links once. Return where Turner has each word, and the words linked to a whole entry.

    The first is ``{(entry, language, word): {number of the entry or of a section}}``, the second
    ``{form ID: (entry, language, word)}``.
    """
    words = {row["ID"]: row for row in forms}
    turner, linked, named = defaultdict(set), {}, set()
    for edge in edges:
        place = PLACE.fullmatch(edge["Parent_ID"]) if edge["Kind"] in KINDS else None
        word = words.get(edge["Child_ID"]) if place else None
        if word is None:
            continue
        key = (place[1], word["Language_ID"], word["Form"].strip().strip("-°"))
        if word["Source"].startswith("CDIAL"):
            turner[key].add(edge["Parent_ID"])
        elif place[2]:
            named.add((word["ID"], place[1]))
        elif edge["Rank"] == "1":
            linked[word["ID"]] = key
    return turner, {word: key for word, key in linked.items() if (word, key[0]) not in named}


def moves(forms, edges, choices, own=frozenset()):
    """Return ``{form ID: section}`` for the words that go to a section, and those that could go to two.

    ``own`` are the words whose origin Jambu gives itself."""
    turner, linked = places(forms, edges)
    settled, open_words = {}, {}
    for word, key in linked.items():
        sections = turner.get(key, {key[0]})
        if key[0] in sections or word in own:
            continue
        section = choices.get(key) if key in choices else min(sections) if len(sections) == 1 else None
        if section is None:
            open_words[word] = sorted(sections)
        elif section:
            settled[word] = section
    return settled, open_words


def apply_to_build(forms, edges_path, own=frozenset(), root=ROOT):
    """Pipeline hook after the curated links: rewrite the table of links, and return what ``moves`` found."""
    def read():
        with edges_path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)

    settled, open_words = moves(forms, read(), read_choices(root), own)
    if settled:
        known = {row["ID"] for row in forms}
        if missing := set(settled.values()) - known:
            raise ValueError(f"{TABLE} names sections that do not exist: {sorted(missing)}")
        new = edges_path.with_suffix(".new")
        with new.open("w", encoding="utf-8", newline="") as stream:
            writer = None
            for edge in read():
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(edge), lineterminator="\n")
                    writer.writeheader()
                if edge["Child_ID"] in settled and edge["Rank"] == "1" and edge["Kind"] in KINDS:
                    edge["Parent_ID"] = settled[edge["Child_ID"]]
                writer.writerow(edge)
        new.replace(edges_path)
    return settled, open_words
