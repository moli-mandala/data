"""File the words of other dictionaries under the section of Turner's entry that has them.

Turner divides many entries into numbered sections with an ancestor each: 9297 is *būṭa, 9297-2 is
*būṭṭa. Most works are linked to the number of the entry alone, so that Hindi būṭā of another dictionary
would hang on *būṭa while Turner's own Hindi būṭā stands under *būṭṭa. Where Turner prints the same word
of the same language in one section and not under the main number, every such word goes to that section.

The rule reads the finished links, so it follows Turner's words wherever unify_cldf.py files them, also
in a section that infer_extensions.py has found. A link that names a section stays as it is, and so does
an origin that Jambu gives the word itself (data/cognate-sets).

A loan from Sanskrit stays with the Sanskrit word. McGregor takes Hindi kapāl for a loan, so it comes from
kapāla 2744, while Turner has kapāl as an inherited word under *kappāla 2744-4. Such a loan leaves an
attested headword only for another attested form, or where Turner takes the word for a loan too.

data/cdial/section-choices.csv goes before the rule. It has the words for which all this would be wrong, mostly
because another word is spelled the same way, those that Turner prints in two sections, and those that he does not
print at all, but that only the form of one section gives by the sound laws: Old Hindi bedhi 'pierced' belongs to
*vēddhati 11739-2. Section is the place of the word, or empty where it stays under the main number. The table also
has words of Turner's own to which his text gives no number, such as Hindi tamolī 'betel seller' in 5777 tāmbūlika
"and *tāmbōlika in Pk. and NIA." A link that the table moves names who decided it (By) as its last source.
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
OLD_LANGUAGES = {"loan:Sanskrit", "loan:Pali", "loan:Prakrit"}


def read_choices(root=ROOT):
    """(entry, language, word) -> (section, or "" for the main number, who decided it)."""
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
            choices[key] = row["Section"], row["By"]
    return choices


def places(forms, edges):
    """Read the links once. Return where Turner has each word, and the words of others and his own linked to a whole entry.

    The first is ``{(entry, language, word): {number of the entry or of a section: kind of link}}``, the second
    ``{form ID: ((entry, language, word), whether it is a loan from an old language)}``, the third
    ``{form ID: (entry, language, word)}``.
    """
    words = {row["ID"]: row for row in forms}
    turner, linked, his, named = defaultdict(dict), {}, {}, set()
    for edge in edges:
        place = PLACE.fullmatch(edge["Parent_ID"]) if edge["Kind"] in KINDS else None
        word = words.get(edge["Child_ID"]) if place else None
        if word is None:
            continue
        key = (place[1], word["Language_ID"], word["Form"].strip().strip("-°"))
        if word["Source"].startswith("CDIAL"):
            if edge["Rank"] == "1":  # not where he would allow it as a second possibility
                turner[key][edge["Parent_ID"]] = edge["Kind"]
                if not place[2]:
                    his[word["ID"]] = key
        elif place[2]:
            named.add((word["ID"], place[1]))
        elif edge["Rank"] == "1":
            lenders = {tag for tag in word.get("Tags", "").split() if tag.startswith("loan:")}
            linked[word["ID"]] = key, edge["Kind"] == "borrowed" and (not lenders or bool(lenders & OLD_LANGUAGES))
    return turner, {word: (key, loan) for word, (key, loan) in linked.items() if (word, key[0]) not in named}, his


def moves(forms, edges, choices, own=frozenset()):
    """Return ``{form ID: (section, who decided it)}`` for the words that go to a section, and those that could go to two.

    ``own`` are the words whose origin Jambu gives itself. Nobody is named where Turner's text decides."""
    turner, linked, his = places(forms, edges)
    attested = {row["ID"] for row in forms if PLACE.fullmatch(row["ID"]) and not row["Form"].startswith("*")}
    settled = {word: choices[key] for word, key in his.items() if choices.get(key, ("",))[0] and word not in own}
    open_words = {}
    for word, (key, loan) in linked.items():
        if word in own:
            continue
        if key in choices:
            if choices[key][0]:
                settled[word] = choices[key]
            continue
        sections = turner.get(key, {})
        if key[0] in sections:
            continue
        if loan and key[0] in attested:
            sections = {place for place, kind in sections.items() if place in attested or kind == "borrowed"}
        if len(sections) > 1:
            open_words[word] = sorted(sections)
        elif sections:
            settled[word] = min(sections), ""
    return settled, open_words


def credited(source, word, entry, by):
    """The sources of a link that somebody moved: what it names itself or else the word, Turner's entry, and last who did it."""
    works = [work for work in (source or word).split(";") if work not in ("", "CDIAL", by)]
    return ";".join([*works, *([] if any(work.startswith("CDIAL[") for work in works) else [f"CDIAL[{entry}]"]), by])


def apply_to_build(forms, edges_path, own=frozenset(), root=ROOT):
    """Pipeline hook after the curated links: rewrite the table of links, and return what ``moves`` found."""
    def read():
        with edges_path.open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)

    settled, open_words = moves(forms, read(), read_choices(root), own)
    if settled:
        words = {row["ID"]: row["Source"] for row in forms}
        if missing := {section for section, _ in settled.values()} - words.keys():
            raise ValueError(f"{TABLE} names sections that do not exist: {sorted(missing)}")
        new = edges_path.with_suffix(".new")
        with new.open("w", encoding="utf-8", newline="") as stream:
            writer = None
            for edge in read():
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(edge), lineterminator="\n")
                    writer.writeheader()
                if edge["Child_ID"] in settled and edge["Rank"] == "1" and edge["Kind"] in KINDS:
                    section, by = settled[edge["Child_ID"]]
                    if by:
                        edge["Source"] = credited(edge["Source"], words[edge["Child_ID"]], edge["Parent_ID"], by)
                    edge["Parent_ID"] = section
                writer.writerow(edge)
        new.replace(edges_path)
    return settled, open_words
