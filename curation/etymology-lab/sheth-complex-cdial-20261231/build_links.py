#!/usr/bin/env python3
"""Write the four link files of Sheth's Prakrit dictionary from its two tables of decisions.

    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py            # compare
    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py --install  # write
    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py --claims   # test the tables

The dictionary came in in two parts, and each has a table, ``decisions-20260914.tsv`` and
``decisions-20261231.tsv``.  One line covers the senses of one headword that share a decision (see
REVIEW.md).  ``Etymon`` is Turner's number for the Prakrit rows of these senses, ``Equivalent_Etymon`` the
one for their Sanskrit equivalents; ``-`` means that the row was read and stays without a link, and a
question mark makes the link uncertain.  A word that Turner lacks and that came from Dravidian has the
number of the Dravidian Etymological Dictionary (DEDR) with a d, such as d4307, and its link is a loan.

The permanent ID of a word stands in ``data/form-identities.csv``.  For a row that no rebuild of the
tables has seen yet it follows from the key and the row number, so the link files have to be written
again when a source gains or loses a row before the next rebuild.
"""

from __future__ import annotations

import argparse
import csv
import functools
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from claims import CITED, Turner, letters, wrong  # noqa: E402
from etymology_assignments import FIELDS, FORMS_SIDECAR_DIR, write_file  # noqa: E402

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

PARTS = ("20260914-sheth", "20261231-sheth-complex")
# A link names the version of Claude that worked it out, except where Turner or the DEDR has the word there
VERSION = "claude-opus-5-6"
TURNER_HAS = {"headword+word", "word", "reference+word"}
TURNER_HAS_EQUIVALENT = {"headword", "printed", "note", "reference"}
# September's notes end so
SEPTEMBER = "Sheth Sanskrit-equivalent pass 2026-09-21."


@functools.cache
def registered() -> dict[str, str]:
    """Entry key → permanent ID of the words of the dictionary that a rebuild has registered."""
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        return {row["Source_Key"]: row["Form_ID"] for row in csv.DictReader(handle)
                if row["Source_Key"].startswith("sheth1923:") and row["Status"] == "active"}


class Row:
    """One line of a source file: what a link needs of it."""

    def __init__(self, stem: str, number: int, line: list[str]):
        self.form, self.gloss, self.native, self.source, self.bracket = line[2], line[3], line[4], line[7], line[9]
        self.key, self.variant_of, self.parents, self.tags = line[10], line[11], line[13], line[14].split()
        self.id = registered().get(self.key) or mint_id(fingerprint({}, self.key), f"{stem}-{number}", set())


@functools.cache
def source_rows(stem: str) -> dict[str, Row]:
    with (ROOT / "data/other/forms" / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
        return {line[10]: Row(stem, number, line) for number, line in enumerate(csv.reader(handle))}


def sanskrit(part: str) -> str:
    return f"{part}-sanskrit"


def decisions(part: str) -> list[dict[str, str]]:
    with (HERE / f"decisions-{part[:8]}.tsv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def places(decision: dict[str, str]) -> list[str]:
    """The keys of the senses, without the spelling (v1) or the language (sanskrit) at the end."""
    return [f"sheth1923:{decision['Entry']}:s{sense}" for sense in decision["Senses"].split(",")]


def headword(text: str) -> str:
    return f"Turner's {'reconstructed ' if text.startswith('*') else ''}headword"


def turner(cited: str, etymon: str) -> str:
    """The sentence about Turner's own Prakrit word, without its full stop."""
    if not cited:
        return ""
    match = CITED.fullmatch(cited)
    word, place = match["word"], match["place"]
    if place == "note":
        return f"Turner names {word} in his note on the entry"
    if place == "text":  # beside another word of the entry, so that the tables have no row for it
        return f"Turner names {word} in the text of the entry"
    if place and place.split("-")[0] != etymon.rstrip("?").split("-")[0]:  # a number of the Addenda
        return f"Turner cites {word} under {place}"
    return f"Turner cites {word} {f'in section {place} of the entry' if place else 'here'}"


def bracket(equivalent: str) -> str:
    """What Sheth's bracket says, for a link that does not rest on it."""
    if equivalent.startswith("दे"):
        return " Sheth marks the word as deśya."
    return f" Sheth's bracket has {equivalent}." if equivalent else ""


def with_remark(note: str, remark: str) -> str:
    return f"{note} {remark[0].upper()}{remark[1:]}." if remark else note


def prakrit_note(decision: dict[str, str]) -> str:
    basis, equivalent, cited = decision["Basis"], decision["Equivalent"], decision["Cited"]
    if decision["Etymon"].startswith("d"):
        entry = f"this entry, such as {decision['Headword']}"
        note = {
            "word": f"The DEDR compares {cited} with the words of {entry}.",
            "form": f"The DEDR compares another form of the word, {cited}, with those of {entry}.",
            "reading": f"Read by form and meaning, like the words of {entry}; the DEDR compares no such Prakrit word.",
        }[basis] + bracket(equivalent)
        return with_remark(note, decision["Remark"])
    head, cites = headword(decision["Headword"]), turner(cited, decision["Etymon"])
    other_form = f"{cites}, not this form." if cited else "Turner cites no such Prakrit word."
    compound = ":sub:" in decision["Entry"]
    reference = f"Sheth only refers to another {'word' if compound else 'article'} (“{decision['Meaning']}”)"
    if basis == "headword+word":
        note = f"Sheth's Sanskrit equivalent {equivalent} is {head}, and {cites}."
    elif basis == "headword":
        note = f"Sheth's Sanskrit equivalent {equivalent} is {head}; {other_form}"
    elif basis == "equivalent":
        note = {
            "headword": f"Sheth's Sanskrit equivalent {equivalent} is Turner's headword in section "
                        f"{decision['Equivalent_Etymon']} of the entry",
            "printed": f"Turner prints Sheth's Sanskrit equivalent {equivalent} in the entry",
            "note": f"Turner names Sheth's Sanskrit equivalent {equivalent} in his note on the entry",
            "reference": f"Turner refers from Sheth's Sanskrit equivalent {equivalent} to the entry",
            "variant": f"Sheth's Sanskrit equivalent {equivalent} is another spelling or stem of {head}",
        }[decision["Equivalent_Basis"]] + f"; {other_form}"
    elif basis == "compound":
        name = decision["Headword"].split(" '")[0]
        note = f"{head} {name} is the Sanskrit of this compound (Sheth's bracket: {equivalent}); {other_form}"
    elif basis == "word":
        note = f"{cites}.{bracket(equivalent)}"
    elif basis == "form":
        note = f"Another form of a word of this entry: {cites}.{bracket(equivalent)}"
    elif basis == "root":
        parts = "prefix and root" if "+" in equivalent else "root"
        note = f"Sheth derives the verb from {equivalent}, the {parts} of {head}; " + (
            other_form if cited else "Turner cites no such Prakrit verb.")
    elif basis == "reading":
        note = f"Read by form and meaning; Turner cites no such Prakrit word.{bracket(equivalent)}"
    elif basis == "reference":
        note = f"{reference}; the link is that of the word there."
    elif basis == "reference+word":
        note = f"{reference}; {cites}."
    else:
        raise ValueError(f"{decision['Entry']}: unknown basis {basis!r}")
    return with_remark(note, decision["Remark"])


def sanskrit_note(decision: dict[str, str]) -> str:
    if decision["Equivalent_Etymon"].startswith("d"):
        return ("The DEDR compares Sheth's Sanskrit equivalent with the words of this entry, such as "
                f"{decision['Equivalent_Headword']}.")
    head = decision["Equivalent_Headword"].split(" '")[0]
    return {
        "headword": f"Sheth's Sanskrit equivalent is {headword(head)} {head}.",
        "printed": f"Turner prints Sheth's Sanskrit equivalent in the entry {head}.",
        "note": f"Turner names Sheth's Sanskrit equivalent in his note on the entry {head}.",
        "reference": f"Turner refers from Sheth's Sanskrit equivalent to the entry {head}.",
        "variant": f"Sheth's Sanskrit equivalent is another spelling or stem of {headword(head)} {head}.",
        "form": f"Sheth's Sanskrit equivalent is formed from a word of the entry {head}.",
    }[decision["Equivalent_Basis"]]


def link(row: Row, etymon: str, note: str, named_there: bool, old: dict[str, str] | None) -> dict[str, str]:
    """A line of a link file.  A link that is there already keeps its source, and September's also its note."""
    number, status = etymon.rstrip("?"), "uncertain" if etymon.endswith("?") else "accepted"
    dravidian = number.startswith("d")
    source = [row.source.split(";")[0], f"dedr[entry {number[1:]}]" if dravidian else f"CDIAL[{number}]"]
    source += [] if named_there else [VERSION]
    if old and (old["Etymon_ID"], old["Status"]) == (number, status):
        if old["Notes"].endswith(SEPTEMBER):
            return old
        source = [old["Source"]]
    return {"Form_ID": row.id, "Etymon_ID": number, "Kind": "borrowed" if dravidian else "reflex", "Rank": "1", "Status": status,
            "Source": ";".join(source), "Notes": note, "Pos": ""}


def links(part: str) -> dict[str, list[dict[str, str]]]:
    """The lines of both link files of one part, in the order of the source."""
    prakrit, equivalents = source_rows(part), source_rows(sanskrit(part))
    old = {line["Form_ID"]: line for stem in (part, sanskrit(part)) for line in installed(stem)}
    out: dict[str, dict[str, str]] = {}
    for decision in decisions(part):
        for place in places(decision):
            row = prakrit[f"{place}:v1"]
            # A second spelling has no line in the tables: a link of its own would take the place of the
            # one to the first.  A compound keeps the one to its first word beside a link to Turner.
            if decision["Etymon"] != "-":
                assert row.key not in out, row.key
                out[row.key] = link(row, decision["Etymon"], prakrit_note(decision),
                                    decision["Basis"] in TURNER_HAS, old.get(row.id))
            if decision["Equivalent_Etymon"] not in ("", "-"):
                row = equivalents[f"{place}:sanskrit"]
                assert row.key not in out, row.key
                out[row.key] = link(row, decision["Equivalent_Etymon"], sanskrit_note(decision),
                                    decision["Equivalent_Basis"] in TURNER_HAS_EQUIVALENT, old.get(row.id))
    return {stem: [out[key] for key in rows if key in out]
            for stem, rows in ((part, prakrit), (sanskrit(part), equivalents))}


def installed(stem: str) -> list[dict[str, str]]:
    path = FORMS_SIDECAR_DIR / f"{stem}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [{field: row[field] for field in FIELDS} for row in csv.DictReader(handle)]


def claims(part: str, book: Turner) -> list[str]:
    """What the table of this part says about Turner's dictionary and is not so there."""
    prakrit, equivalents = source_rows(part), source_rows(sanskrit(part))
    found = []
    for decision in decisions(part):
        rows = [prakrit[f"{place}:v1"] for place in places(decision)]
        # An article that only refers to another one does not say whether its word is a verb
        verb = True if "verb" in rows[0].tags else False if rows[0].tags and any(row.gloss for row in rows) else None
        # For a compound this is the Sanskrit of its first word; its own bracket has the rest
        first = rows[0].parents.removesuffix(":v1") if ":sub:" in decision["Entry"] else places(decision)[0]
        equivalent = equivalents.get(f"{first}:sanskrit")
        spelling = letters(equivalent.form).strip("°") if equivalent else ""
        found += [f"{decision['Entry']} {decision['Word']}: {text}" for text in wrong(decision, verb, spelling, book)]
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--install", action="store_true", help="write the four link files")
    parser.add_argument("--claims", action="store_true", help="compare the tables with cldf/ and Turner's text")
    options = parser.parse_args()
    if options.claims:
        book = Turner()
        found = {part: claims(part, book) for part in PARTS}
        for part, texts in found.items():
            print("\n".join(texts + [f"{part}: {len(decisions(part))} lines read, {len(texts)} statements wrong"]))
        sys.exit(any(found.values()))
    for part in PARTS:
        for stem, rows in links(part).items():
            print(f"{stem}: {len(rows)} links to {len({row['Etymon_ID'] for row in rows})} entries,",
                  ", ".join(f"{count} {status}" for status, count in Counter(r["Status"] for r in rows).items()))
            if options.install:
                write_file(FORMS_SIDECAR_DIR / f"{stem}.csv", rows)
            elif installed(stem) != rows:
                sys.exit(f"{stem}.csv is not what decisions-{part[:8]}.tsv gives; run with --install")


if __name__ == "__main__":
    main()
