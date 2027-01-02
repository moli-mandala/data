#!/usr/bin/env python3
"""Write the two link files of Sheth's articles added on 31 December 2026 from ``decisions.tsv``.

    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py            # compare
    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py --install  # write
    uv run python curation/etymology-lab/sheth-complex-cdial-20261231/build_links.py --claims   # test the table

One line of the table covers the senses of one headword that share a decision (see REVIEW.md).
``Etymon`` is Turner's number for the Prakrit rows of these senses, ``Equivalent_Etymon`` the one
for their Sanskrit equivalents; ``-`` means that the row was read and stays without a link, and a
question mark makes the link uncertain.

The permanent ID of a word stands in ``data/form-identities.csv``.  For a row that no rebuild of the
tables has seen yet it follows from the key and the row number, so the link files have to be written
again when the source gains or loses a row before the next rebuild.
"""

from __future__ import annotations

import argparse
import csv
import functools
import html
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import FIELDS, FORMS_SIDECAR_DIR, with_versions, write_file  # noqa: E402

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

DECISIONS = HERE / "decisions.tsv"
PRAKRIT, SANSKRIT = "20261231-sheth-complex", "20261231-sheth-complex-sanskrit"
CITED = re.compile(r"(?P<word>(?:Pk|Ap)\. (?P<form>\S+)(?: '.*?')?)(?: \((?P<place>note|text|\d\S*)\))?")


@functools.cache
def registered() -> dict[str, str]:
    """Entry key → permanent ID of the words of the dictionary that a rebuild has registered."""
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        return {row["Source_Key"]: row["Form_ID"] for row in csv.DictReader(handle)
                if row["Source_Key"].startswith("sheth1923:") and row["Status"] == "active"}


class Row:
    """One line of a source file: what a link needs of it."""

    def __init__(self, stem: str, number: int, line: list[str]):
        self.source, self.key, self.variant_of, self.parents = line[7], line[10], line[11], line[13]
        self.id = registered().get(self.key) or mint_id(fingerprint({}, self.key), f"{stem}-{number}", set())


def source_rows(stem: str) -> dict[str, Row]:
    with (ROOT / "data/other/forms" / f"{stem}.csv").open(encoding="utf-8", newline="") as handle:
        return {line[10]: Row(stem, number, line) for number, line in enumerate(csv.reader(handle))}


def decisions(path: Path = DECISIONS) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def headword(text: str) -> str:
    return f"Turner's {'reconstructed ' if text.startswith('*') else ''}headword"


def turner(cited: str) -> str:
    """The sentence about Turner's own Prakrit word, without its full stop."""
    match = CITED.fullmatch(cited)
    word, place = match["word"], match["place"]
    if place == "note":
        return f"Turner names {word} in his note on the entry"
    if place == "text":  # beside another word of the entry, so that the tables have no row for it
        return f"Turner names {word} in the text of the entry"
    return f"Turner cites {word} {f'in section {place} of the entry' if place else 'here'}"


def bracket(equivalent: str) -> str:
    """What Sheth's bracket says, for a link that does not rest on it."""
    if equivalent.startswith("दे"):
        return " Sheth marks the word as deśya."
    return f" Sheth's bracket has {equivalent}." if equivalent else ""


def prakrit_note(decision: dict[str, str]) -> str:
    basis, equivalent, cited = decision["Basis"], decision["Equivalent"], decision["Cited"]
    head = headword(decision["Headword"])
    reference = f"Sheth only refers to another article (“{decision['Meaning']}”)"
    if basis == "headword+word":
        note = f"Sheth's Sanskrit equivalent {equivalent} is {head}, and {turner(cited)}."
    elif basis == "headword":
        note = f"Sheth's Sanskrit equivalent {equivalent} is {head}; " + (
            f"{turner(cited)}, not this form." if cited else "Turner cites no such Prakrit word.")
    elif basis == "word":
        note = f"{turner(cited)}.{bracket(equivalent)}"
    elif basis == "form":
        note = f"Another form of a word of this entry: {turner(cited)}.{bracket(equivalent)}"
    elif basis == "root":
        parts = "prefix and root" if "+" in equivalent else "root"
        note = f"Sheth derives the verb from {equivalent}, the {parts} of {head}; " + (
            f"{turner(cited)}, not this form." if cited else "Turner cites no such Prakrit verb.")
    elif basis == "reading":
        note = f"Read by form and meaning; Turner cites no such Prakrit word.{bracket(equivalent)}"
    elif basis == "reference":
        note = f"{reference}; the link is that of the word there."
    elif basis == "reference+word":
        note = f"{reference}; {turner(cited)}."
    else:
        raise ValueError(f"{decision['Entry']}: unknown basis {basis!r}")
    return f"{note} {decision['Remark'][0].upper()}{decision['Remark'][1:]}." if decision["Remark"] else note


def sanskrit_note(decision: dict[str, str]) -> str:
    head = decision["Equivalent_Headword"].split(" '")[0]
    return {
        "headword": f"Sheth's Sanskrit equivalent is {headword(head)} {head}.",
        "printed": f"Turner prints Sheth's Sanskrit equivalent in the entry {head}.",
        "variant": f"Sheth's Sanskrit equivalent is another spelling or stem of {headword(head)} {head}.",
    }[decision["Equivalent_Basis"]]


def link(row: Row, etymon: str, note: str) -> dict[str, str]:
    number = etymon.rstrip("?")
    return {
        "Form_ID": row.id, "Etymon_ID": number, "Kind": "reflex", "Rank": "1",
        "Status": "uncertain" if etymon.endswith("?") else "accepted",
        "Source": f"{row.source.split(';')[0]};CDIAL[{number}]", "Notes": note, "Pos": "",
    }


def links(table: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """The rows of both link files, in the order of the source."""
    prakrit, sanskrit = source_rows(PRAKRIT), source_rows(SANSKRIT)
    out: dict[str, dict[str, dict[str, str]]] = {PRAKRIT: {}, SANSKRIT: {}}
    for decision in table:
        for sense in decision["Senses"].split(","):
            place = f"sheth1923:{decision['Entry']}:s{sense}"
            row = prakrit[f"{place}:v1"]
            # A second spelling hangs on the first, and a compound on its parts.  A link of its
            # own would take the place of that one.
            if decision["Etymon"] != "-" and not row.variant_of and not row.parents:
                assert row.key not in out[PRAKRIT], row.key
                out[PRAKRIT][row.key] = link(row, decision["Etymon"], prakrit_note(decision))
            if decision["Equivalent_Etymon"] not in ("", "-"):
                row = sanskrit[f"{place}:sanskrit"]
                assert row.key not in out[SANSKRIT], row.key
                out[SANSKRIT][row.key] = link(row, decision["Equivalent_Etymon"], sanskrit_note(decision))
    order = {PRAKRIT: prakrit, SANSKRIT: sanskrit}
    return {stem: with_versions([rows[key] for key in order[stem] if key in rows], installed(stem))
            for stem, rows in out.items()}


def installed(stem: str) -> list[dict[str, str]]:
    path = FORMS_SIDECAR_DIR / f"{stem}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [{field: row[field] for field in FIELDS} for row in csv.DictReader(handle)]


def claims(table: list[dict[str, str]]) -> list[str]:
    """What the table says about Turner's dictionary and is not so in the compiled tables."""
    heads: dict[str, dict[str, str]] = {}
    words: dict[str, tuple[str, str, str]] = {}
    with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Language_ID"] == "Indo-Aryan" and re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", row["ID"]):
                heads[row["ID"]] = row
            elif row["Language_ID"] in ("Pk", "Ap") and row["Source"].startswith("CDIAL"):
                words[row["ID"]] = (row["Language_ID"], row["Original"] or row["Form"], row["Gloss"])
    cited = defaultdict(set)
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["Rank"] == "1" and row["Child_ID"] in words:
                cited[row["Parent_ID"]].add(words[row["Child_ID"]])

    pages = "".join(pickle.loads((ROOT / "data/cdial/cdial.pickle").read_bytes()))
    parts = re.split(r"<number>(.*?)</number>", pages)
    printed = {number.strip(): plain(text) for number, text in zip(parts[1::2], parts[2::2])}

    def quoted(gloss: str) -> str:
        return f" '{plain(gloss)}'" if gloss else ""

    def shown(entry: str) -> str:
        return (heads[entry]["Original"] or heads[entry]["Form"]) + quoted(heads[entry]["Gloss"])

    wrong = []
    for decision in table:
        name = f"{decision['Entry']} {decision['Word']}"
        for number, text in (("Etymon", "Headword"), ("Equivalent_Etymon", "Equivalent_Headword")):
            entry = decision[number].rstrip("?")
            if entry in ("", "-"):
                continue
            if entry not in heads or heads[entry]["Redirect"]:
                wrong.append(f"{name}: {entry} is no entry")
            elif shown(entry) != decision[text]:
                wrong.append(f"{name}: {entry} is {shown(entry)}, not {decision[text]}")
        if decision["Cited"]:
            match, entry = CITED.fullmatch(decision["Cited"]), decision["Etymon"].rstrip("?")
            if match["place"] == "note":
                text = plain(heads[entry.split("-")[0]]["Etymology"])
                if match["form"] not in text:
                    wrong.append(f"{name}: {match['form']} is not in the note to {entry}")
            elif match["place"] == "text":
                if match["form"] not in printed[entry.split("-")[0]]:
                    wrong.append(f"{name}: {match['form']} is not in the text of {entry}")
            elif not any(
                match["word"] == f"{language}. {form}" + quoted(gloss)
                for language, form, gloss in cited[match["place"] or entry]
            ):
                wrong.append(f"{name}: {match['word']} is not in {match['place'] or entry}")
    return wrong


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--install", action="store_true", help="write the two link files")
    parser.add_argument("--claims", action="store_true", help="compare the table with cldf/ and stop")
    options = parser.parse_args()
    table = decisions()
    if options.claims:
        wrong = claims(table)
        print("\n".join(wrong + [f"{len(table)} lines read, {len(wrong)} claims wrong"]))
        sys.exit(bool(wrong))
    built = links(table)
    for stem, rows in built.items():
        print(f"{stem}: {len(rows)} links to {len({row['Etymon_ID'] for row in rows})} entries,",
              ", ".join(f"{count} {status}" for status, count in Counter(r["Status"] for r in rows).items()))
        if options.install:
            write_file(FORMS_SIDECAR_DIR / f"{stem}.csv", rows)
        elif installed(stem) != rows:
            sys.exit(f"{stem}.csv is not what decisions.tsv gives; run with --install")


if __name__ == "__main__":
    main()
