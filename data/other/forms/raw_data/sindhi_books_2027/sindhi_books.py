"""The importer of five books in Sindhi: on Jatki, on the speech of Sibi, on Lari and Kachchhi, on Sindhi in Balochistan,
and on the words of Sindh's coast.

Each package beside this folder has ``words.tsv``, one line for a word of one language with all its
dialects, and ``links.csv`` with the origins; its ``import_source.py`` names the book and its dialects.

Number, Page    place in the book; the number is the key of the word
Variety         the dialects that have the word, separated by commas
Printed         the word in Sindhi letters; a second spelling of the book stands after a comma
Reading, Gloss  the word in Latin letters and its meaning in English
Tags            grammar, in Jambu's tags
Standard        the standard Sindhi word that the book sets beside it
Sindhi          the meaning as the book gives it, in Sindhi
Lemma           number of the word of which this is a form
Base            number of the word from which this one is made
Note, Origin    remarks; Origin is about the etymology
Not_Installed   why the word is left out

The books give no origins. The installed rows have a 16th column, Link_Source, that says who stands behind a link.
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RAW.parents[3]), str(RAW / "sindh_batch_2026")]

from sindh_sources import FORMS, arguments, finish, row, sha256, tabbed  # noqa: E402
from dialects import dialect_tag  # noqa: E402


def dialect(language: str, place: str, name: str) -> tuple[str, str]:
    """A language with one of its dialects, as ``cldf/dialects.csv`` names it."""
    return language, dialect_tag(language, place, name)


LARI = dialect("S", "la", "Lari")
UTRADI = dialect("S", "mewaram1910-upper-sind", "Upper Sind")  # Utrādī is "of the north"; Mewaram's words of Upper Sind
CLAUDE = "claude-opus-5-6"  # the version that worked out the links of these books, as cldf/sources.bib names it


def citation(source: str, pages: str) -> str:
    return f"{source}[{'pp.' if set(pages) & set(',-') else 'p.'} {pages.replace('-', '–')}]"


def prepare(here: Path, source: str, author: str, varieties: dict) -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    for line in tabbed(here / "words.tsv"):
        key = f"{source}:{line['Number']}"
        record = {"record": key, "raw": " | ".join(filter(None, (
            line["Variety"], line["Printed"], line["Reading"], line["Standard"], line["Sindhi"])))}
        if line["Not_Installed"]:
            audit.append({**record, "status": f"not installed: {line['Not_Installed']}"})
            continue
        spoken = [varieties[name] for name in line["Variety"].split(", ")]
        (language,) = {language for language, _ in spoken}
        notes = [line["Note"], line["Standard"] and f"Standard Sindhi: {line['Standard']}.",
                 line["Sindhi"] and f"{author}’s Sindhi gloss: {line['Sindhi']}."]
        rows.append(row(
            language, line["Reading"], line["Gloss"], citation(source, line["Page"]), key,
            native=line["Printed"].split(", ")[0], notes=" ".join(filter(None, notes)), etymology=line["Origin"],
            variant_of=line["Lemma"] and f"{source}:{line['Lemma']}",
            parents=[f"{source}:{number}" for number in line["Base"].split(", ") if number],
            tags=[*line["Tags"].split(), *(tag for _, tag in spoken)]))
        audit.append({**record, "status": "ingested", "keys": [key]})
    return rows, audit


def link_source(item: list[str]) -> str:
    """Who stands behind the links of a row, in the form that data/other/forms/README.md describes.

    The book itself sets a second form beside a word, whose number ends in ``:2``. That another word is a form of it
    shows in the book, and that it goes back to an entry shows in Turner, but Claude found it. Nothing else supports
    the other links.
    """
    _, entry, *_, source, _, _, key, variant_of, lender, parents, _ = item
    number = re.fullmatch(r"(?:id:)?(\d+[a-z]?)(?:-\d+[a-z]?)?", entry or lender)
    if variant_of:
        return source if key.endswith(":2") else f"{source};{CLAUDE}"
    if number:
        return f"CDIAL[{number[1]}];{CLAUDE}"
    return CLAUDE if entry or lender or parents else ""


def install(text: str, here: Path, *, stem: str, source: str, author: str, varieties: dict, scan: str, seed: int) -> None:
    args = arguments(text)
    rows, audit = prepare(here, source, author, varieties)
    inputs = {"scan": scan, "words.tsv": sha256(here / "words.tsv"), "links.csv": sha256(here / "links.csv")}
    summary = finish(stem, here, stem.split("-", 1)[1], rows, audit, seed=seed, inputs=inputs, install=args.install)
    if args.install:  # once more, with the 16th column
        with (FORMS / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows([*item, link_source(item)] for item in rows)
    print({key: value for key, value in summary.items() if key != "inputs"})
