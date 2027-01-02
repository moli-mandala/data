"""The importer of six books in Sindhi: on Jatki, on the speech of Sibi, on Lari and Kachchhi, on Sindhi in Balochistan,
on the words of Sindh's coast, and on those of Gadap near Karachi.

Each package beside this folder has ``words.tsv``, one line for a word of one language with all its
dialects, and two tables of origins; its ``import_source.py`` names the book and its dialects. ``links.csv``
can name only entries of Jambu, so ``loans.csv`` has the loans whose source word is a word of some source,
such as Steingass's Persian ones: its key stands in Source_Word.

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

from sindh_sources import FORMS, ROOT, arguments, finish, row, sha256, tabbed, table  # noqa: E402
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


def works() -> dict[str, str]:
    """The published works behind the entries that are not Turner's, such as the Proto-Iranian ones."""
    found = {}
    for path in sorted((ROOT / "data/other/params").glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line in csv.reader(stream):
                # A row that cites wiktionary-piir[…] would count as a row of the Wiktionary importer, and IEW stands
                # among Turner's abbreviations but not in cldf/sources.bib.
                found[line[0]] = ";".join(
                    work for work in line[4].split(";") if not re.match(r"(wiktionary-piir|IEW)\[", work))
    return found


def install(text: str, here: Path, *, stem: str, source: str, author: str, varieties: dict, scan: str, seed: int,
            link_source=link_source, prepare=prepare) -> list[list[str]]:
    args = arguments(text)
    rows, audit = prepare(here, source, author, varieties)
    words, loans = {item[10]: item for item in rows}, table(here / "loans.csv")
    for loan in loans:
        item, lender = words[loan["Entry_Key"]], loan["Borrowed_From"]
        item[9] = "; ".join(filter(None, [item[9], loan["Why_Borrowed"]]))
        item[14] = f"{item[14]} loanword loan:{lender.removesuffix('?')}".lstrip() + " uncertain" * lender.endswith("?")
    inputs = {"scan": scan, **{name: sha256(here / name) for name in ("words.tsv", "links.csv", "loans.csv")}}
    summary = finish(stem, here, stem.split("-", 1)[1], rows, audit, seed=seed, inputs=inputs, install=args.install)
    for loan in loans:  # only now, because finish() knows no keys of other sources
        item = words[loan["Entry_Key"]]
        if item[1] or any(item[11:14]):
            raise ValueError(f"loans.csv: a second origin: {loan}")
        item[12] = loan["Source_Word"]
    rows = [[*item, link_source(item)] for item in rows]
    if args.install:  # once more, with the source words and the 16th column
        with (FORMS / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print({key: value for key, value in summary.items() if key != "inputs"}, "loans from words of a source:", len(loans))
    return rows
