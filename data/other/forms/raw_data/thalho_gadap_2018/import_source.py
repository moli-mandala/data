#!/usr/bin/env python3
"""Install the words of Thalho 2018, a dictionary of Gadap near Karachi. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/thalho_gadap_2018/import_source.py --install

The tables are those of the five books in ../sindhi_books_2027/sindhi_books.py. One is new: links.csv can name only
entries of Jambu, so loans.csv has the loans whose source word is a word of some source, such as the Balochi words of
this book or the Persian ones that Sen's Bengali dictionary names.
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

import sindhi_books as books  # noqa: E402
from sindh_sources import FORMS, ROOT, arguments, finish, sha256, table  # noqa: E402

STEM, SOURCE, SEED = "20270102-thalho-gadap", "thalho2018", 2018
CALLED_BALOCHI = "The book calls it a Balochi word"  # the one kind of origin that the book itself gives
VARIETIES = {
    "Gadap": books.dialect("S", "thalho-s-gadap", "Gadap"),
    "Jokhia": books.dialect("S", "thalho-s-jokhia", "Jokhia"),
    "Khaskheli": books.dialect("S", "thalho-s-khaskheli", "Khaskheli"),
    "Kohistani": books.dialect("S", "baloch-s-kohistan", "Kohistan (Sindh)"),
    "Lari": books.LARI,
    "Lasi": ("lasi", ""),
    "Jadgali": books.dialect("Zadj", "thalho-zadj-gadap", "Jadgali of Gadap"),
    "Wadhela Baloch": books.dialect("Zadj", "thalho-zadj-wadhela", "Wadhela Baloch"),
    "Balochi": books.dialect("Bal", "thalho-bal-gadap", "Gadap"),
    "Balochi of Kech": books.dialect("Bal", "thalho-bal-kech", "Kech"),
}


def works() -> dict[str, str]:
    """The published works behind the entries that are not Turner's, such as the Proto-Iranian ones."""
    found = {}
    for path in sorted((ROOT / "data/other/params").glob("*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line in csv.reader(stream):
                # A row that cites wiktionary-piir[…] would count as a row of the Wiktionary importer.
                found[line[0]] = ";".join(work for work in line[4].split(";") if "wiktionary-piir[" not in work)
    return found


def link_source(item: list[str], cited: dict[str, str]) -> str:
    """Who stands behind the links of a row, in the form that data/other/forms/README.md describes."""
    if item[9].endswith(CALLED_BALOCHI):
        return item[7]
    if cited.get(item[1]):
        return f"{cited[item[1]]};{books.CLAUDE}"
    if item[11] and item[10].count(":") == 1:  # a form of another word of the book; a second form that the book names ends in :2
        return f"{item[7]};{books.CLAUDE}"
    return books.link_source(item)


def main(finish=finish) -> list[list[str]]:
    args = arguments(__doc__)
    rows, audit = books.prepare(HERE, SOURCE, "Thalho", VARIETIES)
    words = {item[10]: item for item in rows}
    loans = table(HERE / "loans.csv")
    for loan in loans:
        item, lender = words[loan["Entry_Key"]], loan["Borrowed_From"]
        item[9] = "; ".join(filter(None, [item[9], loan["Why_Borrowed"]]))
        item[14] += f" loanword loan:{lender.removesuffix('?')}" + " uncertain" * lender.endswith("?")
    inputs = {"scan": "https://archive.org/details/san_0156",
              **{name: sha256(HERE / name) for name in ("words.tsv", "links.csv", "loans.csv")}}
    summary = finish(STEM, HERE, "thalho-gadap", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    for loan in loans:
        item = words[loan["Entry_Key"]]
        if item[1] or item[11] or item[12] or item[13]:
            raise ValueError(f"loans.csv: a second origin: {loan}")
        item[12] = loan["Source_Word"]
    cited = works()
    rows = [[*item, link_source(item, cited)] for item in rows]
    if args.install:
        with (FORMS / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
    print({key: value for key, value in summary.items() if key != "inputs"}, "loans from words of a source:", len(loans))
    return rows


if __name__ == "__main__":
    main()
