#!/usr/bin/env python3
"""Install the words of Thalho 2018, a dictionary of Gadap near Karachi. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/thalho_gadap_2018/import_source.py --install

The tables are those of the five other books in ../sindhi_books_2027/sindhi_books.py. In loans.csv the source words are
also Balochi words of this book and the Persian ones that other dictionaries name.
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

import sindhi_books as books  # noqa: E402
from sindh_sources import ROOT  # noqa: E402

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


def main() -> list[list[str]]:
    cited = works()
    return books.install(__doc__, HERE, stem="20270102-thalho-gadap", source="thalho2018", author="Thalho",
                         varieties=VARIETIES, scan="https://archive.org/details/san_0156", seed=2018,
                         link_source=lambda item: link_source(item, cited))


if __name__ == "__main__":
    main()
