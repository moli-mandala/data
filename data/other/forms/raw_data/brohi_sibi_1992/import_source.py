#!/usr/bin/env python3
"""Install the words of Brohi 1992, on the Sindhi of Sibi and its neighbours. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/brohi_sibi_1992/import_source.py --install
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

from sindhi_books import LARI, UTRADI, dialect, install, link_source  # noqa: E402

CALLED = "as Brohi says"  # the book itself calls some words Brahui, Balochi, Pashto or Siraiki

VARIETIES = {
    "Standard Sindhi": ("S", ""),
    "Jaghdali": dialect("S", "brohi-s-jaghdali", "Jaghdali"),
    "Firaki": dialect("S", "brohi-s-firaki", "Firaki"),
    "Machki": dialect("S", "brohi-s-machki", "Machki"),
    "Utradi": UTRADI,
    "Lari": LARI,
    "Kohistani": dialect("S", "baloch-s-kohistan", "Kohistan (Sindh)"),
    "Khetrani": ("khet", ""),
    "Hasniki": dialect("khet", "brohi-khet-hasniki", "Hasniki"),
    "Kachchhi": ("kcch", ""),
    "Lasi": ("lasi", ""),
    "Jadgali of Makran": dialect("Zadj", "brohi-zadj-makran", "Jadgali of Makran"),
    "Dhatki": ("thar", ""),
    "Thari": dialect("thar", "brohi-thar-thari", "Thari"),
    "Mahrano": dialect("thar", "brohi-thar-mahrano", "Mahrano"),
    "Parkar": dialect("thar", "brohi-thar-parkar", "Parkar"),
    "Samroti": dialect("thar", "brohi-thar-samroti", "Samroti"),
    "Memoni": ("memoni", ""),
}


def credit(item: list[str]) -> str:
    """Who stands behind the links of a row: where the book names the lender, Claude only found the word of that language."""
    named = link_source(item)
    return f"{item[7]};{named}" if item[12] and CALLED in item[9] else named


def main() -> list[list[str]]:
    return install(__doc__, HERE, stem="20270101-brohi-sibi", source="brohi1992sibi", author="Brohi",
                   varieties=VARIETIES, scan="https://sindhilanguagelibrary.com/books/info/203?lang=sd",
                   seed=1992, link_source=credit)


if __name__ == "__main__":
    main()
