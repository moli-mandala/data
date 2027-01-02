#!/usr/bin/env python3
"""Install the words of Brohi 2012, on Sindhi in Balochistan and eleven of its dialects. README.md explains the reading.

    python3 data/other/forms/raw_data/brohi_balochistan_2012/import_source.py --install
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

from sindhi_books import LARI, UTRADI, dialect, install  # noqa: E402

VARIETIES = {
    "Standard Sindhi": ("S", ""),
    "Utradi": UTRADI,
    "Machki": dialect("S", "brohi-s-machki", "Machki"),
    "Jaghdali": dialect("S", "brohi-s-jaghdali", "Jaghdali"),
    "Firaki": dialect("S", "brohi-s-firaki", "Firaki"),
    "Lari": LARI,
    "Kohistani": dialect("S", "baloch-s-kohistan", "Kohistan (Sindh)"),
    "Khetrani": ("khet", ""),
    "Lasi": ("lasi", ""),
    "Jadgali of Makran": dialect("Zadj", "brohi-zadj-makran", "Jadgali of Makran"),
    "Kachchhi": ("kcch", ""),
    "Thari": dialect("thar", "brohi-thar-thari", "Thari"),
}


def main() -> list[list[str]]:
    return install(__doc__, HERE, stem="20270101-brohi-balochistan", source="brohi2012balochistan",
                   author="Brohi", varieties=VARIETIES, scan="https://library.sindhila.org/book/57", seed=2012)


if __name__ == "__main__":
    main()
