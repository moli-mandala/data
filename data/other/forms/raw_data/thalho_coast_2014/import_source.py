#!/usr/bin/env python3
"""Install the words of Thalho 2014, on the speech of Sindh's coast. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/thalho_coast_2014/import_source.py --install
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

from sindhi_books import LARI, dialect, install  # noqa: E402

VARIETIES = {
    "Coast": dialect("S", "thalho-s-coast", "Coast of Sindh"),
    "Rehri": dialect("S", "thalho-s-rehri", "Rehri"),
    "Ibrahim Hyderi": dialect("S", "thalho-s-ibrahim-hyderi", "Ibrahim Hyderi"),
    "Kalmati": dialect("S", "thalho-s-kalmati", "Kalmati Baloch"),
    "Lari": LARI,
    "Jats": dialect("jatki_sindh", "thalho-jatki-coast", "Coast of Sindh"),
    "Kachchhi": dialect("kcch", "thalho-kcch-ibrahim-hyderi", "Ibrahim Hyderi"),
}


def main() -> list[list[str]]:
    return install(__doc__, HERE, stem="20270101-thalho-coast", source="thalho2014", author="Thalho",
                   varieties=VARIETIES, scan="https://archive.org/details/san2020-143", seed=2014)


if __name__ == "__main__":
    main()
