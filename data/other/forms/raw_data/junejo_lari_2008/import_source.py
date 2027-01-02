#!/usr/bin/env python3
"""Install the words of Junejo 2008, on the Sindhi of Lar and the speech of Kachchh. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/junejo_lari_2008/import_source.py --install
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

from sindhi_books import LARI, UTRADI, dialect, install  # noqa: E402

VARIETIES = {
    "Kachchhi": ("kcch", ""),
    "Lasi": ("lasi", ""),
    "Lari": LARI,
    "Utradi": UTRADI,
    "Vicholi": dialect("S", "junejo-s-vicholi", "Vicholi"),
    "Thari": dialect("thar", "brohi-thar-thari", "Thari"),
}


def main() -> list[list[str]]:
    return install(__doc__, HERE, stem="20270101-junejo-lari", source="junejo2008", author="Junejo",
                   varieties=VARIETIES, scan="https://sindhilanguagelibrary.com/books/info/78?lang=sd",
                   seed=2008)


if __name__ == "__main__":
    main()
