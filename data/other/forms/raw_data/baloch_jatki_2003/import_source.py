#!/usr/bin/env python3
"""Install the Jatki words of Baloch and Mirjat 2003, Jataki Boli. README.md explains the reading of the print.

    python3 data/other/forms/raw_data/baloch_jatki_2003/import_source.py --install
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sindhi_books_2027"))

from sindhi_books import dialect, install  # noqa: E402

VARIETIES = {
    "Mir Jatki": ("jatki_sindh", ""),
    "Kachchh": dialect("jatki_sindh", "baloch-jatki-kachchh", "Kachchh"),
    "Garhi Khairo": dialect("jatki_sindh", "baloch-jatki-garhi-khairo", "Garhi Khairo"),
    "Usta Muhammad": dialect("jatki_sindh", "baloch-jatki-usta-muhammad", "Usta Muhammad"),
    "Golo Mir Jat": dialect("jatki_sindh", "baloch-jatki-golo-mir-jat", "Golo Mir Jat"),
    "Sukhyo Mir Jat": dialect("jatki_sindh", "baloch-jatki-sukhyo-mir-jat", "Sukhyo Mir Jat"),
}


def main() -> list[list[str]]:
    return install(__doc__, HERE, stem="20270101-baloch-jatki-2003", source="baloch2003jatki", author="Baloch",
                   varieties=VARIETIES, scan="https://sindhilanguagelibrary.com/books/info/38?lang=sd",
                   seed=2003)


if __name__ == "__main__":
    main()
