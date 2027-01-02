"""Build the source files of the Telugu dialect dictionary of basket-making (Māṇḍalika Vṛttipadakōśam, 1992).

    uv run python data/other/forms/raw_data/vpk_baskets_1992/import_source.py --install

Offline.  ``entries.csv`` is the reviewed table of the printed entries, in the form of volume 1, whose
importer does the work; ``../vpk_series.py`` says what the later volumes add.  README.md explains the tables and
the choices.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vpk_series import volume  # noqa: E402

IMPORTER = volume(HERE, stem="20270102-dakshinamurthi-vpk-baskets", source="VPK6-Telugu", seed=1992)

if __name__ == "__main__":
    IMPORTER.main()
