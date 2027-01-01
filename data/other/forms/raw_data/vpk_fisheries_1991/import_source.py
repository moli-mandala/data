"""Build the source files of the Telugu dialect dictionary of fishing (Māṇḍalika Vṛttipadakōśam 3).

    uv run python data/other/forms/raw_data/vpk_fisheries_1991/import_source.py --install

Offline.  ``entries.csv`` is the reviewed table of the printed entries, in the form of volume 1, whose
importer does the work; ``../vpk_series.py`` says what is new here.  README.md explains the tables and
the choices.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from vpk_series import volume  # noqa: E402

IMPORTER = volume(HERE, stem="20270101-donappa-vpk-fisheries", source="VPK3-Telugu", seed=1991)

if __name__ == "__main__":
    IMPORTER.main()
