"""Build the source files of the Telugu dialect dictionary of the arts (Māṇḍalika Vṛttipadakōśam 15).

    uv run python data/other/forms/raw_data/vpk_arts_1997/import_source.py --install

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

IMPORTER = volume(HERE, stem="20270101-radhakrishna-vpk-arts", source="VPK15-Telugu", seed=1997)

if __name__ == "__main__":
    IMPORTER.main()
