"""What the volumes of the Māṇḍalika Vṛttipadakōśam after the first share.

Volume 1 (``vpk_agriculture_1974/import_source.py``) turns its tables into rows; a later volume has tables
of the same form and uses the same code.  This module loads that importer for another package and adds
what volume 1 does not have:

not_installed.csv  entries without a meaning in the source, and words that the scan or the print has lost
guess              a flag: the source refers the word to itself, so the word that it means is a guess
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

FIRST = Path(__file__).resolve().parent / "vpk_agriculture_1974/import_source.py"
ARASUNNA, HALF_NASAL = "\u0c01", "\u0303"  # దాఁ is dā̃; volume 1 does not have the sign
STOP_AND_H = re.compile("(?<=[కగచజటడతదపబ]\u0c4d)\u200c?(?=హ)")  # గ్‌హ is g-h; gh would be read as the aspirate ఘ


def volume(package: Path, *, stem: str, source: str, seed: int) -> ModuleType:
    """The importer of volume 1, set to another volume: build(), check() and main() work on its package."""
    spec = importlib.util.spec_from_file_location(f"{package.name}_rows", FIRST)
    rows_of = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(rows_of)
    sys.path[:] = path
    sys.modules.pop("telugu", None)
    rows_of.HERE, rows_of.STEM, rows_of.SOURCE, rows_of.SEED = package, stem, source, seed
    rows_of.INPUTS = ("entries.csv", "places.csv", "compounds.csv", "links.csv", "link_candidates.csv",
                      "loans.csv", "not_installed.csv")
    rows_of.CUT_OFF = rows_of.UNCERTAIN["edge"] = "part of the entry is cut off in the scan"  # one scan, where volume 1 has two
    rows_of.UNCERTAIN["guess"] = "the source refers the word to itself; the word that it means is a guess"
    plain, read = rows_of.transcribe, rows_of.read
    rows_of.transcribe = lambda text: rows_of.nfc(HALF_NASAL.join(map(plain, STOP_AND_H.sub("-", text).split(ARASUNNA))))
    rows_of.read = lambda name: read("not_installed.csv" if name == "missing_pages.csv" else name)
    return rows_of
