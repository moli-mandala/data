"""What the volumes of the Māṇḍalika Vṛttipadakōśam after the first share.

Volume 1 (``vpk_agriculture_1974/import_source.py``) turns its tables into rows; a later volume has tables
of the same form and uses the same code.  This module loads that importer for another package and adds
what volume 1 does not have:

compounds.csv      main entries that are compounds, with their parts: the key of an entry of the volume, or
                   ``id:`` and the number of an etymon for a part without an entry.  The parts go into
                   Derivation_Parent_Keys; a compound has no etymon of its own.
not_installed.csv  entries without a meaning in the source, and words that the scan or the print has lost
guess              a flag: the source refers the word to itself, so the word that it means is a guess
with …             a statement in loans.csv that names only a part of the word, as "with Engl. lace" for a
                   Telugu compound of lace: such a word is a compound and no loan
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

FIRST = Path(__file__).resolve().parent / "vpk_agriculture_1974/import_source.py"
PARENTS, TAGS, FORM, KEY = 13, 14, 2, 10  # columns of a row
ARASUNNA, HALF_NASAL = "\u0c01", "\u0303"  # దాఁ is dā̃; volume 1 does not have the sign
STOP_AND_H = re.compile("(?<=[కగచజటడతదపబ]\u0c4d)\u200c?(?=హ)")  # గ్‌హ is g-h; gh would be read as the aspirate ఘ
ETYMON = re.compile(r"id:(d?\d+[a-zA-Z]?|(dbia|da)\d+[a-z]?|\d+-\d+)")


def volume(package: Path, *, stem: str, source: str, seed: int) -> ModuleType:
    """The importer of volume 1, set to another volume: build(), check() and main() work on its package."""
    spec = importlib.util.spec_from_file_location(f"{package.name}_rows", FIRST)
    rows_of = importlib.util.module_from_spec(spec)
    path = list(sys.path)
    spec.loader.exec_module(rows_of)
    sys.path[:] = path
    sys.modules.pop("telugu", None)
    first_read, first_build, first_check = rows_of.read, rows_of.build, rows_of.check
    rows_of.HERE, rows_of.STEM, rows_of.SOURCE, rows_of.SEED = package, stem, source, seed
    rows_of.INPUTS = ("entries.csv", "places.csv", "compounds.csv", "links.csv", "link_candidates.csv",
                      "loans.csv", "not_installed.csv")
    plain = rows_of.transcribe
    rows_of.transcribe = lambda text: HALF_NASAL.join(map(plain, STOP_AND_H.sub("-", text).split(ARASUNNA)))
    rows_of.UNCERTAIN["edge"] = "part of the entry is cut off in the scan"
    rows_of.UNCERTAIN["guess"] = "the source refers the word to itself; the word that it means is a guess"

    def read(name: str) -> list[dict]:
        return first_read("not_installed.csv" if name == "missing_pages.csv" else name)

    def parts() -> dict[str, list[str]]:
        table = {item["Entry_Key"]: item["Parts"].split("|") for item in read("compounds.csv")}
        if any(not all(cell) for cell in table.values()):
            raise ValueError("compounds.csv: a compound without parts")
        return table

    def build() -> tuple[list[list[str]], list[dict]]:
        rows, audit = first_build()
        first_check(rows, audit)
        compounds = parts()
        by_key = {row[KEY].removeprefix(f"{source}:"): (row, item) for row, item in zip(rows, audit)}
        if unknown := set(compounds) - set(by_key):
            raise ValueError(f"compounds.csv: no such entries: {sorted(unknown)}")
        for row, _ in by_key.values():  # one scan, where volume 1 has two
            row[6] = row[6].replace("is cut off in the scans", "is cut off in the scan")
        for row, _ in by_key.values():
            if row[9].startswith("with "):
                row[TAGS] = " ".join("compound" if tag == "loanword" else tag for tag in row[TAGS].split())
        for key, named in compounds.items():
            row, item = by_key[key]
            if any(row[column] for column in (1, 11, 12, PARENTS)):
                raise ValueError(f"{key}: a compound with another link")
            row[PARENTS] = "|".join(part if part.startswith("id:") else f"{source}:{part}" for part in named)
            tags = [tag for tag in row[TAGS].split() if tag != "compound"]
            place = next((n for n, tag in enumerate(tags) if tag.startswith("dialect:")), len(tags))
            row[TAGS] = " ".join([*tags[:place], "compound", *tags[place:]])
            item["Relation"] = "compound of " + " + ".join(named)
        return rows, audit

    def check(rows: list[list[str]], audit: list[dict]) -> None:
        main = {row[KEY]: row for row in rows if not row[11]}
        compounds = {f"{source}:{key}" for key in parts()}
        for row in rows:
            named = row[PARENTS].split("|") if row[PARENTS] else []
            if len(set(named)) != len(named) or row[KEY] in named:
                raise ValueError(f"a part is named twice: {row}")
            for part in named:
                if part not in main and not ETYMON.fullmatch(part):
                    raise ValueError(f"no main entry or etymon {part} in {row}")
        # The parts of a compound are older than the compound: no word may lead back to itself.
        above = {key: [part for part in row[PARENTS].split("|") if part in main] for key, row in main.items()}
        settled: set[str] = set()

        def climb(key: str, seen: tuple[str, ...]) -> None:
            if key in seen:
                raise ValueError(f"a compound leads back to itself: {' > '.join((*seen, key))}")
            if key not in settled:
                for part in above[key]:
                    climb(part, (*seen, key))
                settled.add(key)

        for key in above:
            climb(key, ())
        first_check([[*row[:PARENTS], "", row[TAGS]] if row[KEY] in compounds else row for row in rows], audit)

    rows_of.read, rows_of.build, rows_of.check, rows_of.parts = read, build, check, parts
    return rows_of
