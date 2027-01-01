#!/usr/bin/env python3
"""Write the two tables that lead from a row of the latest build to its word.

- ``cldf/form-source-keys.csv``: position of a row in the build -> key of the entry in its source
- ``cldf/form-id-aliases.csv``: position of a row in the build, or an old address -> permanent ID

Importers and tests read them, but they are not in the repository: everything in them is also in
``data/form-identities.csv`` and ``cldf/old-addresses.csv``, every new source makes them longer, and
GitHub refuses files above 100 MB. ``make all`` and ``make forms`` write them, and so does every run of the
tests where they are missing or older than the registry. In a fresh checkout::

    uv run python form_source_keys.py
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGISTRY = "data/form-identities.csv"
OLD_ADDRESSES = "cldf/old-addresses.csv"
SOURCE_KEYS = "cldf/form-source-keys.csv"
ALIASES = "cldf/form-id-aliases.csv"


def positions(root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Position -> source key, and position or old address -> permanent ID. The latest build wins."""
    with (root / OLD_ADDRESSES).open(encoding="utf-8", newline="") as stream:
        ids = dict(list(csv.reader(stream))[1:])
    keys = {}
    with (root / REGISTRY).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["Status"] == "active" and row["Legacy_ID"] != row["Form_ID"]:
                ids[row["Legacy_ID"]] = row["Form_ID"]
                if row["Source_Key"]:
                    keys[row["Legacy_ID"]] = row["Source_Key"]
    return keys, ids


def write_table(path: Path, fields: tuple[str, str], table: dict[str, str]) -> None:
    """Replace a table in one step, since several runs of the tests may write it at the same time."""
    unfinished = path.with_name(f"{path.name}.{os.getpid()}")
    with unfinished.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(sorted(table.items()))
    unfinished.replace(path)


def write(root: Path = ROOT) -> None:
    keys, ids = positions(root)
    write_table(root / SOURCE_KEYS, ("Legacy_ID", "Source_Key"), keys)
    write_table(root / ALIASES, ("Legacy_ID", "Form_ID"), ids)


def write_if_outdated(root: Path = ROOT) -> bool:
    """Write the tables unless they are there already and newer than what they are made from."""
    sources, tables = [root / REGISTRY, root / OLD_ADDRESSES], [root / SOURCE_KEYS, root / ALIASES]
    if not sources[0].exists():  # git lfs pull has not run yet, so large_tables.py had nothing to unpack
        return False
    with sources[0].open("rb") as stream:
        if stream.read(7) != b"Form_ID":  # only the pointer of Git LFS
            return False
    if all(table.exists() for table in tables) and (
        min(table.stat().st_mtime_ns for table in tables) > max(source.stat().st_mtime_ns for source in sources)
    ):
        return False
    write(root)
    return True


if __name__ == "__main__":
    write()
