#!/usr/bin/env python3
"""Write cldf/form-source-keys.csv, the entry key of every word that has one, from the registry of IDs.

In a build unify_cldf.py writes this table for assign_form_ids.py, and many tests look up their words
in it. It is not committed, because GitHub refuses files over 100 MB. Where no build has left a
current one, conftest.py and ``make burushaski-cognates`` make it from data/form-identities.csv.
"""

import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REGISTRY = ROOT / "data/form-identities.csv"
TABLE = ROOT / "cldf/form-source-keys.csv"


def refresh(registry: Path = REGISTRY, table: Path = TABLE) -> bool:
    """Write the table unless it is as new as the registry. Returns whether it did."""
    if not registry.exists() or table.exists() and table.stat().st_mtime >= registry.stat().st_mtime:
        return False
    with registry.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source)
        header = next(rows)
        if "Source_Key" not in header:
            return False  # Git LFS has not fetched the registry yet
        legacy, key, status = map(header.index, ("Legacy_ID", "Source_Key", "Status"))
        part = table.with_suffix(f".{os.getpid()}")  # several test runs may start at once
        with part.open("w", encoding="utf-8", newline="") as target:
            writer = csv.writer(target)
            writer.writerow(["Legacy_ID", "Source_Key"])
            writer.writerows(
                (row[legacy], row[key]) for row in rows if row[status] == "active" and row[legacy] and row[key]
            )
    part.replace(table)
    return True


if __name__ == "__main__":
    print(f"{TABLE.relative_to(ROOT)}: {'written' if refresh() else 'nothing to do'}")
