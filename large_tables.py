#!/usr/bin/env python3
"""Keep the two largest tables packed in the repository.

``cldf/forms.csv`` and ``data/form-identities.csv`` are in Git LFS, which keeps every version of a file
whole and for good, and GitHub's free plan has room for 10 GB. So the repository holds them packed with
gzip, in a third of the space, as ``cldf/forms.csv.gz`` and ``data/form-identities.csv.gz``.

Everything else reads and writes the plain tables, which Git ignores. ``make all`` packs them at its end,
and every build and every run of the tests first unpacks those that are missing or older than the packed
ones. After a fresh clone or a pull::

    git lfs pull
    uv run python large_tables.py unpack
"""

from __future__ import annotations

import gzip
import os
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TABLES = ("cldf/forms.csv", "data/form-identities.csv")
CHUNK = 1 << 20


def packed(table: Path) -> Path:
    return table.with_name(f"{table.name}.gz")


def is_here(store: Path) -> bool:
    """Whether the packed table is here, and not only the pointer that Git LFS leaves until `git lfs pull`."""
    if not store.exists():
        return False
    with store.open("rb") as stream:
        return stream.read(2) == b"\x1f\x8b"


def same(table: Path) -> bool:
    """Whether the packed table holds exactly the plain one."""
    with table.open("rb") as plain, gzip.open(packed(table)) as stored:
        while block := plain.read(CHUNK):
            if stored.read(len(block)) != block:
                return False
        return not stored.read(1)


def write(target: Path, fill: Callable[[Path], None]) -> None:
    """Replace a file in one step, since several runs of the tests may write it at the same time."""
    unfinished = target.with_name(f"{target.name}.{os.getpid()}.unfinished")
    try:
        fill(unfinished)
        unfinished.replace(target)
    finally:
        unfinished.unlink(missing_ok=True)


def pack_table(table: Path) -> bool:
    """Pack a table, unless it is packed already: another zlib gives other bytes for the same table, and
    Git LFS would keep both."""
    store = packed(table)
    if is_here(store) and same(table):
        return False

    def fill(unfinished: Path) -> None:
        with table.open("rb") as plain, unfinished.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", compresslevel=6, fileobj=raw, mtime=0) as stored:
                shutil.copyfileobj(plain, stored, CHUNK)

    write(store, fill)
    os.utime(table)  # the plain table is not older than the packed one
    return True


def unpack_table(table: Path) -> bool:
    """Write the plain table, unless it is there and not older than the packed one."""
    store = packed(table)
    if not is_here(store) or (table.exists() and table.stat().st_mtime_ns >= store.stat().st_mtime_ns):
        return False

    def fill(unfinished: Path) -> None:
        with gzip.open(store) as stored, unfinished.open("wb") as plain:
            shutil.copyfileobj(stored, plain, CHUNK)

    write(table, fill)
    return True


def for_all(action: Callable[[Path], bool], root: Path) -> list[str]:
    """Do it with both tables at once, and name those that were written."""
    with ThreadPoolExecutor(len(TABLES)) as pool:
        written = list(pool.map(lambda table: action(root / table), TABLES))
    return [table for table, done in zip(TABLES, written) if done]


def pack(root: Path = ROOT) -> list[str]:
    return for_all(pack_table, root)


def unpack(root: Path = ROOT) -> list[str]:
    return for_all(unpack_table, root)


if __name__ == "__main__":
    actions = {"pack": pack, "unpack": unpack}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        sys.exit("usage: large_tables.py pack|unpack")
    for name in actions[sys.argv[1]]():
        print(f"{sys.argv[1]}ed {name}")
