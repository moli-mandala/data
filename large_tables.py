#!/usr/bin/env python3
"""Keep the three largest tables in the repository, cut into pieces.

GitHub refuses files above 100 MB. Its Git LFS takes them, but keeps every version whole and for good, and the
free plan has room for 10 GB. Git itself stores only what differs between two versions of a text. So each of
these tables is in the repository as text files of some 4 MB, in a folder of its name:

- ``cldf/forms.csv`` and ``cldf/edges.csv`` simply cut. Whether a row starts a new piece depends on this row
  alone, so the cuts stay where they are when rows come or go elsewhere.
- ``data/form-identities.csv`` without what follows from the words. Its first pieces have one line for every row
  of ``cldf/forms.csv``, with the word's Source_Key and Legacy_ID, and the other cells are made from the word.
  The pieces ``rest-…`` have the rows for which this does not work, such as those of retired IDs, and then the
  line of the word is empty.

``order.txt`` in each folder has the checksum of the whole table and then the names of its pieces in order.

Everything else reads and writes the plain tables, which Git ignores. ``make all`` first joins all of them and at
its end cuts the new ones. Every run of the tests joins those that are missing or older than their pieces, so it
keeps the tables of a build that is not finished. After a fresh clone or a pull::

    uv run python large_tables.py unpack

After a build that has stopped, this brings back the tables of the commit, which Git cannot do::

    uv run python large_tables.py restore
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import os
import re
import sys
import zlib
from collections.abc import Iterable, Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORDS = "cldf/forms.csv"
REGISTRY = "data/form-identities.csv"
# Each table with the ending of its pieces. Git looks for the old version of a file by the last letters of its name,
# so pieces of two tables with the same ID need different ones: otherwise a push of a rebuild takes a quarter more.
TABLES = {WORDS: ".csv", "cldf/edges.csv": ".edges", REGISTRY: ".ids"}
PIECE = 4_000_000  # bytes, on average


def order_of(table: Path) -> Path:
    return table.with_suffix("") / "order.txt"


def pieces_of(table: Path) -> list[Path]:
    return [order_of(table).with_name(name) for name in order_of(table).read_text().splitlines()[1:]]


def records(table: Path) -> Iterator[bytes]:
    """The rows exactly as they are written, also those with a line break in a cell."""
    row = b""
    with table.open("rb") as stream:
        for line in stream:
            row += line
            if row.count(b'"') % 2 == 0:
                yield row
                row = b""
    if row:
        yield row


def cut(rows: Iterable[bytes]) -> Iterator[tuple[str, bytes]]:
    """Cut a table into pieces, each named after the ID in its first row."""
    name, piece, names = "", [], set()
    for row in rows:
        key = row[: row.index(b",")]
        starts = zlib.crc32(key) / 2**32 < len(row) / PIECE and key not in names and re.fullmatch(rb"[\w-]+", key)
        if starts or not piece:
            if piece:
                yield name, b"".join(piece)
            name, piece = key.decode(), []
            names.add(key)
        piece.append(row)
    yield name, b"".join(piece)


class Lines(list):
    """Takes what csv.writer writes, one item for each row."""

    write = list.append


def rows_of(files: Iterable[Path]) -> Iterator[list[str]]:
    for file in files:
        with file.open(encoding="utf-8", newline="") as stream:
            yield from csv.reader(stream)


def identity(word: dict[str, str], key: str, legacy: str) -> list[str]:
    """The registry's row of a word, as it follows from the word."""
    from assign_form_ids import fingerprint  # not at the top: the site's build runs without the packages for it

    return [word["ID"], legacy, key, fingerprint(word, key), word["Source"], word["Language_ID"],
            word["Original"] or word["Form"], word["Gloss"], "active"]


def cut_registry(root: Path) -> Iterator[tuple[str, bytes]]:
    words = pieces_of(root / WORDS)
    fields = next(rows_of(words))
    registry = {row[0]: row for row in rows_of([root / REGISTRY])}
    for piece in words:
        lines = Lines()
        writer = csv.writer(lines, lineterminator="\n")
        for word in rows_of([piece]):
            row = registry.get(word[0])
            if row and row == identity(dict(zip(fields, word)), row[2], row[1]):
                writer.writerow([row[2], row[1]])
                del registry[word[0]]
            else:
                lines.append("\n")
        yield piece.stem, "".join(lines).encode()
    rest = Lines()
    csv.writer(rest, lineterminator="\n").writerows(registry.values())
    for name, piece in cut(line.encode() for line in rest):
        yield f"rest-{name}", piece


def join_registry(root: Path) -> Iterator[bytes]:
    words = pieces_of(root / WORDS)
    fields = next(rows_of(words))
    lines = Lines()
    writer = csv.writer(lines, lineterminator="\n")
    for word, row in itertools.zip_longest(rows_of(words), rows_of(pieces_of(root / REGISTRY))):
        if word is None:
            writer.writerow(row)
        elif row:
            writer.writerow(identity(dict(zip(fields, word)), *row))
    lines.sort()  # by the ID; the capital of the header comes before all of them
    for start in range(0, len(lines), 10_000):
        yield "".join(lines[start : start + 10_000]).encode()


def join(root: Path, name: str) -> Iterator[bytes]:
    """A table as it comes out of its pieces."""
    return join_registry(root) if name == REGISTRY else (piece.read_bytes() for piece in pieces_of(root / name))


def checksum(blocks: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for block in blocks:
        digest.update(block)
    return digest.hexdigest()


def pack_table(root: Path, name: str) -> bool:
    """Write the pieces of a table that have changed, and make sure that the table comes out of them again."""
    table, order, ending = root / name, order_of(root / name), TABLES[name]
    order.parent.mkdir(exist_ok=True)
    names = []
    for stem, content in cut_registry(root) if name == REGISTRY else cut(records(table)):
        piece = order.with_name(stem + ending)
        if not piece.exists() or piece.read_bytes() != content:
            piece.write_bytes(content)
        names.append(piece.name)
    for piece in order.parent.glob(f"*{ending}"):
        if piece.name not in names:
            piece.unlink()
    whole = checksum(records(table))
    text = "\n".join([f"{whole}  {name}", *names, ""])
    changed = not order.exists() or order.read_text() != text
    order.write_text(text)
    if checksum(join(root, name)) != whole:
        order.unlink()
        sys.exit(f"{name} does not come out of its pieces as it went in")
    os.utime(order, ns=(table.stat().st_mtime_ns,) * 2)  # so that the table is not older than its pieces
    return changed


def unpack_table(root: Path, name: str, always: bool = False) -> bool:
    """Write a table, unless it is there and not older than its pieces. Several runs of the tests may do so at the
    same time, and so it is replaced in one step."""
    table, order = root / name, order_of(root / name)
    if not order.exists():
        return False
    if not always and table.exists() and table.stat().st_mtime_ns >= order.stat().st_mtime_ns:
        return False
    unfinished = table.with_name(f"{table.name}.{os.getpid()}.unfinished")
    try:
        with unfinished.open("wb") as stream:
            for block in join(root, name):
                stream.write(block)
        if checksum(records(unfinished)) != order.read_text().split()[0]:
            sys.exit(f"The pieces of {name} do not belong together: take all of {order.parent} from one commit")
        unfinished.replace(table)
    finally:
        unfinished.unlink(missing_ok=True)
    return True


def pack(root: Path = ROOT) -> list[str]:
    """Cut the tables that are here, and name those that have changed."""
    return [name for name in TABLES if (root / name).exists() and pack_table(root, name)]


def unpack(root: Path = ROOT) -> list[str]:
    """Join the tables that are missing or outdated, and name them."""
    return [name for name in TABLES if unpack_table(root, name)]


def restore(root: Path = ROOT) -> list[str]:
    """Join all tables, also where an unfinished build has left newer ones."""
    return [name for name in TABLES if unpack_table(root, name, always=True)]


if __name__ == "__main__":
    actions = {"pack": pack, "unpack": unpack, "restore": restore}
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        sys.exit("usage: large_tables.py pack|unpack|restore")
    for name in actions[sys.argv[1]]():
        print(f"{sys.argv[1].removesuffix('e')}ed {name}")
