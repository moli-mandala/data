#!/usr/bin/env python3
"""Import R. L. Turner, *A Comparative and Etymological Dictionary of the Nepali Language* (1931).

The text is DSAL's (654 pages, 26,504 articles), saved with permission via the SARVA project. The
pages are not redistributed: pass the archive with ``--pages`` or ``$TURNER_NEPALI_PAGES``. Run from
the git root (``data/``), with the real ``cldf/forms.csv`` and ``cldf/edges.csv`` in place:

    python data/other/forms/raw_data/turner_nepali_1931/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/turner_nepali_1931/import_source.py --pages pages.tar.xz --install  # write

``corrections.csv`` repairs DSAL's text from a scan of the book, ``print.csv`` adds what DSAL left
out, ``editorial.csv`` holds the decisions made by hand. See README.md for the policy.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
import parse  # noqa: E402
from link import LENDERS, Linker  # noqa: E402
from match import Cdial, converter  # noqa: E402
from model import FORM_FIELDS, KEY, TEXT_FIELDS, Article, Book  # noqa: E402
from rows import Rows  # noqa: E402

ROOT = HERE.parents[4]
STEM = "20261231-turner-nepali"
FORMS = ROOT / f"data/other/forms/{STEM}.csv"
TEXTS = ROOT / f"data/other/entry_texts/{STEM}.csv"
LOANS = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
AUDIT = HERE / "audit.jsonl.gz"


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def place(row: dict[str, str]) -> tuple[int, int]:
    return int(row["page"]), int(row["entry"])


def repair(text: str, repairs: list[dict[str, str]]) -> str:
    """Apply the repairs of one article; every piece has to occur exactly once."""
    found = []
    for row in repairs:
        if text.count(row["find"]) != 1:
            raise SystemExit(f"correction does not fit: {row}")
        found.append((text.index(row["find"]), row))
    for start, row in sorted(found, key=lambda pair: -pair[0]):
        text = text[:start] + row["replace"] + text[start + len(row["find"]):]
    return text


def load(archive: Path) -> list[Article]:
    """Every article of DSAL's pages, repaired and parsed."""
    repairs, printed = defaultdict(list), defaultdict(dict)
    for row in table("corrections.csv"):
        repairs[place(row)].append(row)
    for row in table("print.csv"):
        printed[place(row)][row["field"]] = row["value"]
    articles = []
    for where, (native, raw) in extract.articles(archive)[0].items():
        record = parse.read_article(repair(raw, repairs[where]))
        extra = printed[where]
        record["queried"] |= "queried" in extra
        articles.append(Article(*where, native, raw, record, extra.get("printed page", str(where[0])), extra.get("devanagari", ""),
                                [f"{row['find']} → {row['replace']}" for row in repairs[where]]))
    return articles


def build(archive: Path, repository: Path = ROOT) -> Rows:
    editorial = {(*place(row), row["field"]): row["value"] for row in table("editorial.csv")}
    book = Book(load(archive), editorial)
    cdial = Cdial(repository, "N", tuple(LENDERS.values()))
    rows = Rows(book, Linker(book, cdial, converter(repository)))
    rows.build()
    unused = sorted(set(editorial) - book.used)
    if unused:
        print(f"decisions without effect in editorial.csv: {unused}", file=sys.stderr)
    return rows
