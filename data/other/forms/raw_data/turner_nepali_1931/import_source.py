#!/usr/bin/env python3
"""Import R. L. Turner, *A Comparative and Etymological Dictionary of the Nepali Language* (1931).

The text is DSAL's (654 pages, 26,504 articles), saved with permission via the SARVA project. The
pages are not redistributed: pass the archive with ``--pages`` or ``$TURNER_NEPALI_PAGES``. Run from
the git root (``data/``), with the real ``cldf/forms.csv`` and ``cldf/edges.csv`` in place:

    python data/other/forms/raw_data/turner_nepali_1931/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/turner_nepali_1931/import_source.py --pages pages.tar.xz --install  # write

``corrections.csv`` repairs DSAL's text from a scan of the book, ``print.csv`` adds what DSAL left
out, ``editorial.csv`` holds the decisions made by hand and ``sample-review.csv`` the verdicts on the
last seeded sample. See README.md for the policy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
import outputs  # noqa: E402
import parse  # noqa: E402
from link import LENDERS, Linker  # noqa: E402
from match import Cdial, converter  # noqa: E402
from model import FORM_FIELDS, KEY, TEXT_FIELDS, Article, Book  # noqa: E402
from rows import Rows  # noqa: E402

ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))
from etymology_assignments import with_later_rows  # noqa: E402

STEM = "20261231-turner-nepali"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "entry_texts": ROOT / f"data/other/entry_texts/{STEM}.csv",
    "etymologies": ROOT / f"data/other/forms/etymologies/{STEM}.csv",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def place(row: dict[str, str]) -> tuple[int, int]:
    return int(row["page"]), int(row["entry"])


def repair(text: str, repairs: list[dict[str, str]]) -> str:
    """Apply the repairs of one article; every piece has to occur exactly once, and no two may overlap."""
    found = []
    for row in repairs:
        if text.count(row["find"]) != 1:
            raise SystemExit(f"correction does not fit: {row}")
        found.append((text.index(row["find"]), row))
    before = len(text)
    for start, row in sorted(found, key=lambda pair: -pair[0]):
        end = start + len(row["find"])
        if end > before:
            raise SystemExit(f"two corrections overlap: {row}")
        text, before = text[:start] + row["replace"] + text[end:], start
    return text


def load(archive: Path) -> list[Article]:
    """Every article of DSAL's pages, repaired and parsed, and the one that DSAL lacks."""
    repairs, printed = defaultdict(list), defaultdict(dict)
    for row in table("corrections.csv"):
        repairs[place(row)].append(row)
    for row in table("print.csv"):
        printed[place(row)][row["field"]] = row["value"]
    articles, found = [], extract.articles(archive)[0]
    inserted = {where: extra["article"].split(" ", 1) for where, extra in printed.items() if "article" in extra}
    for where, (native, raw) in (found | inserted).items():
        record = parse.read_article(repair(raw, repairs[where]))
        extra = printed[where]
        record["queried"] |= "queried" in extra
        articles.append(Article(*where, native, raw, record, extra.get("printed page", str(where[0])), extra.get("devanagari", ""),
                                [f"{row['find']} → {row['replace']}" for row in repairs[where]]))
        if where in inserted:
            articles[-1].remarks.append("not in DSAL's text: the corrigenda at the end of the book insert this article")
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("TURNER_NEPALI_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $TURNER_NEPALI_PAGES")
    rows = build(Path(args.pages))
    keys = [row["Entry_Key"] for row in rows.forms]
    assert len(keys) == len(set(keys)), "an Entry_Key is used twice"
    articles = list(rows.book.by_place.values())
    sidecar = outputs.links(rows, STEM, ROOT)
    counts = outputs.statistics(rows, articles, sidecar)
    if args.install:
        outputs.write_csv(OUTPUTS["forms"], FORM_FIELDS, rows.forms, header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], TEXT_FIELDS, rows.texts)
        linked = {row["Entry_Key"] for row in rows.forms
                  if row["Parameter_ID"] or row["Borrowed_From_Key"] or row["Variant_Of_Key"]}
        kept = with_later_rows(sidecar, OUTPUTS["etymologies"], outputs.permanent_ids(rows.forms, linked, STEM, ROOT).values())
        outputs.write_csv(OUTPUTS["etymologies"], outputs.LINK_FIELDS, kept)
        outputs.write_audit(OUTPUTS["audit"], articles)
        drawn = outputs.sample(rows, {row["Unit_ID"]: row for row in table("sample-review.csv")}, outputs.REVIEWS[-1]["seed"])
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        text = json.dumps(outputs.manifest(ROOT, ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
