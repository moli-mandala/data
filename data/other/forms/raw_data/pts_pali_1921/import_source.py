#!/usr/bin/env python3
"""Import T. W. Rhys Davids and W. Stede, *The Pali Text Society's Pali–English Dictionary* (1921–25).

The text is DSAL's (733 pages, 16,280 articles), saved with permission via the SARVA project. The pages are not
redistributed: pass the archive with ``--pages`` or ``$PTS_PALI_PAGES``. Run from the git root (``data/``), with the real
``cldf/forms.csv`` and ``cldf/edges.csv`` in place:

    python data/other/forms/raw_data/pts_pali_1921/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/pts_pali_1921/import_source.py --pages pages.tar.xz --install  # write

``corrections.csv`` repairs DSAL's text from a scan of the book, ``editorial.csv`` holds the decisions made by hand,
``texts.csv`` the texts that the book cites and ``sample-review.csv`` the verdicts on the last seeded sample.
``match.py``, which looks words up in CDIAL, is that of Turner's Nepali dictionary. See README.md for the policy.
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
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(HERE.parent / "turner_nepali_1931"), str(ROOT)]

import citations  # noqa: E402
import extract  # noqa: E402
import outputs  # noqa: E402
from etymology_assignments import with_later_rows  # noqa: E402
from link import Linker  # noqa: E402
from match import Cdial, converter  # noqa: E402
from model import Book  # noqa: E402
from rows import FORM_FIELDS, TEXT_FIELDS, Rows  # noqa: E402

STEM, PROFILE = "20261231-pts-pali", "pts-pali"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "entry_texts": ROOT / f"data/other/entry_texts/{STEM}.csv",
    "etymologies": ROOT / f"data/other/forms/etymologies/{STEM}.csv",
    "audit": HERE / "audit.jsonl.gz",
    "citations": HERE / "citations.csv.gz",
    "sample": HERE / "sample.csv",
}


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def place(row: dict[str, str]) -> tuple[int, int]:
    return int(row["page"]), int(row["entry"])


def build(archive: Path, repository: Path = ROOT) -> Rows:
    corrections = defaultdict(list)
    for row in table("corrections.csv"):
        corrections[place(row)].append((row["find"], row["replace"]))
    decisions = {(*place(row), row["field"]): row["value"] for row in table("editorial.csv")}
    book = Book(extract.articles(archive), corrections, decisions)
    rows = Rows(book, Linker(book, Cdial(repository, "Pa"), converter(repository, PROFILE)))
    rows.build()
    if idle := sorted(set(decisions) - book.used):
        raise SystemExit(f"decisions without effect in editorial.csv: {idle}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("PTS_PALI_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $PTS_PALI_PAGES")
    rows = build(Path(args.pages))
    keys = [row["Entry_Key"] for row in rows.forms]
    if len(keys) != len(set(keys)):
        raise SystemExit("an Entry_Key is used twice")
    sidecar = outputs.links(rows, STEM, ROOT)
    texts = {row["Siglum"]: row for row in table("texts.csv")}
    passages = citations.table(rows, {siglum for siglum, row in texts.items() if row["Language"] == "Sanskrit"})
    if unknown := {line["Siglum"] for line in passages} - set(texts):
        raise SystemExit(f"not in texts.csv: {sorted(unknown)}")
    counts = outputs.statistics(rows, sidecar, passages)
    if args.install:
        outputs.write_csv(OUTPUTS["forms"], FORM_FIELDS, rows.forms, header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], TEXT_FIELDS, rows.texts)
        linked = {row["Entry_Key"] for row in rows.forms
                  if row["Parameter_ID"] or row["Borrowed_From_Key"] or row["Variant_Of_Key"]}
        kept = with_later_rows(sidecar, OUTPUTS["etymologies"], outputs.permanent_ids(rows, linked, STEM, ROOT).values())
        outputs.write_csv(OUTPUTS["etymologies"], outputs.LINK_FIELDS, kept)
        outputs.write_audit(OUTPUTS["audit"], rows)
        outputs.write_citations(OUTPUTS["citations"], passages)
        verdicts = {row["Unit_ID"]: row for row in table("sample-review.csv")} if (HERE / "sample-review.csv").exists() else {}
        drawn = outputs.sample(rows, verdicts, outputs.REVIEWS[-1]["seed"]) if outputs.REVIEWS else []
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
