#!/usr/bin/env python3
"""Import the *Samsad Bengali-English Dictionary* (3rd edition, 2000) from DSAL's text.

The 1,064 saved pages (24,250 articles) are used by permission via the SARVA project and are not redistributed: pass the
archive with ``--pages`` or ``$BISWAS_BENGALI_PAGES``. Run from the git root (``data/``), with the real
``data/form-identities.csv`` in place:

    python data/other/forms/raw_data/biswas_bengali_2000/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/biswas_bengali_2000/import_source.py --pages pages.tar.xz --install  # write
    python data/other/forms/raw_data/biswas_bengali_2000/import_source.py --pages pages.tar.xz --sample 7 # show 20 articles

README.md has the policy and says what the tables beside this file hold.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT)]

import extract  # noqa: E402
import outputs  # noqa: E402
from book import Book  # noqa: E402
from etymology_assignments import with_later_rows  # noqa: E402
from link import SIDECAR_FIELDS, Link, add_links, permanent_ids, read_table, sidecar  # noqa: E402
from parse import read_article  # noqa: E402
from repair import repaired  # noqa: E402
from rows import FIELDS, Rows  # noqa: E402
from words import Words  # noqa: E402

STEM = "20261231-biswas-bengali"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "entry_texts": ROOT / f"data/other/entry_texts/{STEM}.csv",
    "etymologies": ROOT / f"data/other/forms/etymologies/{STEM}.csv",
    "audit": HERE / "audit.jsonl.gz",
}


def build(raw: dict[tuple[int, int], str], links: list[Link]) -> Rows:
    articles = [read_article(*place, headword, body) for place, (headword, body) in repaired(raw).items()]
    rows = Rows(Words(Book(articles), read_table("editorial.csv")))
    rows.build()
    add_links(rows, links)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("BISWAS_BENGALI_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    parser.add_argument("--sample", metavar="SEED", help="show articles with what was made of them, and write nothing")
    parser.add_argument("--size", type=int, default=20, help="the number of articles in the sample")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $BISWAS_BENGALI_PAGES")
    raw, links = extract.articles(Path(args.pages)), [Link(**row) for row in read_table("links.csv")]
    rows = build(raw, links)
    audit = outputs.Audit(rows, raw, links, read_table("candidates.csv"))
    if args.sample:
        print(audit.show(args.sample, args.size))
        return
    etymologies = sidecar(rows, links, STEM, ROOT)
    counts = outputs.statistics(rows, audit, links, etymologies)
    if args.install:
        outputs.write_csv(OUTPUTS["forms"], FIELDS, [row.fields() for row in rows.rows], header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], outputs.TEXT_FIELDS, rows.texts())
        in_forms = {row.key for row in rows.rows if row.inherited_from or row.borrowed_from or row.variant_of}
        kept = with_later_rows(etymologies, OUTPUTS["etymologies"], permanent_ids(rows, in_forms, STEM, ROOT).values())
        outputs.write_csv(OUTPUTS["etymologies"], SIDECAR_FIELDS, kept)
        audit.write(OUTPUTS["audit"])
        found = outputs.manifest(ROOT, OUTPUTS, counts, read_table("sample-review.csv"))
        (HERE / "manifest.json").write_text(json.dumps(found, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
