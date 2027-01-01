#!/usr/bin/env python3
"""Import G. C. Praharaj, *Purnnachandra Ordia Bhashakosha* (Odia dictionary, 7 volumes, 1931-1940).

The text is DSAL's (9,272 pages, 148,261 entries), saved with permission via the SARVA project. The pages
are not redistributed: pass the archive with ``--pages`` or ``$PRAHARAJ_PAGES``. Run from the git root
(``data/``); it takes about two minutes and 6 GB of memory:

    python data/other/forms/raw_data/praharaj_odia_1931/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/praharaj_odia_1931/import_source.py --pages pages.tar.xz --install  # write

What was decided by reading stands in the tables beside this script; README.md says what each one holds.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import book  # noqa: E402
import extract  # noqa: E402
import meanings  # noqa: E402
import outputs  # noqa: E402
import rows  # noqa: E402

ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))
STEM = "20261231-praharaj-odia"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "etymologies": ROOT / f"data/other/forms/etymologies/{STEM}.csv",
    "origins": HERE / "origins.csv.gz",
    "citations": HERE / "citations.csv.gz",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}


def build(archive: Path) -> rows.Rows:
    if outputs.digest(archive) != extract.ARCHIVE_SHA256:
        raise SystemExit(f"{archive} is not the archive that the corrections were made for")
    gc.disable()                                                   # millions of small objects that all stay
    read = book.load(archive)
    meanings.Meanings(read)
    made = rows.Rows(read)
    keys = [row.key for row in made.rows]
    assert len(keys) == len(set(keys)), "an Entry_Key is used twice"
    return made


def install(made: rows.Rows, archive: Path, counts: dict) -> None:
    rows.write(made.rows, OUTPUTS["forms"])
    links = outputs.with_later_links(outputs.sidecar(made, STEM, ROOT), made, OUTPUTS["etymologies"], STEM, ROOT)
    outputs.write_rows(OUTPUTS["etymologies"], outputs.LINK_FIELDS, links)
    outputs.write_rows(OUTPUTS["origins"], outputs.ORIGIN_FIELDS, outputs.origins(made))
    outputs.write_rows(OUTPUTS["citations"], outputs.CITATION_FIELDS, outputs.citations(made))
    outputs.write_text(OUTPUTS["audit"], outputs.audit(made))
    with (HERE / "sample-review.csv").open(encoding="utf-8", newline="") as lines:
        verdicts = {row["Unit_ID"]: row for row in csv.DictReader(lines)}
    last = outputs.REVIEWS[-1]
    drawn = outputs.sample(made, outputs.drawn(made, last["seed"], last["entries"]), archive, verdicts)
    outputs.write_rows(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
    text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
    outputs.write_text(HERE / "manifest.json", text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("PRAHARAJ_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $PRAHARAJ_PAGES")
    made = build(Path(args.pages))
    counts = outputs.statistics(made)
    if args.install:
        install(made, Path(args.pages), counts)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
