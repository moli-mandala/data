#!/usr/bin/env python3
"""Import *Candrakānta Abhidhāna*, the Assamese dictionary, in its 3rd edition (Gauhati University 1987).

The text is DSAL's (922 pages, 26,619 entries), used with permission via the SARVA project. The pages are not
redistributed: pass the archive with ``--pages`` or ``$CANDRAKANTA_PAGES``. Run from the git root (``data/``), with the
real ``cldf/forms.csv`` and ``cldf/edges.csv`` in place:

    python data/other/forms/raw_data/candrakanta_assamese_1987/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/candrakanta_assamese_1987/import_source.py --pages pages.tar.xz --install  # write

The tables made by hand are listed in README.md, with the policy. Each of their rows must still fit the text, or the
import stops.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import outputs  # noqa: E402
from citations import FIELDS as CITATION_FIELDS, citations  # noqa: E402
from link import DONORS, Linker  # noqa: E402
from match import Cdial, converter, sanskrit  # noqa: E402
from origin import Sanskrit  # noqa: E402
from rows import FORM_FIELDS, TEXT_FIELDS, Rows  # noqa: E402
from text import Fragment, articles, table  # noqa: E402

ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))
STEM = "20261231-candrakanta-assamese"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "entry_texts": ROOT / f"data/other/entry_texts/{STEM}.csv",
    "etymologies": ROOT / f"data/other/forms/etymologies/{STEM}.csv",
    "citations": HERE / "citations.csv",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}
TEXT_TABLES = ("headwords", "words", "corrections", "english")               # read by text.py
ROW_TABLES = ("translations", "editorial", "origin-glosses", "cdial-loans")
CITATION_TABLES = ("titles",)
OLD_LANGUAGES = {"Indo-Aryan", "Sk", "Pa", "BHSk"}                           # Turner's headwords, Sanskrit, Pali


def sanskrit_words(repository: Path) -> set[str]:
    """The Sanskrit and Pali words in Jambu. They tell b from v, which the dictionary writes alike in Sanskrit words."""
    return {sanskrit(row["Original"] or row["Form"]) for row in Cdial.read(repository / "cldf/forms.csv")
            if row["Language_ID"] in OLD_LANGUAGES}


def build(archive: Path, fragments: list[Fragment], repository: Path = ROOT) -> Rows:
    tables = {name: table(f"{name}.csv") for name in ROW_TABLES}
    linker = Linker(Cdial(repository, "A", tuple(DONORS.values())), Sanskrit(sanskrit_words(repository)),
                    converter(repository, "candrakanta"), converter(repository), tables["cdial-loans"])
    rows = Rows(articles(archive, fragments), linker, tables)
    rows.build()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("CANDRAKANTA_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $CANDRAKANTA_PAGES")
    if outputs.digest(Path(args.pages)) != outputs.ARCHIVE_SHA256:
        parser.error(f"{args.pages} is not the copy that the tables made by hand belong to (see manifest.json)")
    fragments: list[Fragment] = []
    rows = build(Path(args.pages), fragments)
    keys = [row["Entry_Key"] for row in rows.forms]
    assert len(keys) == len(set(keys)), "an Entry_Key is used twice"
    sidecar, cited = outputs.links(rows, STEM, ROOT), citations(rows, table("titles.csv"))
    counts = outputs.statistics(rows, fragments, sidecar, cited)
    if args.install:
        sidecar = outputs.with_later_links(sidecar, rows, OUTPUTS["etymologies"], STEM, ROOT)
        outputs.write_csv(OUTPUTS["forms"], FORM_FIELDS, rows.forms, header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], TEXT_FIELDS, rows.texts)
        outputs.write_csv(OUTPUTS["etymologies"], outputs.LINK_FIELDS, sidecar)
        outputs.write_csv(OUTPUTS["citations"], CITATION_FIELDS, cited)
        outputs.write_audit(OUTPUTS["audit"], outputs.audit(rows, fragments))
        drawn = outputs.sample(rows, {row["Unit_ID"]: row for row in table("sample-review.csv")}, outputs.REVIEWS[-1]["seed"])
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        made = {name: len(table(f"{name}.csv")) for name in (*TEXT_TABLES, *ROW_TABLES, *CITATION_TABLES)}
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, made, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
