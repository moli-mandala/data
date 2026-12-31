#!/usr/bin/env python3
"""Import the *Tamil Lexicon* of the University of Madras (six volumes, 1924-1936, and its Supplement, 1939).

The text is DSAL's (4,352 pages, 117,804 articles), saved with permission via the SARVA project. The pages
are not redistributed: pass the archive with ``--pages`` or ``$TAMIL_LEXICON_PAGES``. Run from the git root
(``data/``), which takes about three minutes:

    python data/other/forms/raw_data/tamil_lexicon_1936/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/tamil_lexicon_1936/import_source.py --pages pages.tar.xz --install  # write

The tables beside this file hold what was decided by reading: repairs of DSAL's text (``headwords.csv``,
``corrections.csv``), which word a reference or an etymon means (``references.csv``, ``homonyms.csv``), links
to DEDR and CDIAL (``dedr.csv``, ``loans.csv``), rows worded by hand (``editorial.csv``) and the verdicts on the
last seeded sample (``sample-review.csv``). See README.md for the policy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "turner_nepali_1931"))  # match.py, which finds CDIAL's headword for a Sanskrit word

import book  # noqa: E402
import outputs  # noqa: E402
from dravidian import Dedr  # noqa: E402
from link import Linker  # noqa: E402
from match import Cdial  # noqa: E402
from rows import FORM_FIELDS, TEXT_FIELDS, Rows  # noqa: E402
from senses import Senses  # noqa: E402

ROOT = HERE.parents[4]
STEM = "20261231-tamil-lexicon"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "entry_texts": ROOT / f"data/other/entry_texts/{STEM}.csv",
    "citations": HERE / "citations.csv.gz",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}


def build(archive: Path, repository: Path = ROOT) -> Rows:
    lexicon = book.Book(book.load(archive))
    senses = Senses(lexicon)
    linker = Linker(lexicon, senses, Dedr(repository, lexicon, senses), Cdial(repository, "M"), repository)
    rows = Rows(lexicon, senses, linker.links())
    unused = sorted(set(senses.decided) - senses.used) + sorted(place for place in rows.editorial if place not in lexicon.by_place)
    assert not unused, f"decisions without effect: {unused}"
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("TAMIL_LEXICON_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $TAMIL_LEXICON_PAGES")
    rows = build(Path(args.pages))
    keys = [row["Entry_Key"] for row in rows.forms]
    assert len(keys) == len(set(keys)), "an Entry_Key is used twice"
    cited = outputs.cited_texts(rows)
    counts = outputs.statistics(rows, cited)
    if args.install:
        outputs.write_csv(OUTPUTS["forms"], FORM_FIELDS, rows.forms, header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], TEXT_FIELDS, rows.texts)
        outputs.write_csv(OUTPUTS["citations"], outputs.CITATION_FIELDS, cited)
        outputs.write(OUTPUTS["audit"], outputs.audit(rows))
        verdicts = {row["Unit_ID"]: row for row in book.table("sample-review.csv")}
        drawn = outputs.sample(rows, verdicts, outputs.REVIEWS[-1]["seed"])
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        manifest = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        outputs.write(HERE / "manifest.json", manifest + "\n")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
