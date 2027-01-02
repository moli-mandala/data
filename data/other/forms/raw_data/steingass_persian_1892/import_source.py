#!/usr/bin/env python3
"""Import F. Steingass, *A Comprehensive Persian-English Dictionary* (1892).

The text is DSAL's (1,539 pages, 69,888 articles), used with permission via the SARVA project.  The articles stand as
DSAL has them in ``articles.jsonl.xz``; the ``*corrections.csv`` files repair them, and the other tables hold what was
decided by reading.  Run from the git root (``data/``):

    python data/other/forms/raw_data/steingass_persian_1892/import_source.py            # dry run: counts only
    python data/other/forms/raw_data/steingass_persian_1892/import_source.py --install  # write the files

It takes about a minute and needs no other table of the project.  See README.md for the policy.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))

import outputs  # noqa: E402
import rows  # noqa: E402

OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{rows.STEM}.csv",
    "entry_texts": ROOT / f"data/other/entry_texts/{rows.STEM}.csv",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}


def check(made: rows.Rows) -> None:
    """Every key once, every key that a row names among them, and one kind of relation in each row."""
    keys = {row.key for row in made.rows}
    assert len(keys) == len(made.rows), "an Entry_Key is used twice"
    for row in made.rows:
        named = [row.values["Variant_Of_Key"], row.values["Borrowed_From_Key"], row.values["Derivation_Parent_Keys"]]
        assert sum(map(bool, named)) <= 1, f"{row.key} has two kinds of relation"
        assert all(key in keys and key != row.key for key in "|".join(named).split("|") if key), f"{row.key} hangs on a word without a row"
        assert re.fullmatch(r"\S+(?: \S+)*", row.values["Form"]), f"{row.key} has no form"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    made = rows.build()
    check(made)
    counts = outputs.statistics(made)
    if args.install:
        outputs.write_csv(OUTPUTS["forms"], rows.FIELDS, [row.values for row in made.rows], header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], rows.TEXT_FIELDS, made.texts)
        outputs.write_audit(OUTPUTS["audit"], made)
        verdicts = {row["Unit_ID"]: row for row in outputs.table("sample-review.csv")}
        drawn = outputs.sample(made, verdicts, outputs.REVIEWS[-1]["seed"], outputs.REVIEWS[-1]["size"])
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
