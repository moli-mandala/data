#!/usr/bin/env python3
"""Import John T. Platts, *A Dictionary of Urdū, Classical Hindī, and English* (1884).

The text is DSAL's (1,254 pages, 56,282 articles), used with permission via the SARVA project.  The
articles stand as DSAL has them in ``articles.jsonl.xz``; the ``*_corrections.csv`` files repair them,
and ``links_by_hand.csv`` holds the links that were decided by reading.  Run from the git root
(``data/``), with the real ``cldf/forms.csv`` and ``cldf/edges.csv`` in place:

    python data/other/forms/raw_data/platts_urdu_1884/import_source.py            # dry run: counts only
    python data/other/forms/raw_data/platts_urdu_1884/import_source.py --install  # write the files

It takes about three minutes.  See README.md for the policy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT))

import articles  # noqa: E402
import outputs  # noqa: E402
from entries import Dictionary  # noqa: E402
from link import Linker  # noqa: E402
from rows import STEMS, TEXT_FIELDS, Rows  # noqa: E402

TEXTS = min(STEMS.values(), key=len)                # one file of article texts for both files of rows
OUTPUTS = {
    **{f"forms: {stem}": ROOT / f"data/other/forms/{stem}.csv" for stem in STEMS.values()},
    **{f"etymologies: {stem}": ROOT / f"data/other/forms/etymologies/{stem}.csv" for stem in STEMS.values()},
    "entry_texts": ROOT / f"data/other/entry_texts/{TEXTS}.csv",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}


def build(repository: Path = ROOT) -> Rows:
    dictionary = Dictionary(articles.load())
    dictionary.build()
    linker = Linker(repository)
    noted = {(line["Entry_Key"], line["Etymon_ID"]) for line in outputs.table("link_notes.csv")}
    links = {entry: linker.link(entry) for entry in dictionary.entries}
    links |= {new: linker.chosen(new.key) for entry in dictionary.entries for new in entry.compounds if new.key in linker.hand}
    return Rows(dictionary, links, linker, noted).build()


def check(rows: Rows) -> None:
    """Every key once, and every key that a row names among them."""
    keys = {row.key for row in rows.rows}
    assert len(keys) == len(rows.rows), "an Entry_Key is used twice"
    for row in rows.rows:
        named = [row.values["Variant_Of_Key"], *row.values["Derivation_Parent_Keys"].split("|")]
        assert all(key in keys for key in named if key), f"{row.key} hangs on a word without a row"
        assert row.values["Form"], f"{row.key} has no form"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    rows = build()
    check(rows)
    sidecars = outputs.links(rows, ROOT)
    counts = outputs.statistics(rows, sidecars)
    if args.install:
        for stem, mine in outputs.by_file(rows).items():
            outputs.write_source(OUTPUTS[f"forms: {stem}"], [row.values for row in mine])
            sidecar = OUTPUTS[f"etymologies: {stem}"]
            outputs.write_csv(sidecar, outputs.LINK_FIELDS, outputs.with_later_links(sidecars[stem], sidecar, mine, stem, ROOT))
        outputs.write_csv(OUTPUTS["entry_texts"], TEXT_FIELDS, rows.texts)
        outputs.write_audit(OUTPUTS["audit"], rows)
        review = outputs.REVIEWS[-1]
        verdicts = {row["Unit_ID"]: row for row in outputs.table("sample-review.csv")}
        drawn = outputs.sample(rows, verdicts, review["seed"], review["size"])
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
