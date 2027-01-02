#!/usr/bin/env python3
"""Import H. Gundert, *A Malayalam and English Dictionary* (1872).

The text is DSAL's (1,082 pages, 9,291 articles), saved with permission via the SARVA project. The
pages are not redistributed: pass the archive with ``--pages`` or ``$GUNDERT_MALAYALAM_PAGES``. Run
from the git root (``data/``):

    python data/other/forms/raw_data/gundert_malayalam_1872/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/gundert_malayalam_1872/import_source.py --pages pages.tar.xz --install  # write

``extract.py`` reads and repairs the text, ``parse.py`` one paragraph, ``book.py`` puts the words
together, ``rows.py`` makes the rows and ``links.py`` writes their origins into them. The tables beside
them were written by hand while the text was compared with a scan of the book. README.md says what each
of them holds.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
import outputs  # noqa: E402
from book import Book  # noqa: E402
from citations import FIELDS as CITATION_FIELDS, Citations  # noqa: E402
from links import FIELDS as LINK_FIELDS, permanent_ids  # noqa: E402
from rows import FIELDS, Rows  # noqa: E402

ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))
from etymology_assignments import with_later_rows  # noqa: E402

STEM = "20261231-gundert-malayalam"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "etymologies": ROOT / f"data/other/forms/etymologies/{STEM}.csv",
    "citations": HERE / "citations.csv",
    "audit": HERE / "audit.jsonl.gz",
    "sample": HERE / "sample.csv",
}


def table(name: str, folder: Path = HERE) -> list[dict[str, str]]:
    path = folder / name
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build(texts: dict[tuple[int, int], str]) -> tuple[Rows, list[dict], list[dict]]:
    """The rows, the references to texts and one audit record for every article. ``texts`` are those that ``extract.read`` makes."""
    rows = Rows(Book(texts, HERE), HERE)
    rows.build()
    if unused := sorted(set(rows.book.decisions) - rows.book.used):
        raise ValueError(f"editorial.csv: decisions without effect: {unused[:10]}")
    if unused := sorted(set(rows.origins.fixed) - rows.origins.used):
        raise ValueError(f"origins.csv: lines without effect: {unused[:10]}")
    repairs = defaultdict(list)
    for line in table("corrections.csv"):
        repairs[int(line["page"]), int(line["entry"])].append(f"{line['find']} → {line['replace']} ({line['kind']})")
    return rows, Citations(rows, HERE).build(), outputs.records(rows, texts, repairs)


def check(rows: Rows, citations: list[dict], audit: list[dict]) -> None:
    """Stop at anything that the build would drop or change without a word."""
    from segments.tokenizer import Tokenizer
    from tags import GENDER_TAGS, GRAMMATICAL_TAGS

    known = GRAMMATICAL_TAGS | GENDER_TAGS | {row["Tag"] for row in table("cldf/dialects.csv", ROOT)}
    sounds = Tokenizer(str(ROOT / "conversion/gundert-malayalam.txt"))
    if unknown := [form for form in {row["Form"] for row in rows.forms} if "�" in sounds(form, column="IPA")]:
        raise ValueError(f"letters that conversion/gundert-malayalam.txt does not know: {unknown[:10]}")
    made = {row["Entry_Key"]: row for row in rows.forms}
    if len(made) != len(rows.forms):
        raise ValueError("an Entry_Key is used twice")
    for key, row in made.items():
        parents = [parent for parent in row["Derivation_Parent_Keys"].split("|") if parent]
        if not all(row[name] for name in ("Language_ID", "Form", "Native", "Source")):
            raise ValueError(f"incomplete row: {row}")
        if missing := [parent for parent in parents + [row["Variant_Of_Key"]] * bool(row["Variant_Of_Key"]) if parent not in made or parent == key]:
            raise ValueError(f"{key}: relation to {missing}")
        if row["Variant_Of_Key"] and (parents or row["Borrowed_From_Key"] or made[row["Variant_Of_Key"]]["Variant_Of_Key"]):
            raise ValueError(f"{key}: a variant hangs on a main form and has no other relation")
        if row["Link_Source"] and not (parents or row["Borrowed_From_Key"]):
            raise ValueError(f"{key}: a maker without a link")
        if any(value != unicodedata.normalize("NFC", value) or value != value.strip() or re.search(r"[\n⟨⟩⟦⟧¶]|/\?/|  ", value) for value in row.values()):
            raise ValueError(f"signs of the source or stray blanks: {row}")
        if re.search(r"[^\u0d00-\u0d7f\u200c\u200d ]", row["Native"]):
            raise ValueError(f"{key}: not only Malayalam letters: {row['Native']}")
        if re.search(r"(?:^|\(\d\) )(?:etc\.|its |their |and |or |also \w|\?)(?!also|then)", row["Gloss"]):
            raise ValueError(f"{key}: a meaning that leans on the word before: {row['Gloss']}")
        if unknown := [tag for tag in row["Tags"].split() if tag not in known and not tag.startswith("loan:")]:
            raise ValueError(f"{key}: tags that cldf/tags.csv and cldf/dialects.csv do not list: {unknown}")
        seen = {key}
        while up := row["Variant_Of_Key"] or row["Derivation_Parent_Keys"].split("|")[0]:
            if up in seen:
                raise ValueError(f"relations in a circle: {sorted(seen)}")
            seen.add(up)
            row = made[up]
    if sorted(made) != sorted(key for article in audit for part in article["paragraphs"] for key in part.get("rows", ())):
        raise ValueError("audit and rows differ")
    if missing := {line["Entry_Key"] for line in citations} - set(made):
        raise ValueError(f"references of words without a row: {sorted(missing)[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("GUNDERT_MALAYALAM_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $GUNDERT_MALAYALAM_PAGES")
    rows, citations, audit = build(extract.read(Path(args.pages), HERE))
    check(rows, citations, audit)
    counts = outputs.statistics(rows, audit, citations)
    if args.install:
        review = outputs.REVIEWS[-1]
        drawn = outputs.sample(rows, {row["Unit_ID"]: row for row in table("sample-review.csv")}, review["seed"], review["size"])
        outputs.write_csv(OUTPUTS["forms"], FIELDS, rows.forms, header=False)
        ids = permanent_ids(rows.forms, STEM, ROOT)
        inside = [ids[row["Entry_Key"]] for row in rows.forms if row["Variant_Of_Key"] or row["Borrowed_From_Key"] or row["Derivation_Parent_Keys"]]
        outputs.write_csv(OUTPUTS["etymologies"], LINK_FIELDS, with_later_rows(rows.links.sidecar(ids, ROOT), OUTPUTS["etymologies"], inside))
        outputs.write_csv(OUTPUTS["citations"], CITATION_FIELDS, citations)
        outputs.write_audit(OUTPUTS["audit"], audit)
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, drawn)
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts, drawn), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
