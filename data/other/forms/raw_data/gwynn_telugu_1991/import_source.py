#!/usr/bin/env python3
"""Import J. P. L. Gwynn, *A Telugu-English Dictionary* (Delhi: Oxford University Press, 1991).

The text is DSAL's (574 pages, 27,674 articles), used with permission via the SARVA project. The pages are
not redistributed: pass the archive with ``--pages`` or ``$GWYNN_TELUGU_PAGES``. Run from the git root
(``data/``), with the real ``cldf/forms.csv`` and ``data/form-identities.csv`` in place (``git lfs pull``) and, in a fresh
checkout, after ``form_source_keys.py``, which writes the table of older IDs:

    python data/other/forms/raw_data/gwynn_telugu_1991/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/gwynn_telugu_1991/import_source.py --pages pages.tar.xz --install  # write

``corrections.csv`` repairs DSAL's text from the page images, ``editorial.csv`` holds the decisions made by
hand, ``loans.csv`` and ``donors.csv`` the words from other languages, and ``compounds.csv`` those made of two or more others.
See README.md for the policy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import entries  # noqa: E402
import extract  # noqa: E402
import loans  # noqa: E402
import outputs  # noqa: E402
import parse  # noqa: E402
from book import Book, Word  # noqa: E402
from link import Dravidian  # noqa: E402
from rows import FORM_FIELDS, TEXT_FIELDS, Rows  # noqa: E402

ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))
from etymology_assignments import with_later_rows  # noqa: E402

STEM = "20261231-gwynn-telugu"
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


def place(row: dict[str, str]) -> tuple[int, float]:
    """Page and number of an article; 17.5 is the article that DSAL ran into article 17."""
    return int(row["page"]), float(row["entry"]) if "." in row["entry"] else int(row["entry"])


def repair(text: str, repairs: list[dict[str, str]]) -> str:
    """Apply the repairs of one article; every piece has to occur exactly once, and no two may overlap."""
    found = []
    for row in repairs:
        if text.count(row["find"]) != 1:
            raise SystemExit(f"correction does not fit: {row}\n{text}")
        found.append((text.index(row["find"]), row))
    done = len(text)
    for start, row in sorted(found, key=lambda pair: -pair[0]):
        end = start + len(row["find"])
        if end > done:
            raise SystemExit(f"correction overlaps the next one: {row}\n{text}")
        text, done = text[:start] + row["replace"] + text[end:], start
    return text


def load(archive: Path) -> list[Word]:
    """Every article of DSAL's pages, repaired and read. The repairs are written in the notation of parse.show."""
    repairs = defaultdict(list)
    for row in table("corrections.csv"):
        repairs[*place(row), row["field"]].append(row)
    words = []
    for where, (head, body) in extract.articles(archive).items():
        in_script, in_text = repairs.pop((*where, "script"), []), repairs.pop((*where, "text"), [])
        script = repair(", ".join(re.findall(r"<te>(.*?)</te>", head)), in_script)
        text = parse.tidy(repair(parse.show(parse.mark(body)), in_text))
        made = [f"{row['find']} → {row['replace']}" for row in in_script + in_text]
        for row in repairs.pop((*where, "split"), []):              # DSAL ran the next article into this one
            text, second = text.split(row["find"])
            following = entries.read(where[0], where[1] + 0.5, [], parse.unshow(row["find"] + second))
            words.append(Word(following, body, [f"divided at {row['find']}"]))
        article = entries.read(*where, [form for form in script.split(", ") if form], parse.unshow(text.strip()))
        words.append(Word(article, body, made))
    if repairs:
        raise SystemExit(f"corrections of articles that do not exist: {sorted(repairs)}")
    return sorted(words, key=lambda word: word.place)


def compounds() -> dict[tuple[int, float], dict[str, list[tuple]]]:
    """The words that a word is made of, each with its article: {"aŋkagaṇitam": [("aŋkam", (1, 1)), ("gaṇitam", (155, 43))]}."""
    found = defaultdict(dict)
    for row in table("compounds.csv"):
        parts = [part.partition("=") for part in row["parts"].split("|")]
        found[place(row)][row["form"]] = [(form, place(dict(zip(("page", "entry"), at.split(".", 1))))) for form, _, at in parts]
    return found


def build_book(archive: Path) -> Book:
    return Book(load(archive), {(*place(row), row["field"]): row["value"] for row in table("editorial.csv")})


def installed() -> list[dict[str, str]]:
    return outputs.read_forms(OUTPUTS["forms"])


def build(archive: Path) -> Rows:
    rows = Rows(build_book(archive), Dravidian(ROOT), loans.read(), compounds())
    rows.build()
    if unused := set(rows.book.editorial) - rows.book.used:
        raise SystemExit(f"editorial.csv has decisions that change nothing: {sorted(unused)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("GWYNN_TELUGU_PAGES"), help="DSAL's pages (pages.tar.xz)")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the archive with --pages or $GWYNN_TELUGU_PAGES")
    rows = build(Path(args.pages))
    keys = [row["Entry_Key"] for row in rows.forms]
    assert len(keys) == len(set(keys)), "an Entry_Key is used twice"
    sidecar = outputs.links(rows, STEM, ROOT)
    counts = outputs.statistics(rows, sidecar)
    if args.install:
        outputs.write_csv(OUTPUTS["forms"], FORM_FIELDS, rows.forms, header=False)
        outputs.write_csv(OUTPUTS["entry_texts"], TEXT_FIELDS, rows.texts)
        outputs.write_csv(OUTPUTS["etymologies"], outputs.LINK_FIELDS, with_later_rows(sidecar, OUTPUTS["etymologies"]))
        outputs.write_audit(OUTPUTS["audit"], rows)
        last = outputs.REVIEWS[-1]
        outputs.write_csv(OUTPUTS["sample"], outputs.SAMPLE_FIELDS, outputs.sample(rows, last["seed"], last["size"]))
        text = json.dumps(outputs.manifest(ROOT, OUTPUTS, counts), ensure_ascii=False, indent=2)
        (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
