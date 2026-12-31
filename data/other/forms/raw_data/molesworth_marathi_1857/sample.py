"""A seeded sample of articles, DSAL's text beside the installed rows, to be compared with the printed page.

    python data/other/forms/raw_data/molesworth_marathi_1857/sample.py SEED [NUMBER]

``sample-review.csv`` holds the result of the samples that were read this way.
"""
from __future__ import annotations

import csv
import gzip
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEM = "20261231-molesworth-marathi"
DATA = HERE.parents[2]


def draw(seed: int, number: int = 20) -> list[dict]:
    """The articles of the sample, in the order of the book, each with its installed rows and its text."""
    with gzip.open(HERE / "audit.jsonl.gz", "rt", encoding="utf-8") as handle:
        next(handle)
        entries = [json.loads(line) for line in handle]
    chosen = sorted(random.Random(seed).sample(range(len(entries)), number))
    keys = {entries[i]["key"] for i in chosen}
    rows: dict[str, list[list[str]]] = {key: [] for key in keys}
    with (DATA / f"forms/{STEM}.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle):
            key = re.sub(r"(?::word:\d+)?(?::head:\d+)?$", "", row[10])
            if key in keys:
                rows[key].append(row)
    with (DATA / f"entry_texts/{STEM}.csv").open(encoding="utf-8", newline="") as handle:
        texts = {row["Entry_Key"]: row["Content"] for row in csv.DictReader(handle)}
    return [entries[i] | {"installed": rows[entries[i]["key"]], "definition": texts.get(entries[i]["key"], "")} for i in chosen]


def main() -> None:
    seed, number = int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for entry in draw(seed, number):
        print(f"\n{entry['key']}  {', '.join(entry['heads'])}\n  DSAL: {re.sub('<[^>]+>', '', entry['text'])}")
        for row in entry["installed"]:
            links = "; ".join(f"{name} {value}" for name, value in (
                ("inherited from", row[1]), ("borrowed from", row[12]), ("variant of", row[11]), ("made from", row[13])) if value)
            print(f"  row:  {row[4]}  {row[2]}  ‹{row[3]}›  [{row[14]}]  {{{row[9]}}}  {links}")


if __name__ == "__main__":
    main()
