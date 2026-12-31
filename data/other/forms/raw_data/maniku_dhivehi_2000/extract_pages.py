#!/usr/bin/env python3
"""Turn the saved DSAL pages of Maniku's dictionary into one row per entry.

    uv run python extract_pages.py PAGES_DIR [--manifest manifest.json]

PAGES_DIR holds the 261 HTML files named in ``manifest.json`` (00001.html … 00261.html).
Every file is checked against the manifest's SHA-256 before it is read.  The output,
``source_entries.csv``, repeats the text of the digital edition without correcting it: the
only changes are decoded HTML entities and collapsed white space.  ``$$`` is DSAL's own mark
before a cross-reference and ``<?>`` its own mark for something its typists could not read.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = ["Key", "Page", "Entry", "Thaana", "Roman", "Label", "Text"]
LIST_START = "rounded shadow px-4 py-3"
LIST_END = "container mb-3 roboto_slab_regular"
ENTRY = re.compile(
    r"^<hw>(?P<thaana>.*?)</hw>\s*<trans>(?P<roman>.*?)</trans>\s*"
    r"(?:<pos>(?P<label>.*?)<pos>)?(?P<text>.*?)(?:</span>)?\s*$",
    re.S,
)


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def page_entries(page: int, text: str) -> list[dict[str, str]]:
    start = text.index(LIST_START) + len(LIST_START) + 2
    stop = text.index(LIST_END, start)
    rows = []
    for part in re.split(r"(?=<hw>)", text[start:stop])[1:]:
        body = part.split("</div>", 1)[0].strip()
        match = ENTRY.match(body)
        if not match:
            raise ValueError(f"page {page}: cannot read entry {body[:120]!r}")
        number = len(rows) + 1
        rows.append({
            "Key": f"maniku2000:p{page}:e{number}",
            "Page": str(page),
            "Entry": str(number),
            "Thaana": clean(match["thaana"]),
            "Roman": clean(match["roman"]),
            "Label": clean(match["label"] or ""),
            "Text": clean(match["text"]),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pages", type=Path)
    parser.add_argument("--manifest", type=Path, default=HERE / "manifest.json")
    parser.add_argument("--output", type=Path, default=HERE / "source_entries.csv")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows: list[dict[str, str]] = []
    for item in manifest["pages"]:
        raw = (args.pages / item["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["sha256"]:
            raise SystemExit(f"{item['file']}: checksum differs from the manifest")
        found = page_entries(int(item["page"]), raw.decode("utf-8"))
        if len(found) != item["headwords"]:
            raise SystemExit(f"{item['file']}: {len(found)} entries, manifest says {item['headwords']}")
        rows.extend(found)
    if len(rows) != manifest["headwords"]:
        raise SystemExit(f"{len(rows)} entries, manifest says {manifest['headwords']}")
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} entries from {len(manifest['pages'])} pages -> {args.output.name}")


if __name__ == "__main__":
    main()
