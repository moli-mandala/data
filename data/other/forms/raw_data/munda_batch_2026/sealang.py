#!/usr/bin/env python3
"""Turn one saved SEAlang Munda Dictionary result page into a plain TSV of its records.

The page is ``http://sealang.net/munda/dictionary/search.pl?caller=database&include=<source>``.
Nothing is interpreted here: item id, form, gloss, language label and note are copied with their
markup removed.  Angle brackets that belong to the source text (``<gbweˀ>``) are kept.

    python3 sealang.py <source key> <saved page.html> <output.tsv>
"""

from __future__ import annotations

import csv
import html
import re
import sys
import unicodedata
from pathlib import Path

ROW = re.compile(r'<tr valign="top" class="Munda">.*?</tr>', re.S)
MARKUP = re.compile(r'</?(?:span|ipa|note|td|tr|hr|a|br|i|b)\b(?:[^<>"]|"[^"]*")*>')
FIELDS = ["item", "form", "gloss", "language", "note"]


def text(fragment: str) -> str:
    """Drop SEAlang's own tags, unescape and tidy white space."""
    fragment = html.unescape(MARKUP.sub("", fragment)).replace("\xa0", " ")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", fragment)).strip()


def field(row: str, name: str, before: str) -> str:
    """The text of a span that may itself hold spans; it ends where ``before`` starts."""
    match = re.search(rf'<span class="{name}">(.*?)</span>\s*{before}', row, re.S)
    return text(match[1]) if match else ""


def records(page: Path, source: str) -> list[dict[str, str]]:
    found = []
    for row in ROW.findall(page.read_text(encoding="utf-8")):
        note = re.search(r"<note\b[^<>]*>(.*?)</note>", row, re.S)
        item = re.search(rf'id="{re.escape(source)}:C:([^"]*)"', row)
        found.append({
            "item": item[1],
            "form": field(row, "ipa", r"(?:&nbsp;|\s)*(?:<span class=\"gloss\">|\(<span class=\"lang\">)"),
            "gloss": field(row, "gloss", r"(?:&nbsp;|\s)*\(<span class=\"lang\">"),
            "language": field(row, "lang", r"\)"),
            "note": text(note[1]) if note else "",
        })
    return found


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))


def main() -> None:
    source, page, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    found = records(page, source)
    for record in found:
        if any("\t" in value or "\n" in value for value in record.values()):
            raise ValueError(f"tab or newline inside {record}")
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, delimiter="\t", quoting=csv.QUOTE_NONE,
                                quotechar=None, lineterminator="\n")
        writer.writeheader()
        writer.writerows(found)
    print(source, len(found), "records")


if __name__ == "__main__":
    main()
