"""Turn the text layer of Peterson's Kharia-English Lexicon into entries.

The PDF is not kept in the repository.  Poppler reads it with the fonts::

    pdftohtml -xml -i -hidden -f 16 -l 227 lexicon.pdf lexicon
    python3 -I extract.py lexicon.xml entries.jsonl.gz

Every page has two columns.  A bold word at the edge of a column opens an
entry, a bold word at the first indent opens a phrase listed under it, and
everything else continues the line above.  Raised glottal stops, lowered
homonym numbers and small capitals are told apart by the size of their font,
which is the only place the file records them.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


FIRST_PAGE = 16  # p. 1 of the lexicon is page 16 of the file
EDGES = ((106, 159, 191), (468, 521, 553))
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def fragments(page: ET.Element, fonts: dict[str, tuple[int, str]]):
    for node in page.iter("text"):
        size, family = fonts[node.get("font")]
        text = "".join(node.itertext())
        if not text:
            continue
        left, top = int(node.get("left")), int(node.get("top"))
        if top < 80 or top > 1115:
            continue
        bold = node.find(".//b") is not None
        italic = node.find(".//i") is not None
        style = ("b" if bold else "") + ("i" if italic else "")
        text = text.replace("Ɂ", "ʔ")
        # How far the letter's box stands below the top of its line.
        offset = 0
        if "SC700" in family:
            text, style = text.upper(), style + "c"
            offset = 5 if size <= 13 else 0
        elif size <= 11:
            offset = 13 if re.search(r"\d", text) else 1
            text = text.replace("ʔ", "ˀ").translate(SUBSCRIPTS)
        yield {
            "x": left,
            "end": left + int(node.get("width")),
            "top": top - offset,
            "style": style,
            "text": text,
        }


def lines(column: list[dict]) -> list[list[dict]]:
    """Group fragments that stand on one line, allowing for raised letters."""

    result: list[list[dict]] = []
    for item in sorted(column, key=lambda item: (item["top"], item["x"])):
        if result and item["top"] - result[-1][0]["top"] <= 6:
            result[-1].append(item)
        else:
            result.append([item])
    for line in result:
        line.sort(key=lambda item: item["x"])
    return result


def runs(line: list[dict]) -> list[list[str]]:
    joined: list[list[str]] = []
    end = None
    for item in line:
        text = re.sub(r"\s+", " ", item["text"])
        if end is not None and item["x"] - end > 3 and joined and not joined[-1][1].endswith(" "):
            text = " " + text
        if joined and (joined[-1][0] == item["style"] or not text.strip()):
            joined[-1][1] = re.sub(r"  +", " ", joined[-1][1] + text)
        else:
            joined.append([item["style"], text])
        end = item["end"]
    return joined


def main() -> None:
    source, output = map(Path, sys.argv[1:3])
    root = ET.parse(source).getroot()
    fonts: dict[str, tuple[int, str]] = {}
    entries: list[dict] = []
    for page in root.iter("page"):
        for font in page.iter("fontspec"):
            fonts[font.get("id")] = int(font.get("size")), font.get("family")
        number = int(page.get("number")) - FIRST_PAGE + 1
        items = list(fragments(page, fonts))
        for column, (edge, indent, deep) in enumerate(EDGES):
            members = [item for item in items if (item["x"] >= 460) == bool(column)]
            for line in lines(members):
                x = line[0]["x"]
                level = 0 if x < edge + 20 else 1 if x < indent + 14 else 2
                entries.append(
                    {"page": number, "column": column + 1, "level": level, "x": x - edge, "runs": runs(line)}
                )
    payload = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in entries)
    with output.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:
        handle.write(payload.encode("utf-8"))
    print(f"{len(entries)} lines")


if __name__ == "__main__":
    main()
