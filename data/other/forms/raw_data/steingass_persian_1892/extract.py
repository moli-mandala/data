"""Cut the saved DSAL pages of Steingass into articles, and apply the checked corrections.

An article is one ``<div>`` with a headword in ``<hw>``.  DSAL's page numbers are those of the printed pages; an
article that runs over a page break stands on the DSAL page where it ends.

The saved pages are not in this repository.  Their articles are, untouched, in ``articles.jsonl.xz`` (one line
per article: page, number on that page, HTML).  To write that file again::

    python extract.py …/pages.tar.xz        # checks each page against pages.csv first
"""
from __future__ import annotations

import csv
import hashlib
import json
import lzma
import re
import sys
import tarfile
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTICLES = HERE / "articles.jsonl.xz"
START, END = '<div class="container p-3">', "<footer"


def cut(text: str) -> list[str]:
    """The articles of one saved page."""
    body = text[text.index(START):]
    body = body[:body.index(END)] if END in body else body
    return [part for part in re.findall(r"<div>\s*(.*?)\s*</div>", body, flags=re.S) if "<hw>" in part]


def cut_pages(archive: Path):
    """(page, number on that page, article HTML), untouched, from the archive of saved pages."""
    with (HERE / "pages.csv").open(encoding="utf-8", newline="") as handle:
        known = {f"{int(row['Page']):05d}.html": row for row in csv.DictReader(handle)}
    with tarfile.open(archive) as tar:
        members = {m.name[-10:]: m for m in tar.getmembers() if re.search(r"(?:^|/)\d{5}\.html$", m.name)}
        if set(members) != set(known):
            raise ValueError("the archive does not hold the pages of pages.csv")
        for name, member in sorted(members.items()):
            data = tar.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != known[name]["SHA256"]:
                raise ValueError(f"{name} differs from pages.csv")
            parts = cut(data.decode("utf-8"))
            if len(parts) != int(known[name]["Entries"]):
                raise ValueError(f"{name}: {len(parts)} articles, pages.csv counts {known[name]['Entries']}")
            yield from ((int(name[:5]), number, part) for number, part in enumerate(parts, 1))


def clean(html: str) -> str:
    """One line, composed characters, and no ``<span>``, which only holds DSAL's layout."""
    html = re.sub(r"</?span[^>]*>", "", unicodedata.normalize("NFC", html))
    return re.sub(r"\s+", " ", html).strip()


def articles(path: Path = ARTICLES):
    """(page, number on that page, article HTML) as DSAL has them."""
    with lzma.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield tuple(json.loads(line))


def read_table(path: Path) -> dict[tuple[int, int], list[dict]]:
    rows = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[int(row["Page"]), int(row["Entry"])].append(row)
    return rows


# ------------------------------------------------------------------------------- headword spellings

PIECE = re.compile(r"<pa>([^<]*)</pa>|<i>([^<]*)</i>|\((?:[^()]|<[^>]*>)*\)")


def pairs(html: str) -> list[tuple[int, int, int, int]]:
    """Where the Persian and the roman spellings of the headword stand: (start, end, start, end), up to the first bracket."""
    block = re.search(r"<hw>(.*?)</hw>", html, flags=re.S)
    out, persian = [], None
    for piece in PIECE.finditer(block.group(1)):
        at = block.start(1)
        if piece.group(1) is not None:
            persian = (at + piece.start(1), at + piece.end(1))
        elif piece.group(2) is not None and persian:
            out.append((*persian, at + piece.start(2), at + piece.end(2)))
        elif piece.group(0).startswith("("):
            break
    return out


def single(roman: str) -> list[tuple[int, int]]:
    """Where the single spellings of an italic string "nukta, nukṭa" stand; remarks in brackets are no part of them."""
    hidden = re.sub(r"\s*\(.*?\)", lambda m: "\0" * len(m.group(0)), roman)
    out, at = [], 0
    for piece in re.split(r"(,| or )", hidden):
        if piece not in (",", " or "):
            text = piece.replace("\0", " ")
            start, end = at + len(text) - len(text.lstrip()), at + len(text.rstrip())
            if end > start:
                out.append((start, end))
        at += len(piece)
    return out


def respell_headword(html: str, fixes: list[dict]) -> str:
    """Apply the headword corrections of one article; each of them must fit."""
    places = pairs(html)
    edits = []
    for fix in fixes:
        pair, form = (int(x) for x in fix["Spelling"].split("."))
        if not places:                                                  # printed without a roman spelling
            only = re.search(r"<hw>.*?<pa>([^<]*)</pa>", html, flags=re.S)
            start, end = only.span(1)
        elif fix["Field"] == "Persian":
            start, end = places[pair - 1][:2]
        else:
            start, end = places[pair - 1][2:]
            if form:
                a, b = single(html[start:end])[form - 1]
                start, end = start + a, start + b
        if html[start:end] != fix["DSAL"]:
            raise ValueError(f"headword correction does not fit: {fix}, found {html[start:end]!r}")
        edits.append((start, end, fix["Corrected"]))
    for start, end, text in sorted(edits, reverse=True):
        html = html[:start] + text + html[end:]
    return html


# ------------------------------------------------------------------------------------------ all of it

def corrected(folder: Path = HERE, source: Path | None = None):
    """Articles with their corrections applied: (page, number, raw HTML, corrected HTML, corrections)."""
    heads, texts = read_table(folder / "headword_corrections.csv"), read_table(folder / "corrections.csv")
    for page, number, raw in articles(source or folder / "articles.jsonl.xz"):
        html = clean(raw)
        place, done = (page, number), []
        for fix in texts.pop(place, ()):
            if html.count(fix["Find"]) != 1:
                raise ValueError(f"p. {page}, entry {number}: {fix['Find']!r} does not occur once")
            html = html.replace(fix["Find"], fix["Replace"])
            done.append(fix)
        if place in heads:
            done += heads[place]
            html = respell_headword(html, heads.pop(place))
        yield page, number, raw, html, done
    if heads or texts:
        raise ValueError(f"corrections for articles that do not exist: {sorted([*heads, *texts])[:5]}")


if __name__ == "__main__":
    lines = [json.dumps(article, ensure_ascii=False) for article in cut_pages(Path(sys.argv[1]))]
    with lzma.open(ARTICLES, "wt", encoding="utf-8", preset=9) as out:
        out.write("\n".join(lines) + "\n")
    print(len(lines), "articles")
