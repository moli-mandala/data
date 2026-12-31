"""Read DSAL's pages of the Tamil Lexicon and cut them into articles.

The 4,352 saved pages are not redistributed. ``read_pages`` takes the archive ``pages.tar.xz`` and
checks its SHA-256. An article is a ``<div>`` that opens with ``<hw>``; an asterisk before it is the
book's sign for a word of non-Tamil origin. DSAL's pages 1-3928 are the printed pages; 3929-4351 are
pages 1-423 of the Supplement (1939), and page 4352 is empty.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
from pathlib import Path
from typing import NamedTuple

ARCHIVE_SHA256 = "54c73e04665d731f8ed0c4b304dd657c04bb97565023ee325959e8af980cad04"
URL = "https://dsal.uchicago.edu/cgi-bin/app/tamil-lex_query.py?page={}"
PAGES = 4352
LAST_PAGE = 3928  # of the main work; the Supplement follows with page numbers of its own
ARTICLES = 117804


class Raw(NamedTuple):
    page: int
    number: int
    star: bool
    html: str


def read_pages(archive: Path) -> dict[int, str]:
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"unexpected SHA-256 {digest} for {archive}")
    pages = {}
    with tarfile.open(archive, "r:xz") as tar:
        for member in tar:
            found = re.search(r"(\d{5})\.html$", member.name)
            if member.isfile() and found:
                pages[int(found.group(1))] = tar.extractfile(member).read().decode("utf-8")
    if sorted(pages) != list(range(1, PAGES + 1)):
        raise SystemExit(f"expected pages 1-{PAGES}, found {len(pages)}")
    return pages


def cut(page: str) -> list[tuple[str, str]]:
    """[(what stands before the headword, article HTML)] of one page."""
    found = re.search(r"rounded shadow px-4 py-3'>(.*?)<div class='container mb-3 roboto_slab_regular'>", page, re.S)
    body = re.sub(r"<c>[^<]*</c>", "", found.group(1))  # the heading of a letter or of the Supplement
    articles = []
    for part in re.split(r'(?=<div>\s*(?:<span class="new_p">)?[^<]*<hw>)', body)[1:]:
        part = re.sub(r"\s+", " ", part).strip()
        before, text = re.match(r'<div>\s*(?:<span class="new_p">)?([^<]*)(<hw>.*)$', part).groups()
        text = text.split("</div>")[0].strip()
        articles.append((before.strip(), re.sub(r"</span>$", "", text).strip()))
    return articles


def articles(archive: Path) -> list[Raw]:
    out = [
        Raw(number, i, "*" in before, text)
        for number, page in sorted(read_pages(archive).items())
        if number < PAGES
        for i, (before, text) in enumerate(cut(page), 1)
    ]
    if len(out) != ARTICLES:
        raise SystemExit(f"expected {ARTICLES} articles, found {len(out)}")
    return out
