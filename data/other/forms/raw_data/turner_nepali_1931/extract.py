"""Read DSAL's pages of Turner's Nepali dictionary and cut them into articles.

The 654 saved pages are not redistributed. ``read_pages`` takes the archive ``pages.tar.xz`` and
checks its SHA-256. An article is ``<hw><d><b>Devanagari</b> <b>roman</b></d></hw>`` followed by
the printed text, which opens with the bold headword. Text before the first ``<hw>`` of a page is
a remark on spelling at the start of a letter (12 pages), a heading or a notice (2 pages), or, on
page 539, the end of the last article of page 538.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
from pathlib import Path

ARCHIVE_SHA256 = "5b2807e3070dbf9c427742efb0ce23a3e07e52f5a587d242dc2e8c99d37885d0"
URL = "https://dsal.uchicago.edu/cgi-bin/app/turnernepali_query.py?page={}"
PAGES = 654
ARTICLES = 26504
RUN_ON = 539
START, END = "rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular"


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


def cut(page: str) -> tuple[list[tuple[str, str]], str]:
    """[(Devanagari headword, article HTML)] of one page, and the text before them."""
    start = page.index(START)
    before, *parts = re.split(r"(?=<hw>)", page[start + len(START) + 2:page.index(END, start)])
    articles = []
    for part in parts:
        head, article = re.match(r"<hw><d>(.*?)</d></hw>(.*)$", part, re.S).groups()
        native = re.search(r"<b>(.*?)</b>", head)
        articles.append((native.group(1) if native else "", article.split("</div>")[0].strip()))
    return articles, " ".join(re.sub(r"</?div>", " ", before).split())


def articles(archive: Path) -> tuple[dict[tuple[int, int], tuple[str, str]], dict[int, str]]:
    """{(DSAL page, order on that page): (Devanagari, article HTML)} and the text before the articles."""
    out, notes = {}, {}
    for number, page in sorted(read_pages(archive).items()):
        found, before = cut(page)
        if number == RUN_ON:
            last = max(out)
            out[last] = (out[last][0], f"{out[last][1].removesuffix('</span>')} {before}")
        elif re.search(r"\w", re.sub(r"<[^>]*>", "", before)):
            notes[number] = before
        out.update({(number, i): pair for i, pair in enumerate(found, 1)})
    if len(out) != ARTICLES:
        raise SystemExit(f"expected {ARTICLES} articles, found {len(out)}")
    return out, notes
