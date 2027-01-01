"""Read DSAL's pages of the Pali Text Society's Pali-English Dictionary and cut them into articles.

The 733 saved pages are not redistributed. ``read_pages`` takes the archive ``pages.tar.xz`` and
checks its SHA-256. An article is ``<hw><b>Head</b></hw>`` followed by the printed text, which
repeats the headword. 27 pages hold no article of their own, because a long one runs over them; DSAL
shows it whole on the page where it begins. The cross-reference "Sā" on page 701 has no ``<hw>``: it
stands as a paragraph at the end of the last article.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
from pathlib import Path

ARCHIVE_SHA256 = "f61682edcdc24f947b348e2b0f7f0fbe5d603070302399ff4ccfef0472f98b11"
URL = "https://dsal.uchicago.edu/cgi-bin/app/pali_query.py?page={}"
PAGES = 733
ARTICLES = 16280
START, END = "rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular"
RUN_ON = "</span> <span class=\"new_p\">"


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
    """[(DSAL's headword, article HTML)] of one page."""
    start = page.index(START)
    _, *parts = re.split(r"(?=<hw>)", page[start + len(START) + 2:page.index(END, start)])
    articles = []
    for part in parts:
        head, article = re.match(r"<hw><b>(.*?)</b></hw>(.*)$", part, re.S).groups()
        article = " ".join(article.split("</div>")[0].split())
        article, _, extra = article.partition(RUN_ON)
        articles.append((head, article.removesuffix("</span>").strip()))
        if extra:
            articles.append((extra.split()[0], extra.removesuffix("</span>").strip()))
    return articles


def articles(archive: Path) -> dict[tuple[int, int], tuple[str, str]]:
    """{(DSAL page, order on that page): (DSAL's headword, article HTML)}"""
    out = {(number, i): pair for number, page in sorted(read_pages(archive).items()) for i, pair in enumerate(cut(page), 1)}
    if len(out) != ARTICLES:
        raise SystemExit(f"expected {ARTICLES} articles, found {len(out)}")
    return out
