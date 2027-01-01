"""Read DSAL's pages of the Samsad dictionary and cut them into articles.

The 1,064 saved pages are not redistributed. ``articles`` takes the archive ``pages.tar.xz`` and checks its
SHA-256. An article is ``<hw>Bengali</hw> <b>roman</b></hw>`` and the text after it. DSAL makes the roman
spelling from the Bengali letters, one by one (``akaṭhina`` for *akaṭhin*), so it is left aside here.
"""

from __future__ import annotations

import hashlib
import re
import tarfile
from pathlib import Path

ARCHIVE_SHA256 = "c648fbc85f641d6ed47cf1e8e21f5fc3a9bd1e675173601560e9d913dd7ca901"
URL = "https://dsal.uchicago.edu/cgi-bin/app/biswas-bengali_query.py?page={}"
PAGES = 1064
ARTICLES = 24250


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


def cut(page: str) -> list[str]:
    """The articles of one page: each begins with ``<hw>`` and ends with the block that holds it."""
    found = re.findall(r"<div>\s*(<hw>.*?)</div>", page, re.S)
    return [re.sub(r"\s+", " ", text).replace("</span>", "").strip() for text in found]


def articles(archive: Path) -> dict[tuple[int, int], str]:
    """{(DSAL page, order on that page): the text of the article as DSAL has it}"""
    out = {(number, n): text for number, page in sorted(read_pages(archive).items()) for n, text in enumerate(cut(page), 1)}
    if len(out) != ARTICLES:
        raise SystemExit(f"expected {ARTICLES} articles, found {len(out)}")
    return out


def divide(article: str) -> tuple[str, str]:
    """The Bengali headword and the text of an article."""
    return re.match(r"<hw>(.*?)</hw>.*?</hw>(.*)$", article).groups()
