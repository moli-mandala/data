"""Cut DSAL's 574 pages of Gwynn's dictionary into articles."""

from __future__ import annotations

import hashlib
import re
import tarfile
from pathlib import Path

ARCHIVE_SHA256 = "c21d5d26dd68352b4a5b5caa77564f33ff7b8d52f69745e29d20abf9e6be5cc5"
PAGES = 574
ARTICLES = 27_674
# DSAL lists an article that runs over the end of a page on the later page. The first article of these pages begins
# on the page before (found by comparing DSAL's text with a machine reading of the page images, and read there).
BEGUN_BEFORE = frozenset(map(int, """
    3 6 11 15 35 48 60 64 66 67 75 78 88 90 93 94 95 110 126 144 166 194 195 197 206 222 266 268 279 298 308 314 319 327 329
    351 358 359 367 375 378 396 411 417 426 428 429 472 478 494 498 507 515 524 526 528 531 534 535 539 540 547
""".split()))
START = "rounded shadow px-4 py-3'>"
END = "container mb-3 roboto_slab_regular"
SPACE = re.compile(r"\s+")


def pages(archive: Path) -> dict[int, str]:
    """Page number → HTML. DSAL's page numbers are the printed ones; see also BEGUN_BEFORE."""
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        raise SystemExit(f"{archive} is not the archive this import was made from (sha256 {digest})")
    found = {}
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            name = re.fullmatch(r"(?:.*/)?(\d{5})\.html", member.name)
            if name:
                found[int(name.group(1))] = tar.extractfile(member).read().decode("utf-8")
    if sorted(found) != list(range(1, PAGES + 1)):
        raise SystemExit(f"{archive} does not hold pages 1 to {PAGES}")
    return found


def articles(archive: Path) -> dict[tuple[int, int], tuple[str, str]]:
    """(page, number on the page) → (headword cell, body), both with DSAL's markup and single spaces."""
    out = {}
    for page, html in sorted(pages(archive).items()):
        start = html.index(START) + len(START)
        text = html[start:html.index(END, start)]
        before, *parts = re.split(r"(?=<hw>)", text)
        assert not re.sub(r"<[^>]*>|\s", "", before), f"text before the first headword of page {page}"
        for number, part in enumerate(parts, 1):
            head, body = re.fullmatch(r"<hw>(.*?)</hw>(.*)", part, re.S).groups()
            body = SPACE.sub(" ", body.split("</div>")[0]).strip()
            assert body.endswith("</span>"), (page, number)
            out[page, number] = SPACE.sub(" ", head).strip(), body.removesuffix("</span>").strip()
    assert len(out) == ARTICLES, len(out)
    return out


def printed_page(page: int, number: float) -> int:
    """The printed page on which an article begins."""
    return page - 1 if number == 1 and page in BEGUN_BEFORE else page
