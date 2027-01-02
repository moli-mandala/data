"""DSAL's pages of a book, and the entries on them."""
from __future__ import annotations

import html
import re
import tarfile
from pathlib import Path
from typing import Iterator

START = re.compile(r"<div class=['\"]container mb-5 rounded shadow px-4 py-3['\"]>")
EMPTY = "Please click next"                          # DSAL's text on a page without a headword


def saved(archive: Path) -> dict[int, str]:
    """{number of the page in its address: html} from the archive of saved pages (00001.html …)."""
    with tarfile.open(archive, "r:xz") as pages:
        found = {int(Path(member.name).stem): pages.extractfile(member).read().decode("utf-8") for member in pages if Path(member.name).stem.isdigit()}
    return dict(sorted(found.items()))


def entries(archive: Path) -> Iterator[tuple[str, int, str]]:
    """(page, number on the page, html) of each entry."""
    for page, text in saved(archive).items():
        start = START.search(text)
        if start is None:
            assert EMPTY in text, f"{archive}: page {page} has neither entries nor DSAL's note that it has none"
            continue
        number = 0
        for part in re.split(r"<div>", text[start.end():].split("<footer")[0])[1:]:
            part = re.sub(r"\s+", " ", part.split("</div>")[0]).strip()
            if part:
                number += 1
                if EMPTY not in part:
                    yield str(page), number, part


def plain(entry: tuple[str, int, str]) -> tuple[str, int, str]:
    """The same with its signs written out (&nbsp; and the like); the reader of Dames's books does that by itself."""
    page, number, text = entry
    return page, number, html.unescape(text).replace("\xa0", " ")
