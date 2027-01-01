"""DSAL's saved pages of McGregor's Hindi dictionary, cut into articles, with the repairs of corrections.csv and slips.csv.

The pages stay out of the repository: Oxford University Press holds the rights, and the permission that the project has is
for its own use of DSAL's text."""
from __future__ import annotations

import collections
import csv
import re
import tarfile
import unicodedata as U
from dataclasses import dataclass
from pathlib import Path

ARTICLE = re.compile(r"(?s)<div>\s*(.*?)\s*</div>")
LIGATURE = re.compile("([टठडढ])य(?!न)")                # DSAL has टय for ट्य in नाटय, दंडय (उड्डयन is right), and always सहस्त्र
START, END = "rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular"


@dataclass(frozen=True)
class Raw:
    page: int
    entry: str                                        # its number on DSAL's page; "7b" for one that DSAL ran into number 7
    html: str


def saved(archive: Path) -> dict[int, str]:
    """{page: its text} from the archive of saved pages (00001.html …)."""
    with tarfile.open(archive, "r:xz") as pages:
        return {int(Path(member.name).stem): pages.extractfile(member).read().decode("utf-8") for member in pages
                if Path(member.name).stem.isdigit()}


def corrections(path: Path) -> dict[tuple[int, int], list[tuple[str, str]]]:
    out = collections.defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[int(row["Page"]), int(row["Entry"])].append((row["Find"], row["Replace"]))
    return out


def slips(path: Path) -> dict[tuple[int, str], list[tuple[str, str]]]:
    """The words, Hindi and English, that DSAL has mistyped inside its articles: {(page, entry): [(word, the right one)]}."""
    out = collections.defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[int(row["Page"]), row["Entry"]].append((row["Word"], row["Right"]))
    return out


def respell(text: str, where: str, words: list[tuple[str, str]]) -> str:
    for wrong, right in words:
        text, n = re.subn(rf"(?<![\wऀ-ॿ]){re.escape(wrong)}(?![\wऀ-ॿ])", right, text)
        assert n, f"slips.csv: {where} has no {wrong}"
    return text


def articles(pages: dict[int, str], repairs: dict[tuple[int, int], list[tuple[str, str]]], words: dict[tuple[int, str], list[tuple[str, str]]] | None = None) -> list[Raw]:
    out, waiting, words = [], dict(repairs), dict(words or {})
    for page, text in sorted(pages.items()):
        body = text[text.find(START) + len(START) + 6:]
        body = body[:body.find(END)]
        for number, found in enumerate(ARTICLE.finditer(body), 1):
            html = re.sub(r"\s+", " ", U.normalize("NFC", found[1]))
            for find, put in waiting.pop((page, number), []):
                if find == "*":                        # an article that is a piece of the one before it
                    html = put
                    continue
                assert html.count(find) == 1, f"corrections.csv: page {page}, entry {number}: {find!r} stands there {html.count(find)} times"
                html = html.replace(find, put)
            html = re.sub("[\u200b-\u200d]|(?<=\u094d)[*](?=[क-ह])", "", LIGATURE.sub("\\1\u094dय", html)).replace("सहस्त्र", "सहस्र")
            html = re.sub("(?<=[ऀ-ॿ]):(?=[ऀ-ॿ-])", "ः", html)                                      # वक्ष:स्थल
            for i, part in enumerate(re.split(r"(?=<hw>)", html)[1:]):
                name = f"{number}{' bcd'[i].strip()}"
                out.append(Raw(page, name, respell(part.strip(), f"page {page}, entry {name}", words.pop((page, name), []))))
    assert not waiting, f"corrections.csv names articles that do not exist: {sorted(waiting)[:5]}"
    assert not words, f"slips.csv names articles that do not exist: {sorted(words)[:5]}"
    return out
