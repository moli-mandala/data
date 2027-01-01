"""The whole dictionary: every entry of DSAL with its repairs, the printed page, and which entries are one printed entry."""

from __future__ import annotations

import csv
import functools
import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import extract
import headwords
from headwords import Headword
from odia import CONSONANTS, settled
from origins import name_roots
from parse import Entry, read_entry
from refs import Index
from words import Word, words_of

HERE = Path(__file__).parent


@dataclass(slots=True, eq=False)
class Article:
    """An entry of DSAL."""

    page: int                                                      # DSAL's page, and the number of the entry on it
    nth: int
    entry: Entry
    head: Headword
    words: list[Word] = field(default_factory=list)
    body: str = ""                                                 # checksum of what the entry says after its headword, if that is long enough
    long: bool = False
    number: int = 0                                                # place in the book, from 0
    spoken: str = ""                                               # the first word as the printed romanisation reads it, if vowels drop out
    main: "Article | None" = None                                  # DSAL wrote ``X, Y—`` out as two entries: Y points to X
    others: list["Article"] = field(default_factory=list)
    repairs: list[dict] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"p{self.page}:e{self.nth}"

    @property
    def printed(self) -> str:
        return PAGES.name(self.page, self.nth)


# ---------------------------------------------------------------- page numbers

LETTERS = list(CONSONANTS)                                         # 7625-କ, 7625-ଖ … were added between two volumes


class PageNumbers:
    """DSAL counts the lettered pages 7625-କ to 7625-ଡ and 8004-କ to 8004-ଟ, and puts an entry on the page where it ends."""

    def __init__(self, path: Path):
        with path.open(encoding="utf-8") as lines:
            self.earlier = {int(row["page"]): int(row["entries"]) for row in csv.DictReader(lines)}

    @staticmethod
    def label(page: int) -> str:
        from odia import romanise
        if page <= 7624:
            return str(page)
        if page <= 7637:
            return f"7625-{romanise(LETTERS[page - 7625])}"
        if page <= 8017:
            return str(page - 13)
        if page <= 8028:
            return f"8004-{romanise(LETTERS[page - 8018])}"
        return str(page - 24)

    def name(self, page: int, nth: int) -> str:
        return self.label(page - 1 if nth <= self.earlier.get(page, 0) else page)


PAGES = PageNumbers(HERE / "page-breaks.csv")


# ---------------------------------------------------------------- reading

@functools.cache
def corrections() -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    with (HERE / "corrections.csv").open(encoding="utf-8") as lines:
        for row in csv.DictReader(lines):
            out[row["entry"]].append(row)
    return out


def repaired(article_key: str, entry: Entry, repairs: list[dict]) -> None:
    """English words that are right as words but wrong in their sentence."""
    for row in repairs:
        if row["field"] != "english":
            continue
        for block in entry.blocks:
            for sense in block.senses:
                if row["typed"] in sense.english:
                    sense.english = sense.english.replace(row["typed"], row["meant"], 1)
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"{article_key}: {row['typed']!r} is not in the entry")


def spell(article: Article) -> None:
    """The headword as the book has it, and as it is spoken."""
    for row in article.repairs:
        if row["field"] not in ("headword", "spoken"):
            continue
        typed = article.head.words[0] if article.head.words else ""
        if settled(row["typed"]) != typed:
            raise ValueError(f"{article.key}: the headword is {typed}, not {row['typed']}")
        if row["field"] == "headword":
            article.head.words[0] = settled(row["meant"])
        else:
            article.spoken = settled(row["meant"])


def read_page(job: tuple[int, str]) -> list[Article]:
    page, html = job
    out = []
    for nth, markup in enumerate(extract.entries(html), 1):
        entry = read_entry(extract.Raw(page, nth, markup, extract.pieces(markup)))
        article = Article(page, nth, entry, headwords.read(entry.printed, entry.roman))
        article.repairs = corrections().get(article.key, [])
        spell(article)
        repaired(article.key, entry, article.repairs)
        article.words = words_of(entry, article.key)
        said = body(markup)
        article.body, article.long = checksum(said) if len(said) > 12 else "", len(said) > 40
        entry.raw = None                                           # no longer needed, and most of the book's size
        for word in article.words:
            word.article = article
            name_roots(word.found, article.key, (article.head.words or [""])[0])
        out.append(article)
    return out


def checksum(text: str) -> str:
    return hashlib.blake2b(text.encode(), digest_size=12).hexdigest()


def body(markup: str) -> str:
    """What an entry says after its headword."""
    text = re.sub(r"^.*?</hw>\s*(<tr>.*?</tr>)?", "", markup, count=1, flags=re.S)
    return re.sub(r"\s+", "", re.sub(r"<[^>]*>", "", text))


class Book:
    def __init__(self, articles: list[Article]):
        self.articles = articles
        self.by_key: dict[str, Article] = {}
        for number, article in enumerate(articles):
            article.number = number
            self.by_key[article.key] = article
        self.join()
        self.index = Index()
        for article in articles:
            self.index.add(article.number, article.head.words, article.head.roman)

    def join(self) -> None:
        """Entries that repeat the text of the one before under another spelling are one entry of the book."""
        last: Article | None = None
        recent: dict[str, Article] = {}
        for article in self.articles:
            if article.body and last is not None and article.body == last.body:
                article.main = last.main or last
            elif article.long:
                before = recent.get(article.body)
                if (before is not None and article.page - before.page <= 3 and article.head.words and before.head.words
                        and headwords.alike(article.head.words[0], before.head.words[0])):
                    article.main = before.main or before
                recent[article.body] = article
            if article.main is not None:
                article.main.others.append(article)
            last = article


def load(archive: Path) -> Book:
    with Pool() as pool:
        book = Book([article for page in pool.imap(read_page, extract.pages(archive), chunksize=16) for article in page])
    if unknown := set(corrections()) - set(book.by_key):
        raise ValueError(f"corrections for entries that do not exist: {sorted(unknown)[:5]}")
    return book
