"""DSAL's text of the dictionary, brought back to what the book prints as far as that can be told without page images.

``repair`` undoes what the typists did everywhere: the letter ৱ typed as ব and the vowel sign ৃ typed as ৱ, স্থ as স্হ,
stray blanks before a virama. The rest is in four tables beside this file:

    headwords.csv     the headwords whose spelling had to be decided or corrected, with the evidence; + where the top
                      of a page goes on with the article before it, - where an article was typed twice
    words.csv         every other word of the text in which a typed ব stands for the printed ৱ
    english.csv       misspelled words of the English, corrected wherever they stand
    corrections.csv   single passages: brackets, labels and stops out of place, lost headwords
"""

from __future__ import annotations

import csv
import re
import tarfile
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from script import single

HERE = Path(__file__).resolve().parent
START, END = "rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular"        # around the entries of a DSAL page
MESSAGES = re.compile(r"Please click next to see digital content for this page\.|--> 'NoneType' object has no attribute 'group'")
AS = "\u0980-\u09ff"
GLOSS = re.compile("<eng>(.*?)</eng>", re.S)
TOKEN = re.compile("[\u0980-\u09e5\u09f0\u09f1]+(?:'[\u0980-\u09e5\u09f0\u09f1]+)*'?")


@dataclass
class Article:
    page: int                       # printed page, the same as DSAL's
    number: int                     # its place on DSAL's page
    part: str                       # "", or "b", "c" … for a headword that was typed into the article before it
    typed: str                      # the headword as DSAL has it
    heads: list[str]                # the headword and its further spellings, corrected
    body: str                       # the rest, corrected; ব and ৱ are still one letter, see ``printed``
    evidence: str = ""              # what decided the spelling of the headword
    raw: str = ""                   # the rest as DSAL sends it; empty for a headword that was typed into the article before it
    changes: list[dict[str, str]] = field(default_factory=list)       # the rows of corrections.csv that apply

    @property
    def key(self) -> str:
        return f"p{self.page}:e{self.number}{self.part}"


@dataclass
class Fragment:
    """An entry of DSAL's pages that is no article of the book."""

    page: int
    number: int
    typed: str
    raw: str
    status: str
    evidence: str
    changes: list[dict[str, str]]


def repair(text: str) -> str:
    """The mistakes that run through the whole text. ব is left as it is: whether ৱ is meant is decided word by word."""
    text = single(text).replace("\u09bc", "")                                     # a dot that is not under ড, ঢ or য: ব়ড়ৱানল
    text = re.sub(" +্", "্", text)                                              # ক ্ষ → ক্ষ
    text = text.replace("ৱ", "ৃ")
    text = text.replace("স্হ", "স্থ").replace("ন্হ", "ন্থ").replace("স্ত্ত", "স্তু").replace("ন্ত্ত", "ন্তু")
    text = re.sub("(?<!ঈ)ৰ্ষ্য", "ৰ্য্য", text)
    text = text.replace("[সং.[", "[সং.] ")
    text = re.sub(r"<\s*(/?)\s*(eng|b|i)\s*>", lambda tag: f"<{tag.group(1)}{tag.group(2).lower()}>", text, flags=re.I)     # </enG>, <b >
    text = GLOSS.sub(lambda gloss: re.sub("</?b>", "", gloss.group(0)), text)
    return re.sub(rf"\[([{AS}]{{1,6}}\.)\]\s*([^\[\]<>]{{1,45}})\]", r"[\1 \2]", text)          # [সং.] গো-শালা] → [সং. গো-শালা]


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@lru_cache(maxsize=None)
def words() -> dict[str, str]:
    return {row["typed"]: row["printed"] for row in table("words.csv")}


def printed(text: str) -> str:
    """A passage with ৱ in the places where the book has it."""
    return TOKEN.sub(lambda found: words().get(found.group(0), found.group(0)), text)


@lru_cache(maxsize=None)
def _english() -> tuple[re.Pattern[str], dict[str, str]]:
    rows = {row["typed"]: row["corrected"] for row in table("english.csv")}
    letters = "A-Za-z\u00c0-\u024f\u0300-\u036f\u1e00-\u1eff"
    return re.compile(rf"(?<![{letters}])(?:{'|'.join(sorted(map(re.escape, rows), key=len, reverse=True))})(?![{letters}])"), rows


def english(text: str) -> str:
    """An English gloss with its spelling corrected and its spaces in order."""
    text = re.sub(r"(?<=[A-Za-z])- (?=[a-z])", "-", " ".join(text.split()))          # broken at the end of a line
    text = re.sub("[\u0307\u0323]", "", text)                                      # stray dots over and under a letter
    text = re.sub(r",(?=;)", "", re.sub(r"\s+([;:,)])", r"\1", text)).replace("( ", "(")
    text = re.sub(r"([a-z)])([;,])(?=[A-Za-z(])", r"\1\2 ", text)
    pattern, rows = _english()
    return pattern.sub(lambda found: rows[found.group(0)], text)


def cut(html: str) -> list[tuple[str, str]]:
    """``(headword, rest)`` for every entry of a page as DSAL sends it."""
    html = MESSAGES.sub("", html)
    start = html.index(START)
    before, *entries = re.split("(?=<hw>)", html[start + len(START) + 2:html.index(END, start)])
    if re.sub(r"<[^>]*>?|\s", "", before):
        raise ValueError(f"text before the first headword: {before}")
    out = []
    for entry in entries:
        typed, rest = re.match(r"<hw>(.*?)</hw>\s*(.*)$", entry, re.S).groups()
        body, *tail = rest.split("</div>")
        if re.sub(r"<[^>]*>?|\s", "", "".join(tail)):
            raise ValueError(f"text after the end of {typed}: {tail}")
        out.append((typed, body.split("</hw>", 1)[-1].replace("</span>", "").strip()))
    return out


def pages(archive: Path):
    """``(page, html)`` in the order of the pages, from the saved copy of DSAL's pages."""
    with tarfile.open(archive) as files:
        members = {int(re.search(r"(\d+)\.html$", m.name).group(1)): m for m in files.getmembers() if m.name.endswith(".html")}
        for page in sorted(members):
            yield page, files.extractfile(members[page]).read().decode("utf-8")


def articles(archive: Path, fragments: list[Fragment] | None = None) -> list[Article]:
    """Every article of the book, corrected. ``fragments`` takes up the entries of DSAL's pages that are none."""
    heads = {(row["page"], row["entry"]): row for row in table("headwords.csv")}
    fixes = defaultdict(list)
    for row in table("corrections.csv"):
        fixes[row["page"], row["entry"]].append(row)
    out, fragments = [], [] if fragments is None else fragments
    for page, html in pages(archive):
        for number, (typed, raw) in enumerate(cut(html), 1):
            place = (str(page), str(number))
            body, changes = repair(raw), fixes.pop(place, [])
            for row in changes:
                if body.count(row["typed"]) != 1:
                    raise ValueError(f"corrections.csv, page {page}, entry {number}: {row['typed']!r} is not there once")
                body = body.replace(row["typed"], row["corrected"])
            body = GLOSS.sub(lambda gloss: f"<eng>{english(gloss.group(1))}</eng>", body.replace("<?>", ""))    # <?>: DSAL's sign for a lost letter
            row = heads.pop(place, None)
            if row and row["headwords"] == "-":
                fragments.append(Fragment(page, number, typed, raw, "typed twice", row["evidence"], changes))
                continue
            if row and row["headwords"] == "+":          # cut in two by the end of a page
                out[-1].body = f"{out[-1].body} {body.strip()}"
                fragments.append(Fragment(page, number, typed, raw, f"goes on with {out[-1].key}", row["evidence"], changes))
                continue
            spellings = row["headwords"].split("|") if row else [w for w in re.split(r"\s*[,;]\s*", repair(typed).strip()) if w]
            first, *lost = re.split("<hw>", body)
            out.append(Article(page, number, "", typed, list(dict.fromkeys(spellings)), first.strip(), row["evidence"] if row else "", raw, changes))
            for letter, piece in zip("bcdefgh", lost):
                head, rest = piece.split("</hw>", 1)
                out.append(Article(page, number, letter, head, re.split(r"\s*[,;]\s*", printed(head)), rest.strip(), "typed into the article before it"))
    if heads or fixes:
        raise ValueError(f"no such entry: {[*heads, *fixes][:5]}")
    return out
