"""The articles of Macdonell's dictionary from Cologne's text (md.txt in mdtxt.zip), with the repairs of corrections.csv.

The zip stays out of the repository. Cologne offers it under the licence CC BY-NC-SA 3.0."""
from __future__ import annotations

import collections
import csv
import io
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ARTICLE = re.compile(r"(?s)<L>([\d.]+)<pc>(\d+)-[a-e]?\d<k1>(.*?)<k2>.*?(?:<h>(\S+?))?\n(.*?)<LEND>")
EDITED = re.compile(r"(?s)\{\{(.*?)->(.*?)\|\|.*?\}\}")                 # Cologne's own corrections: {{old->new||date|who|why}}
MARK = re.compile(r"(?s)\{#(?P<nagari>.*?)#\}|\{@(?P<bold>.*?)@\}|\{%(?P<italic>.*?)%\}|\[Page(?P<page>\d+)[a-e]?-[a-e]?\d\]"
                  r"|<(?P<tag>hom|lex|ab|cl|ls|lang|per|bot|zoo|gk|lat|fr)(?: [^>]*)?>(?P<inner>.*?)</(?P=tag)>|(?P<text>[^{<\[]+|\[)")
LINE = re.compile(r"\s*\n\s*🞄?\s*|\s*🞄\s*")                            # a line of the print ends here


@dataclass
class Article:
    number: str                                        # Cologne's number of the article
    page: int
    key: str                                           # the headword in SLP1
    homonym: str
    marks: list[tuple[str, str]] = field(default_factory=list)          # (kind, text): nagari, bold, italic, text, page, lex, ab …


INSIDE = re.compile(r"\[Page(\d+)[a-e]?-[a-e]?\d\] ?")


def corrections(path: Path) -> dict[str, list[tuple[str, str]]]:
    out = collections.defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["Article"]].append((row["Find"], row["Replace"]))
    return out


EXPLAINED = re.compile(r'<ab n="([^"]+)">([^<]*)</ab>')               # Cologne explains some short forms on the spot: <ab n="North">N.</ab>
COMPASS = re.compile("(?:North|South|East|West)(?:-(?:East|West))?")


def text(archive: Path) -> str:
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith("md.txt"))
        whole = io.TextIOWrapper(z.open(name), encoding="utf-8", newline="").read().replace("\r\n", "\n")
    whole = whole.replace("<ab>impl.</ab>", "<ab>imps.</ab>")           # two short forms of the book for ‹impersonal›
    whole = EXPLAINED.sub(lambda m: m[1].lower() if COMPASS.fullmatch(m[1]) else {"centum": "cent", "???": m[2]}.get(m[1], m[1]), whole)
    return re.sub(r"ł|(?<![kK])ḷ", "ḻ", whole)          # Cologne writes the consonant like the vowel of kḷp, or with a stroke


def marked(body: str) -> list[tuple[str, str]]:
    out, at = [], 0
    while at < len(body):
        m = MARK.match(body, at)
        assert m, f"unknown mark: {body[at:at + 60]!r}"
        at = m.end()
        if m["tag"]:
            out.append((m["tag"], m["inner"]))
        elif m["text"] is not None:
            if out and out[-1][0] == "text":
                out[-1] = ("text", out[-1][1] + m["text"])
            else:
                out.append(("text", m["text"]))
        else:
            kind = m.lastgroup
            for i, piece in enumerate(INSIDE.split(m[kind])):        # a page that ends inside of italics
                if piece.strip() or i == 0:
                    out.append(("page" if i % 2 else kind, piece))
    return out


def additions(path: Path = Path(__file__).with_name("additions.csv")) -> list[tuple[str, ...]]:
    """articles of the book that Cologne's text leaves out; Number says between which of its articles they stand"""
    with path.open(encoding="utf-8", newline="") as handle:
        return [(r["Number"], r["Page"], r["Key"], r["Homonym"], r["Text"]) for r in csv.DictReader(handle)]


def articles(whole: str, repairs: dict[str, list[tuple[str, str]]]) -> list[Article]:
    out, waiting, more = [], dict(repairs), {a[0]: a for a in additions()}
    found = ARTICLE.findall(EDITED.sub(r"\2", whole))
    assert not more.keys() & {a[0] for a in found}
    place = {a[0]: i for i, a in enumerate(found)}
    for number in sorted(more, key=float, reverse=True):                # after the article with the whole number
        found.insert(place[number.split(".")[0]] + 1, more[number])
    for number, page, key, homonym, body in found:
        body = LINE.sub(" ", body).strip()
        for find, replace in waiting.pop(number, ()):
            if find == "*":                            # the whole article
                body = replace
                continue
            assert body.count(find) == 1, f"corrections.csv: article {number} has {body.count(find)} times {find!r}"
            body = body.replace(find, replace)
        if body:
            out.append(Article(number, int(page), key, homonym, marked(body)))
    assert not waiting, f"corrections.csv names articles that are not there: {sorted(waiting)}"
    return out
