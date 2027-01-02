"""Cut DSAL's pages of Praharaj's dictionary into entries, and an entry into its printed pieces."""

from __future__ import annotations

import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

ARCHIVE_SHA256 = "10010996a7416496daf7c2a7d9319a9da62aa5113f4c44f9942eef53a4479b6b"
PAGES = 9272

TOKEN = re.compile(r"<[^<>]*>|<[^<>]*$|<(?=<)|[^<]+")
NAME = re.compile(r"</?\s*([A-Za-z0-9]+)")
# DSAL's own slips in the tags, by what they were meant to be
TAG_SLIPS = {"</s ense>": "</sense>", "< /sense>": "</sense>", "< /or>": "</or>", "</ramGrp>": "</gramGrp>"}


@dataclass(slots=True)
class Piece:
    """A run of text with the place it stands in."""

    place: str  # hw, roman, syn, gender, before, head, sense, verse
    script: str  # or (Odia), be, d (other scripts, by DSAL's tag), number, label (inside <curly>), text
    text: str
    block: int  # 0 before the first word-class block, then 1, 2 …
    fresh: bool = False  # the first of a printed paragraph


@dataclass(slots=True)
class Raw:
    page: int
    number: int
    markup: str
    pieces: list[Piece] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"p{self.page}:e{self.number}"


def pages(archive: Path):
    """(page number, html) of every page in the archive, in order."""
    with tarfile.open(archive) as bundle:
        members = sorted((m for m in bundle.getmembers() if m.isfile() and m.name.endswith(".html")), key=lambda m: m.name)
        for member in members:
            page = int(re.search(r"(\d+)\.html$", member.name).group(1))
            yield page, bundle.extractfile(member).read().decode("utf-8")


def entries(html: str) -> list[str]:
    start = html.index("rounded shadow px-4 py-3")
    end = html.index("container mb-3 roboto_slab_regular", start)
    return [m.group(1) for m in re.finditer(r"<entry>(.*?)</entry>", html[start:end], re.S)]


SEVERAL = re.compile(r"(?:[\s(.—–-]|<nmb>)*(\d{1,2}(?:(?:\s|[,;&()—–-]|</?nmb>|&amp;|ଓ|ଏବଂ|ବା|ଠାରୁ|and|to)+\d{1,2})+)(?:\s|[&,.)]|</nmb>)*(?=\(\s*(?:ଦେଖ|[Ss]ee))")


def several(match: re.Match) -> str:
    """The numbers of a reference to several senses as one word: ``ହରିଜନ୍ମ (3) ଓ (4) (ଦେଖ)`` → ``ହରିଜନ୍ମ 3+4 (ଦେଖ)``."""
    numbers: list[int] = []
    upto = False
    for token in re.findall(r"\d+|[—–-]|to|ଠାରୁ", match.group(1)):
        if token.isdigit():
            numbers += range(numbers[-1] + 1, int(token) + 1) if upto else [int(token)]
        upto = not token.isdigit()
    return f" {'+'.join(map(str, dict.fromkeys(numbers)))} "


def pieces(markup: str) -> list[Piece]:
    """Read the markup as a flat run of pieces; unclosed or doubled tags do no harm."""
    out: list[Piece] = []
    place, script, block, paragraph = "before", "text", 0, False
    for match in TOKEN.finditer(SEVERAL.sub(several, re.sub(r"\s+", " ", markup))):
        token = match.group(0)
        if not token.startswith("<"):
            out.append(Piece(place, script, token, block, paragraph and not token.isspace()))
            paragraph = paragraph and token.isspace()
            continue
        token = TAG_SLIPS.get(token, token)
        closing = token.startswith("</")
        named = NAME.match(token)
        name = named.group(1).lower() if named else ""
        if token in ("<?>", "<†>"):
            out.append(Piece(place, script, token, block))
        elif name == "or":
            script = "text" if closing else "or"
        elif name in ("be", "d"):
            script = ("or" if script == "or" else "text") if closing else name
        elif name == "nmb":
            script = "or" if closing else "number"
        elif name == "curly":
            script = "or" if closing else "label"
        elif name == "hw":
            place, script = ("before", "text") if closing else ("hw", "text")
        elif name == "tr" and place != "sense":
            place, script = ("before", "text") if closing else ("roman", "text")
        elif name in ("syn", "gender", "verse"):
            if closing:
                place, script = ("sense" if block else "before"), "text"
            else:
                place, script = name, "text"
        elif name == "gramgrp" and not closing:
            block += 1
            place, script = "head", "text"
        elif name == "sense" and not closing:
            place, script = "sense", "text"
            if not block:
                block = 1
        elif name in ("br", "td", "div"):
            out.append(Piece(place, script, " ", block))
        elif name == "span":
            paragraph = paragraph or not closing
        elif name in ("sense", "gramgrp", "p", "b", "i", "sub", "sup", "tr", "table", "img", "v", "c", "image"):
            pass
        elif re.search("[\u0b00-\u0b7f]", token):
            # text in pointed brackets ("<ସଂକେତ>"), which is no tag
            out.append(Piece(place, script, token.strip("<>"), block))
    return [p for p in out if p.text]
