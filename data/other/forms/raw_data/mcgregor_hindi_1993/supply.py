"""Phrases from which DSAL's text has dropped the headword (McGregor prints "~"): what lacks it, and where it belongs.

‹करना› under ख़ुशामद is ख़ुशामद करना, ‹फ़ौजी› under पोशाक is फ़ौजी पोशाक, ‹झोंपड़ी› under छाना is झोंपड़ी छाना."""
from __future__ import annotations

import collections
import csv
import re
import unicodedata as U
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

N = lambda s: U.normalize("NFC", s)
D = lambda s: U.normalize("NFD", s)
SMALL = set("का की के को में से पर तक ने भी ही तो और या न".split())
AFTER = set("को में से पर तक का ने बाद".split())                   # a phrase of several words that ends in one of these leads up to the headword
DASH = re.compile(r"\s*-\s*(?=(?:से|का|की|के|में|को|पर|नहीं|यह)(?:\s|$))|\s-\s")       # DSAL has "-" for "~": ‹कई-से› under तरह
FINITE = re.compile(r"(?:है|हैं|हूँ|हो|था|थी|थे|थीं|[एूोे]गा|[एे]गे|[एे]गी|होगा|होगी|कीजिए|दीजिए|कि)$")
VERBAL = re.compile(r"(?:ना|ने|नी|कर|के|है|हैं)$")
QUALIFIES = {"adj", "num", "pron"}


@dataclass
class Head:
    """What the position of a headword in a phrase depends on."""
    deva: str
    verb: bool = False
    noun: bool = False                                # a noun, and no adjective too
    postposition: bool = False
    own: dict[str, str] = field(default_factory=dict)                      # its phrases in phrases.csv
    kind: Callable[[str], set[str]] = field(default=lambda w: set())       # the word classes of a Hindi word


def stem(word: str) -> str:
    return re.sub(r"[ािीुूृेैोौंँः्]+$", "", D(word).strip("-"))


def bones(word: str) -> str:
    """The consonants of a word: DSAL often has a vowel wrong, and a compound changes the vowels at its joint."""
    return re.sub("[^क-ह]", "", D(word))


def own(path: Path) -> dict[str, dict[str, str]]:
    """phrases.csv, the phrases that the rules would write out wrongly: {page:entry: {as printed: in full}}."""
    out = collections.defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[f"{row['Page']}:{row['Entry']}"][N(row["Printed"])] = N(row["Full"])
    return dict(out)


def supply(head: Head, phrase: str) -> tuple[str, str]:
    """(the phrase with its headword, the rule that placed it)."""
    word = head.deva.strip("-")
    if not re.search("[ऀ-ॿ]", phrase):
        return phrase, ""
    if DASH.search(phrase):
        return re.sub(r"\s+", " ", DASH.sub(f" {word} ", phrase, count=1)).strip(), "dash"
    words = phrase.split()
    before, after = f"{word} {phrase}", f"{phrase} {word}"
    if head.verb and "," in phrase:                   # ‹घर, झोंपड़ी› under छाना
        return " / ".join(f"{x.strip()} {word}" for x in phrase.split(",")), "verb"
    if head.verb:
        return (phrase, "") if FINITE.search(phrase) else (after, "verb")
    if head.postposition and word in ("बिन", "बिला", "बीच"):
        return before, "first"
    if head.postposition:
        return (before, "first") if words[-1].endswith("ना") or words[0] in SMALL else (after, "postposition")
    if len(words) > 1 and words[-1] in ("का", "की", "के") and head.noun and words[0] not in SMALL:
        return after, "genitive"
    if len(words) > 1 and words[-1] in AFTER and words[0] not in SMALL and (head.noun or words[-1] in ("को", "का")):       # but ‹सतही तौर पर›
        return after, "case"
    if head.noun and words[0] not in SMALL and not VERBAL.search(words[-1]) and QUALIFIES & head.kind(words[0]):
        return after, "qualified"
    return before, "first"
