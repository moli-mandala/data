"""Words that the book explains as a form of another word: "feminine of Kamāra", "the causative form of Jhāṛibā".

Such a remark is no meaning. It goes to the notes, and a word of which the book says nothing else takes the meaning of the other one.
"""

from __future__ import annotations

import csv
import difflib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import english
from headwords import letters
from odia import printed, readable
from refs import exact
from words import Word

if TYPE_CHECKING:
    from book import Book

LABELS = {"feminine": "f. of", "masculine": "m. of", "causative": "caus. of", "passive": "pass. of", "other": "="}
CLASSES = {"feminine": {"noun", "adj", "proper-noun"}, "masculine": {"noun", "adj", "proper-noun"}, "causative": {"verb"}, "passive": {"verb"}}
NAME = r"(?!(?:an?|the|all|of|to|or|and|added|root|verbs?|words?)\b)[^\W\d_][\w\u0300-\u036f']*"
SAID = (r"(?:the |an? )?(?P<kind>feminine|fem\.|masculine|causative|passive)(?: and transitive)?(?: form| voice| gender| use)?(?: of| form)(?: the)?(?: verb| word| root| adjective| Persian suffix)?[\s\"'‘(]*"
        rf"(?P<name>{NAME}(?:[ -]{NAME}){{0,2}}?)[\"'’).]*(?: root)?(?: (?:or|and) [\"'‘]*{NAME}[\"'’]*)?")
SHAPES = [re.compile(shape, re.I) for shape in (
    rf"\({SAID}\)\.? (?P<rest>.+)", rf"(?P<rest>.+) \({SAID}\)", rf"{SAID}[,.]? (?P<rest>to .+?)[\"'’]?", rf"{SAID} \((?P<rest>[^()]+)\)",
    rf"\(?{SAID}\)?\.?(?: \(See\))?", rf"{SAID}, (?P<rest>.+)", r"(?:the )?(?P<kind>causative) form of the (?P<name>verb) (?P<rest>to .+)")]
GENITIVE = re.compile(r"([^;,।:()\[\]]+?)(?:[\s-]*(?:କ୍ରିୟା|ଧାତୁ|ଶବ୍ଦ|ପଦ))?ର[\s-]*(?:ଣିଜନ୍ତ|ପ୍ରୟୋଜକ|ପ୍ରେରଣାର୍ଥକ|ସ୍ତ୍ରୀ|ପୁଂ|ପୁଲିଂ|କର୍ମ ?ବାଚ୍ୟ|ଅନ୍ୟ ?ରୂପ)")      # "ଝାଡ଼ିବା କ୍ରିୟାର ଣିଜନ୍ତ ରୂପ"
OTHER = re.compile(rf"(?:another|the other|(?:an?|the alternative)(?= \w+ of the word)) (?:form|spelling|pronunciation) of (?:the word )?[\"'‘]?(?P<name>{NAME}(?:[ -]{NAME}){{0,2}})[\"'’]?\.?(?: \([^()]+\))?", re.I)
LABEL = re.compile(r"\((?!an? |the |one's |[a-z ]*person)[^()]*\) ")       # "(slang) to strike", but not "(a cow) to give milk"
WEAK = set("the and one who which that with for from being having person woman man kind name female male feminine causative form passive voice cause something thing used see".split())


def remark(sense: str) -> tuple[str, str, str] | None:
    """What kind of form a sense calls its word, the name of the other word, and what else the sense says."""
    for shape in SHAPES:
        if found := shape.fullmatch(sense.strip()):
            rest = (found["rest"] or "") if "rest" in shape.groupindex else ""
            return found["kind"].lower().replace("fem.", "feminine"), found["name"].strip("'"), rest[:1].lower() + rest[1:] if rest.startswith("To ") else rest
    if found := OTHER.fullmatch(sense.strip()):
        return "other", found["name"].strip("'"), ""
    return None


def plain(name: str) -> str:
    """A printed name as it stands in our meanings, without capitals: Ṡweta and Śweta are one."""
    for sign, letter in (("RH", "ṛh"), ("R", "ṛ"), ("E", "ai"), ("O", "au"), ("J", "j")):
        name = name.replace(sign, letter)                          # the letters of ``printed``
    return letters(readable(name).lower())


def caused(gloss: str) -> str:
    """The meaning of a causative from the first two senses of its verb: "to sink, to go down" gives "to cause to sink, to cause to go down"."""
    out = []
    for sense in gloss.split("; "):
        label = found[0] if (found := LABEL.match(sense)) else ""
        words = re.split(r", (?=to )(?![^()]*\))", sense[len(label):])[:2]
        if re.match(r"(?:\([^()]*\) )?to ", words[0]):
            out.append(label + ", ".join(re.sub(r"^(\([^()]*\) )?to (?!cause\b)", lambda m: f"to cause {m[1] or ''}to ", word) for word in words))
    return "; ".join(list(dict.fromkeys(out))[:2])


def shared(one: Word, other: Word) -> bool:
    """Whether the two meanings have a word in common."""
    a, b = ({w for w in re.findall(r"[a-z]{4,}", word.gloss.lower())} - WEAK for word in (one, other))
    return bool(a & b)


def names(text: str) -> set[str]:
    """The words that a printed definition calls its word a form of."""
    senses = english.finished(readable(english.meaning([("", text)]))).split("; ") if text else []
    return {plain(found[1].lower()) for sense in senses if (found := remark(sense))}


def alike(one: str, other: str) -> bool:
    """Whether two names are spellings of one: "deĩbā" and the misprint "deiñbā", but not "prabha" and "taṛitaprabha"."""
    one, other = ("".join(c for c in unicodedata.normalize("NFD", name) if not unicodedata.combining(c)) for name in (one, other))
    return 3 * len(one) > 2 * len(other) and difflib.SequenceMatcher(None, one, other).ratio() > 0.6


class Bases:
    """Finds the word that another one is a form of."""

    def __init__(self, book: Book, by_eye: dict[tuple[str, str], str]):
        self.book, self.by_eye = book, by_eye
        self.by_name: dict[str, list[int]] = defaultdict(list)
        self.by_head: dict[str, list[int]] = defaultdict(list)
        for article in book.articles:
            for head in article.head.words:
                self.by_head[exact(head)].append(article.number)
            if article.head.words:
                for name in {plain(printed(article.head.words[0])), plain(article.head.roman.lower())} - {""}:
                    self.by_name[name].append(article.number)
        with (Path(__file__).parent / "links.csv").open(encoding="utf-8") as lines:
            self.decided = {row["entry"]: row["etymon"] for row in csv.DictReader(lines) if row["kind"] == "derived"}

    def at(self, key: str) -> Word:
        page, nth, *homonym = key.split(":")
        return self.book.by_key[f"{page}:{nth}"].words[int(homonym[1]) if homonym else 0]

    def in_odia(self, word: Word, name: str) -> list[int]:
        """The entries whose headword the Odia definition names as the other word. It is more reliable than the name in Latin letters."""
        senses = [sense for block in word.blocks for sense in block.senses]
        out = []
        for sense in [sense for sense in senses if name in names(sense.english)] or senses:
            for found in GENITIVE.finditer(re.sub("[‘’'\"]", "", sense.odia)):
                words = found[1].split()
                for form in (" ".join(words[n:]) + end for n in range(len(words)) for end in ("", "ର")):
                    if alike(plain(printed(form)), name):
                        out += self.by_head.get(exact(form), [])
        return out

    def best(self, word: Word, kind: str, name: str, numbers: list[int]) -> Word | None:
        """Of several entries the one with that very name, the one that lists this form or shares a word of the meaning, else the first."""
        own, heads, ranked = word.article.main or word.article, {exact(w) for w in word.article.head.words}, []
        for number in numbers:
            article = self.book.articles[number]
            if (article.main or article) is own:
                continue
            lists = any(exact(r.form) in heads for r in article.entry.relations)
            for other in (article.main or article).words:
                if kind == "other" or CLASSES[kind] & set(other.classes) or not other.classes:
                    ranked.append(((number not in self.by_name.get(name, ()), not lists, not shared(word, other), kind == "feminine" and not {"m", "adj"} & set(other.classes),
                                    article.main is not None, other.nth, abs(number - own.number), number), other))
        return min(ranked, key=lambda item: item[0])[1] if ranked else None

    def find(self, word: Word, kind: str, name: str, alone: bool) -> Word | None:
        """The word that a remark names: as decided by reading, else by the Odia definition, by the link to its base, or by the name in Latin letters."""
        own, name = word.article.main or word.article, plain(name.lower())
        if means := self.by_eye.get((own.key, name)):
            return self.at(means)
        if base := self.best(word, kind, name, self.in_odia(word, name)):
            return base
        numbers = self.by_name.get(name, [])
        if link := self.decided.get(own.key + (f":homonym:{word.nth}" if word.nth else "")):
            base = self.at(link)
            if alone or not numbers or base.article.number in numbers:
                return base
        return self.best(word, kind, name, numbers)
