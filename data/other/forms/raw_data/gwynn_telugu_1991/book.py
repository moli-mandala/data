"""The dictionary as a whole: every article with its forms, its tree of meanings and the articles that it points to."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import entries
import extract
import render
import spelling
from entries import Meaning
from labels import Relation

KEY = "gwynn1991"
CLAUDE = "claude-opus-5-6"                                         # worked out every link that Gwynn does not state himself


@dataclass
class Node:
    """A meaning with the meanings that Gwynn numbers below it."""

    label: str                      # "", "II", "II 2", "2 i" …
    own: str                        # the last part of the label
    meaning: Meaning
    children: list["Node"] = field(default_factory=list)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


@dataclass(eq=False)
class Word:
    """A word of the dictionary: the one that an article is about, or another that stands beside it in the heading."""

    article: entries.Article
    raw: str
    repairs: list[str]
    forms: list[tuple[str, str]] = field(default_factory=list)       # (roman, Telugu script), the main form first
    unpaired: list[str] = field(default_factory=list)
    root: Node = None
    status: str = ""
    keys: list[str] = field(default_factory=list)                    # rows made from the article
    link: object = None                                              # link.Link: entries of DEDR and DBIA
    loan: object = None                                              # loans.Loan: entries of CDIAL
    parts: list[Word] = field(default_factory=list)                  # the words that a compound is made of
    remarks: list[str] = field(default_factory=list)
    first: Word | None = None                                        # of another word in a heading: the one that the article is about
    others: list[Word] = field(default_factory=list)                 # of that one: the others, which have the same meaning
    elsewhere: dict[str, str] = field(default_factory=dict)          # others that have a row in another article: its page and number
    tail: str = ""                                                   # of another word in a heading: the end of its key

    @property
    def family(self) -> list[Word]:
        first = self.first or self
        return [first, *first.others]

    @property
    def number(self) -> int:
        """1 for the first of the other words in a heading."""
        return self.family.index(self)

    @property
    def place(self) -> tuple[int, int]:
        return self.article.page, self.article.number

    @property
    def key(self) -> str:
        """DSAL's page and the number of the article on it."""
        return f"{KEY}:p{self.article.page}:e{self.article.number}{self.tail}"

    @property
    def main(self) -> str:
        return self.forms[0][0]

    @property
    def homonym(self) -> str:
        """The raised number behind the main form, or behind all the forms."""
        heads = self.article.heads
        return next((h.homonym for h in heads if self.main in spelling.expansions(h.roman)), "") or (heads[-1].homonym if heads else "")

    @property
    def source(self) -> str:
        first = self.first or self
        number = first.homonym.translate(render.SUPERSCRIPT)
        return f"{KEY}[p. {extract.printed_page(*self.place)}, s.v. {re.sub(r'[][;]', '', first.main)}{number}]"

    def nodes(self) -> list[Node]:
        return list(self.root.walk())

    def tags(self) -> list[str]:
        """What the labels say. "3 _pl_. {~ lu}" gives the plural of one meaning and does not make the word a plural."""
        return list(dict.fromkeys(tag for node in self.nodes() for tag in node.meaning.statement.tags
                                  if tag not in ("pl", "sg") or not re.search(r"\d", node.label)))


def tree(meanings: list[Meaning]) -> Node:
    """Meanings I, II … over 1, 2 … over i, ii …"""
    root = Node("", "", Meaning())
    if meanings and not (meanings[0].part or meanings[0].number or meanings[0].item):
        root.meaning, meanings = meanings[0], meanings[1:]
    parts: dict[str, Node] = {"": root}
    numbers: dict[tuple[str, str], Node] = {}
    for meaning in meanings:
        over = parts.get(meaning.part)
        if over is None or (meaning.part and not meaning.number and not meaning.item):
            over = parts[meaning.part] = Node(meaning.part, meaning.part, meaning if not (meaning.number or meaning.item) else Meaning(part=meaning.part))
            root.children.append(over)
            if over.meaning is meaning:
                continue
        if meaning.number:
            sense = numbers.get((meaning.part, meaning.number))
            if sense is None or not meaning.item:
                label = f"{meaning.part} {meaning.number}".strip()
                sense = Node(label, meaning.number, meaning if not meaning.item else Meaning(meaning.part, meaning.number))
                numbers[meaning.part, meaning.number] = sense
                over.children.append(sense)
                if sense.meaning is meaning:
                    continue
            over = sense
        over.children.append(Node(f"{over.label} {meaning.item}".strip(), meaning.item, meaning))
    if len(root.children) == 1 and root.meaning == Meaning():        # the only meaning needs no number
        only = root.children[0]
        only.label = only.own = ""
        for node in only.walk():
            node.label = node.label if node is only else node.label.removeprefix(only.meaning.part or only.meaning.number).strip()
        return only
    return root


class Book:
    def __init__(self, words: list[Word], editorial: dict[tuple[int, int, str], str] | None = None):
        self.editorial, self.used = editorial or {}, set()
        self.left_out = [word for word in words if self.decision(word, "kind") == "none"]
        self.by_place = {word.place: word for word in words if word not in self.left_out}
        self.index: dict[str, list[Word]] = defaultdict(list)
        for word in self.left_out:
            word.status = "left out"
        for word in self.by_place.values():
            self._forms(word)
            word.root = tree(word.article.meanings)
            self._others(word)
        self.words = [one for word in self.by_place.values() for one in word.family]
        for word in self.words:
            for roman, _ in word.forms:
                if word not in self.index[plain_form(roman)]:
                    self.index[plain_form(roman)].append(word)

    def decision(self, word: Word, name: str) -> str | None:
        """What editorial.csv says about one field of an article; "parent 1" is for the first of the other words in its heading."""
        name = f"{name} {word.number}" if word.first else name
        value = self.editorial.get((*word.place, name))
        if value is not None:
            self.used.add((*word.place, name))
        return value

    def _others(self, word: Word) -> None:
        """Set the words of a heading apart that are no spellings of its first word: {garbhiNi} beside {garbhawati}.

        The decision "words" names them, each with its spellings ("a/b|c"). "c=401.12" is a word whose row in that article
        is enough. A word can also stand inside the article, beside one of the meanings: "(also {dhruwiiya})".
        "key 1" keeps the key that the first of them had before it was set apart, because permanent IDs hang on the keys.
        """
        inside = [(clean(form), "") for node in word.nodes() for reference in node.meaning.references for form, _ in reference.words]
        for item in filter(None, (self.decision(word, "words") or "").split("|")):
            named, _, place = item.partition("=")
            forms = [pair for form in named.split("/") for pair in dict.fromkeys(word.forms + inside) if pair[0] == form]
            word.forms = [pair for pair in word.forms if pair not in forms]
            if len(forms) != named.count("/") + 1 or not word.forms:
                raise SystemExit(f"editorial.csv divides the heading of {word.place} in a wrong way: {item}")
            if place:
                word.elsewhere[named] = place
            else:
                word.others.append(other := Word(word.article, word.raw, [], forms, root=word.root, first=word))
                other.tail = ":" + (self.decision(other, "key") or f"synonym:{other.number}")

    def _forms(self, word: Word) -> None:
        fixed = self.decision(word, "forms")
        if fixed is not None:
            word.forms = [tuple(item.split("=", 1)) if "=" in item else (item, "") for item in fixed.split("|")]
            return
        romans = [clean(form) for head in word.article.heads for form in spelling.expansions(head.roman)]
        scripts = [clean(form) for text in word.article.script for form in spelling.expansions(text.replace("/", ","))]
        scripts = [form for text in scripts for form in re.split(r"\s*,\s*", text)]
        romans, scripts = (list(dict.fromkeys(filter(None, forms))) for forms in (romans, scripts))
        pairs, left, unmatched = spelling.pair(romans, scripts)
        # "T[h]aaLaaT[h]ooLii" means two words, not four: the script says which.
        several = {clean(form) for head in word.article.heads if head.roman.count("[") > 1 for form in spelling.expansions(head.roman)}
        if any(roman in several for roman, _ in pairs):
            left = [form for form in left if form not in several]
        if len(left) == len(unmatched):                             # a misprint on either side: keep the order
            rest = iter(left)
            pairs = [(roman or next(rest), script) for roman, script in pairs]
        else:
            pairs = [(roman, script) for roman, script in pairs if roman] + [(roman, "") for roman in left]
            pairs = pairs or [(spelling.roman(script), script) for script in unmatched]
        word.unpaired = unmatched
        word.forms = pairs

    def find(self, form: str, homonym: str = "", but: Word | None = None) -> list[Word]:
        """The articles headed by a word that Gwynn points to."""
        for spelled in dict.fromkeys([form, *spelling.expansions(form), form + "m", form.removesuffix("m")]):
            found = [word for word in self.index.get(plain_form(spelled), []) if not but or word.article is not but.article]
            if homonym:
                numbered = [word for word in found if homonym in word.homonym.split(",") or
                            any(homonym in head.homonym.split(",") for head in word.article.heads if spelled in spelling.expansions(head.roman))]
                found = numbered or found
            if found:
                return found
        return []


def clean(form: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[!?.]+", "", re.sub(r"(?<=\w)\.\s*(?=\w)", " ", form))).strip(" ,-")


def plain_form(form: str) -> str:
    return re.sub(r"[\s\-!?.,'’]", "", form)


def skeleton(form: str) -> str:
    """The consonants of a word without length, aspiration and voicing."""
    text = re.sub(r"[aeiouEṛṝy]+", "", plain_form(form).replace("ch", "c")).lower().replace("h", "").replace("ś", "s")
    return re.sub(r"(.)\1+", r"\1", text.translate(str.maketrans("gjdbvñŋ", "kctpwnn")))


def alike(first: str, second: str) -> float:
    """How much two forms look like spellings of one word, from 0 to 1."""
    letters = SequenceMatcher(None, plain_form(first), plain_form(second), False).ratio()
    bones = SequenceMatcher(None, skeleton(first), skeleton(second), False).ratio()
    return max(letters, (letters + bones) / 2)


def relations(word: Word) -> list[tuple[Node, Relation]]:
    return [(node, relation) for node in word.nodes() for relation in node.meaning.statement.relations]
