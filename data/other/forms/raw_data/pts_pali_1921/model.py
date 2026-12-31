"""The articles of the dictionary, the index of their headwords, and how one article hangs on another.

    own          a word with an article of its own
    variant      "Anupa see anūpa", "is spelling for X": another spelling of X
    inflected    "aor. of X": a form of X
    derived      "Acelaka = acela": X with an ending, X's meaning if it has none of its own
    equal        "Ajjhohāra = X": another word with X's meaning
    left out     letters, mere references and readings that the book itself rejects; the audit keeps them
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import body as body_reader
import markup
import pointers
from heading import Form, Heading, distance, fold, read_heading
from labels import whole

KEY = "rhysdavids1921"
RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
SAME = re.compile(rf"(?:=|same as|identical with)\s*([˚*-]*[{markup.LETTER}'’]+(?:-[{markup.LETTER}]+)*˚?(?:\^\d\^)?)\.?(?=$|[;,.]| \()")
NEIGHBOUR = {"last": -1, "prec": -1, "preceding": -1, "next": 1}


@dataclass(eq=False)
class Relation:
    kind: str = "own"
    targets: list[Article] = field(default_factory=list)
    label: str = ""                                      # "3rd sg. aor."
    by_hand: bool = False
    in_bracket: bool = False                             # said by the etymology, so the article is a full one


@dataclass(eq=False)
class Article:
    page: int                                            # DSAL's page
    number: int
    pages: str                                           # "pp. 336–339" for an article that fills the pages before
    raw: str                                             # DSAL's text
    html: str                                            # the same with the corrections
    corrections: list[str]
    line: str                                            # the corrected text in the signs of markup.py
    text: str                                            # the same with REF for references
    references: list[str]
    heading: Heading
    rest: str                                            # what follows the heading
    pointer: pointers.Pointer | None = None
    body: body_reader.Body | None = None
    relation: Relation | None = None
    labels: dict[str, str] = field(default_factory=dict)  # by hand, in "Āsi & Āsiŋ 3rd & 1st sg. aor. of atthi": which is which
    link: object = None
    keys: list[str] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)

    @property
    def place(self) -> tuple[int, int]:
        return self.page, self.number

    @property
    def key(self) -> str:
        return f"{KEY}:p{self.page}:e{self.number}"

    @property
    def head(self) -> str:
        return self.heading.forms[0].text

    @property
    def shown(self) -> str:
        """The headword with its raised number."""
        return self.head + self.heading.forms[0].homonym.translate(RAISED)

    @property
    def source(self) -> str:
        return f"{KEY}[{self.pages}, s.v. {'*' * self.heading.starred}{self.shown}]"

    @property
    def brackets(self) -> list[str]:
        """The etymologies with their references put back."""
        return [markup.restore(one, self.text, self.references) for one in self.heading.origin]

    def __repr__(self) -> str:
        return f"{self.page}.{self.number} {self.shown}"


class Book:
    def __init__(self, texts: dict[tuple[int, int], tuple[str, str]], corrections: dict, decisions: dict[tuple, str]):
        self.decisions, self.used = decisions, set()
        self.by_place: dict[tuple[int, int], Article] = {}
        self.index: dict[str, list[tuple[Article, str]]] = defaultdict(list)
        filled = {page for page, _ in texts}
        for place, (name, html) in texts.items():
            repairs, raw = corrections.get(place, []), html
            for find, replace in repairs:
                if html.count(find) != 1:
                    raise SystemExit(f"correction does not fit once: {place} {find!r}")
                html, name = html.replace(find, replace), name.replace(find, replace)
            line = markup.line(html)
            text, references = markup.references(line)
            heading, rest = read_heading(text, name)
            first = place[0]
            while place[1] == 1 and first > 1 and first - 1 not in filled:
                first -= 1
            pages = f"p. {place[0]}" if first == place[0] else f"pp. {first}–{place[0]}"
            article = Article(*place, pages, raw, html, [f"{find} → {replace}" for find, replace in repairs], line, text, references, heading, rest)
            if fixed := self.decision(article, "forms"):
                kept, number = {form.text: form for form in heading.forms}, heading.forms[0].homonym
                heading.forms = [kept.get(word) or Form(word, "" if index else number) for index, word in enumerate(fixed.split("|"))]
            if fixed := self.decision(article, "tags"):
                heading.tags = fixed.split()
            self.by_place[place] = article
        self.articles = list(self.by_place.values())
        for article in self.articles:
            for form in article.heading.forms:
                self.index[form.text].append((article, form.homonym))
        for article in self.articles:
            self._read(article)
        for article in self.articles:
            article.relation = self._relation(article)
            article.relation.label = article.labels.get(article.head, article.relation.label)

    # ------------------------------------------------------------------ looking up

    def decision(self, article: Article, name: str) -> str | None:
        value = self.decisions.get((*article.place, name))
        if value is not None:
            self.used.add((*article.place, name))
        return value

    def is_word(self, word: str) -> bool:
        return word in self.index

    def find(self, word: str, but: Article | None = None) -> list[Article]:
        """The articles of a headword such as "attha^1^" or "˚gāmin"; without the number all homonyms."""
        found = re.match(r"\*?(.*?)(?:\^(\d)\^)?$", word)
        text, number = found.group(1).lower().strip("* {}"), found.group(2)
        entries = self.index.get(text) or self.index.get(text.strip("˚-")) or self.index.get(text.strip("˚-") + "˚") or []
        if number:
            entries = [one for one in entries if one[1] == number] or entries
        return [article for article in dict.fromkeys(article for article, _ in entries) if article is not but]

    def neighbour(self, article: Article, step: int) -> Article:
        return self.articles[self.articles.index(article) + step]

    # ------------------------------------------------------------------ reading

    def _read(self, article: Article) -> None:
        article.pointer = pointers.pointer(article.rest, lambda word: bool(self.find(word)))
        points = article.pointer and article.pointer.kind != "misreading"
        article.body = body_reader.read_body(article.pointer.rest if points else article.rest, self.is_word, frozenset(form.text for form in article.heading.forms))
        self._labels(article)
        article.body.forms = [form for form in article.body.forms if form.words]

    def _labels(self, article: Article) -> None:
        """Forms set by hand: "ehi: imper. 2nd sg. = come", "manasikarohi: imper. 2nd sg. of manasikaroti". Without a label the
        word is dropped. In an article that only points to its verb they tell the forms of the heading apart."""
        forms, given = article.body.forms, [one.partition(":") for one in (self.decision(article, "labels") or "").split(" | ") if ":" in one]
        places, alone = [], {id(form) for form in forms if len(form.words) == 1}
        for word, _, label in given:
            word = word.strip()
            printed = {other for form in forms for other in form.words if other == word or other[:1] in "˚-" and word in [one for one, _ in whole(article.head, other, True)]}
            place = next((index for index, form in enumerate(forms) if printed & set(form.words)), None)
            told = forms[place].meaning if place is not None and id(forms[place]) in alone else ""
            for form in forms:
                form.words = [other for other in form.words if other not in printed]
            label, _, meaning = label.partition(" = ")
            label, _, base = label.strip().partition(" of ")
            if label and any(word == form.text for form in article.heading.forms):
                article.labels[word] = label
            elif label:
                places.append((place, body_reader.Inflected(label, [word], meaning.strip() or told, "—", base.strip())))
        following = len(forms)
        for index in reversed(range(len(places))):           # a word that isn't printed as a form goes before the next one that is
            place, form = places[index]
            following = following if place is None else place
            places[index] = following, form
        for place, form in reversed(sorted(places, key=lambda pair: pair[0])):
            forms.insert(place, form)

    def _relation(self, article: Article) -> Relation:
        fixed = self.decision(article, "relation")
        if fixed is not None:
            return self.read_relation(fixed)
        pointer = article.pointer
        if pointer is None:
            if article.heading.same:                     # Agāriya = agārika
                targets = [one for word in article.heading.same for one in self.find(word, article)[:1]]
                return self._equal(article, targets) if targets else Relation()
            return Relation()
        if pointer.kind == "misreading":
            return Relation("left out: reading doubted or rejected by the book")
        targets = self._targets(article, pointer.words[:1])
        if len(targets) != 1:
            article.remarks.append(f"points to {' '.join(pointer.words) or 'nothing'}: {len(targets)} articles")
            return Relation("left out: cross-reference only") if not article.body.senses else Relation()
        if pointer.kind == "inflected":
            return Relation("inflected", targets, pointer.label)
        if pointer.kind == "equal":
            return self._equal(article, targets)
        return Relation("variant", targets)

    def _targets(self, article: Article, words: list[str]) -> list[Article]:
        if words in (["prec"], ["next"]):
            return [self.neighbour(article, 1 if words == ["next"] else -1)]
        return [one for word in words for one in self.find(word, article)]

    def _equal(self, article: Article, targets: list[Article]) -> Relation:
        """"X = Y": X is Y with an ending, another spelling of Y, or another word."""
        heads = [form.text for form in targets[0].heading.forms]
        if with_ending(article.head, heads[0]):
            return Relation("derived", targets[:1])
        if any(alike(article.head, head) for head in heads) and one_noun_of_action(article.head, heads[0]) is False:
            return Relation("variant", targets[:1])
        return Relation("equal", targets[:1])

    def equated(self, article: Article) -> Relation:
        """What an etymology says that only equates the word with another one: "Voropeti [= oropeti] to deprive of"."""
        bracket = re.sub("[‹›{}]", "", (article.heading.origin or [""])[0]).strip()
        found = SAME.match(bracket)
        if not found or re.match(r"[^;.]*\?", bracket):
            return Relation()
        word = found.group(1)
        targets = [self.neighbour(article, NEIGHBOUR[word])] if word in NEIGHBOUR else self.find(word, article)
        if len(targets) != 1 or targets[0].pointer:
            return Relation()
        other = targets[0].head
        adjective = "adj" in article.heading.tags and article.head[:-1] == other[:-1] and other.endswith("ā")       # vijja (adj.) [= vijjā]
        kind = "derived" if adjective or article.head == other else self._equal(article, targets).kind
        return Relation(kind, targets, in_bracket=True) if kind != "equal" and not targets[0].relation.in_bracket else Relation()

    def read_relation(self, value: str) -> Relation:
        """"variant 95.21", "inflected 95.21 aor.", "left out: …", "own", "own, no meaning"."""
        if value.startswith(("left out", "own")):
            return Relation(value, by_hand=True)
        kind, *rest = value.split(" ")
        targets = []
        if rest and re.fullmatch(r"\d+\.\d+", rest[0]):
            targets = [self.by_place[tuple(map(int, rest.pop(0).split(".")))]]
        return Relation(kind, targets, " ".join(rest), by_hand=True)


# ---------------------------------------------------------------- likeness of two headwords

ENDING = re.compile(r"(?:[aāiīuū]?(?:ka|kā)|ika|ikā|iya|iyā|[aiu]?tā|[aiu]?tta|in|īya)")


def with_ending(word: str, other: str) -> bool:
    """acela-ka beside acela, thāma-vant is not in the list."""
    word, other = (re.sub("vy", "by", one.strip("˚-*")) for one in (word, other))
    stem = re.sub(r"[aāiīuū]$", "", other)
    both = other.endswith(("ka", "kā")) and word.endswith(("ka", "kā", "iya", "ya"))
    return word != other and word.startswith(stem) and bool(ENDING.fullmatch(word[len(stem):])) and not both


def one_noun_of_action(word: str, other: str) -> bool:
    """Of anusāsana beside anusāsa only one is a noun in -ana: two words, not two spellings."""
    ending = re.compile(r"a[nṇ][aā]$")
    return bool(ending.search(word)) != bool(ending.search(other))


def skeleton(word: str) -> str:
    """A headword without length, dots, aspiration, double letters and final vowel."""
    word = re.sub(r"(?<=[^aeiou])h", "", fold(word.strip("˚-*").lower()))
    return re.sub(r"[aeiou]+$", "", re.sub(r"(.)\1+", r"\1", word))


def alike(word: str, other: str) -> bool:
    """Whether two headwords can be spellings of one word."""
    one, two = skeleton(word), skeleton(other)
    if one == two:
        return True
    if min(len(one), len(two)) < 2:
        return False
    long_, short = (one, two) if len(one) >= len(two) else (two, one)
    if long_.startswith(short) and len(long_) - len(short) <= (3 if len(short) > 2 else 2):
        return True
    return distance(one, two) <= 1 and min(len(one), len(two)) > 3
