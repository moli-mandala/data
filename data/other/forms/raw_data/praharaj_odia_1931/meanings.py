"""What every word means: ``X (See)`` takes the meaning of X."""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path

import english
import formed
from book import Article, Book
from formed import Bases
from headwords import distance
from odia import readable, romanise
from parse import Reference
from refs import exact, loose
from words import WORD_CLASSES, Text, Word, content, etyma

NO_WORD = re.compile(r"(?:\([^()]*\)|[\W\d])*")                     # nothing but a remark in brackets
DEEP = 5                                                           # "see" chains
MOST = 600                                                         # letters of a meaning that comes from another entry
PLANT = re.compile(r"(?i:\b(?:shorea|tree|plant|creeper|shrub|herb|grass|flower|weed|vine|reed|bamboo|paddy|gourd|cucumber|lotus|lily|myrobalan|sandal|madder|aconite|pepper|"
                   r"jasmine|bush|root|bulb|vegetable|leaf|leaves|fruit|resin|gum|aloe|cardamom|turmeric|ginger|mango|fig|berry|berries)(?:e?s)?\b)|\b(?!(?:The|An?|God|Goddess|King|Queen|Lord|Name|In|Of|Sage)\b)[A-Z][a-z]+" + english.EPITHET.pattern)
ANIMAL = re.compile(r"\b(?:bird|fish|snake|serpent|insect|animal|beast|deer|antelope|porcupine|leopard|tiger|lion|elephant|horse|bull|cow|ox|goat|sheep|dog|cat|rat|mouse|monkey|"
                    r"crow|parrot|crane|goose|duck|peacock|cuckoo|frog|tortoise|crocodile|lizard|bee|ant|fly|worm|crab)s?\b", re.I)
KINDS = ((PLANT, ANIMAL, re.compile(r"\((?:flower|tree|plant|creeper|herb|shrub|fruit|grass)s?\)|(?:ବୃକ୍ଷ|ଗଛ|ଫୁଲ|ପୁଷ୍ପ|ଲତା|ଘାସ|ତୃଣ|ଶାଗ|ଶାକ|ଧାନ|ଧାନ୍ୟ)(?![\u0b00-\u0b7f])", re.I)),
         (ANIMAL, PLANT, re.compile(r"\((?:bird|fish|insect|animal|snake)s?\)|(?:ପକ୍ଷୀ|ଚଢ଼େଇ|ମାଛ|ମତ୍ସ୍ୟ|ସାପ|ସର୍ପ|ପୋକ|କୀଟ)(?![\u0b00-\u0b7f])", re.I)))
NAMES = r"(?:(?:nick)?-?names?|epithets?) (?:of|for|given)\b(?!(?: an?| the)? (?:\w+ ){0,2}(?:fast|vow|metre|air|tune|rite|ceremony|hymn|disease|medicine|drug|ornament|game|dance|weapon|book|month|day)\b)|gods?\b|goddess(?:es)?\b"
NAME = re.compile(rf"\W*(?:\([^)]*\)\W*)?(?:the |an? )?(?:{NAMES})", re.I)
NAMED = re.compile(rf"(?i:\b(?:{NAMES}|kings?\b|demons?\b|sages?\b))|(?:^|\. )(?=\w*[āīūṇṭḍḻṡṅḥṁ])[A-ZṠĀĪŪ]\w+(?=\.| \.|$|;)")


def spellings(article: Article) -> set[str]:
    return {exact(form) for one in (article, *article.others) for form in one.head.words}


def synonyms(article: Article) -> set[str]:
    """The Bengali and Hindi words that the book gives beside a headword."""
    return {w for name in ("bn", "hi") for w in re.split(r"[,;\s]+", article.entry.synonyms.get(name, "")) if len(w) > 1}


def nearness(word: Word, other: Word) -> int:
    """How well the origin marks go together. A regional word belongs to one of the same place, else to a native one."""
    if word.origin == other.origin and (word.origin != "regional" or set(word.found.places) & set(other.found.places)):
        return 3
    if word.origin == "regional":
        return {"native": 2, "rustic": 1, "regional": 1}.get(other.origin, 0)
    return {"native": 2, "rustic": 2}.get(other.origin, 0) if word.origin in ("native", "rustic") else 0


def sources(word: Word, sanskrit: bool) -> list[str]:
    """The words that a word comes from: the Sanskrit ones or those of other languages."""
    return [w.form for c in word.found.claims if c.relation == "from" for w in c.words if (w.language == "Sanskrit") is sanskrit]


def kind_of(word: Word, ref: Reference) -> re.Pattern | None:
    """What a reference says it means: the plant in ``Champā (flower)(See)`` and in ``ଅର୍ଜୁନ ଗଛ``."""
    for sense in (s for b in word.blocks for s in b.senses if any(r.form == ref.form for r in s.see)):
        for kind, _, marks in KINDS:
            if marks.search(sense.english) or any(marks.search(r.form) for r in sense.see):
                return kind
    return None


def is_root(word: Word) -> bool:
    return "root" in word.article.head.marks or "root" in word.classes


def means_root(word: Word, form: str) -> bool:
    """``ଅଣ୍ଟ୍ (ଧାତୁ) (ଦେଖ)``, or any reference in the entry of a root."""
    return is_root(word) or form.endswith(" ଧାତୁ")


def signs(word: Word, other: Word, form: str, kind: re.Pattern | None) -> tuple[bool | int, ...]:
    """What speaks for one of several words that are spelled more or less like the ``form`` that ``word`` refers to; the surest first.

    It is a root if a root is meant, it is the plant or animal wanted, its definition or its etymon names the word that refers, it is the Sanskrit etymon itself, both have the same etymon,
    the same Bengali or Hindi words, the closest spelling, a common word class, and origin marks that go together.
    """
    own = spellings(word.article.main or word.article)
    abroad, same = word.origin in ("sanskrit", "foreign"), word.origin == other.origin
    heads, likes = {exact(head) for head in other.article.head.words}, {loose(o) for o in own}
    defined = {exact(d) for b in other.blocks for s in b.senses for d in re.split("[;,।]", s.odia)}
    return (is_root(other) is means_root(word, form), bool(kind and any(kind.search(text) for _, text, _ in other.texts)), bool(own & defined), (abroad or same) and any(loose(f) in likes and exact(f) not in heads for f in sources(other, word.origin != "foreign")),
            other.origin == "sanskrit" and any(loose(f) in {loose(head) for head in other.article.head.words} for f in sources(word, True)),
            bool(etyma(word.found) & etyma(other.found)), bool(synonyms(word.article) & synonyms(other.article)),
            -min(distance(exact(form), head) for head in heads),
            bool(set(word.classes) & set(other.classes) & WORD_CLASSES), nearness(word, other))


def fitting(word: Word, classes: set[str]) -> list[Text]:
    """The senses of a word that are of one of the word classes, all if there is none; for a Sanskrit word without those that are Odia only."""
    pairs = [(t, c) for t, c in zip(word.texts, word.classed) if t[2] or re.search("[A-Za-z]", t[1])] or list(zip(word.texts, word.classed))
    pairs = [(t, c) for t, c in pairs if "odia" not in c or "sanskrit" not in classes] or pairs
    return [t for t, c in pairs if c & classes] or [t for t, _ in pairs]


def alike(word: Word, other: Word, ref: Reference) -> bool:
    """Is the word that a reference names only another spelling or a near relative of the word that refers?"""
    own = spellings(word.article.main or word.article)
    names = {exact(ref.form), *(exact(head) for head in other.article.head.words)}
    if any(min(len(name), len(form)) > 2 and (form.startswith(name) or name.startswith(form)) and abs(len(name) - len(form)) < 3 for name in names for form in own):
        return True
    return min(distance(name, form) - max(len(name) // 3, 1) for name in names for form in own) <= 0


def by_eye() -> dict[tuple[str, str], str]:
    """The entry, or the word of an entry (``p1:e2:2``), that is meant where the spelling of a reference leads nowhere or astray."""
    with (Path(__file__).parent / "references.csv").open(encoding="utf-8") as lines:
        return {(row["entry"], row["reference"]): row["means"] for row in csv.DictReader(lines)}


def edit(book: Book) -> None:
    """Meanings of our own (editorial.csv): most stand for words that the book defines only in Odia."""
    with (Path(__file__).parent / "editorial.csv").open(encoding="utf-8") as lines:
        for row in csv.DictReader(lines):
            word = book.by_key[row["entry"]].words[int(row["word"]) - 1]
            if row["reason"].startswith("translated") and english.meaning([(number, text) for number, text, _ in word.texts]):
                raise ValueError(f"{row['entry']}: the book has an English meaning for word {row['word']}")
            word.texts, word.classed, word.edited = [("", row["meaning"], [])], [set()], row["reason"]


class Meanings:
    def __init__(self, book: Book):
        self.book = book
        self.by_eye = by_eye()
        edit(book)
        words = [word for article in book.articles for word in article.words]
        for word in words:
            self.fill(word)
        self.bases, self.settled = Bases(book, self.by_eye), set()
        for word in words:
            self.settle(word)

    def target(self, word: Word, ref: Reference, roman: str) -> Word | None:
        """The word that a reference means: one with a meaning, the sense number wanted and the most ``signs``."""
        own = word.article.main or word.article
        first, kind = [], kind_of(word, ref)
        if means := self.by_eye.get((word.article.key, romanise(ref.form))):
            page, nth, *which = means.split(":")
            meant = self.book.by_key[f"{page}:{nth}"]
            if which:
                return meant.words[int(which[0]) - 1]
            first = [([meant.number], "read")]
        ways = [*first, *self.book.index.candidates(ref.form, roman)]
        roots = [way for way in ways if way[1] != "near"] if means_root(word, ref.form) and not first else []
        for n, (numbers, _) in enumerate([*roots, *ways]):         # "ଖଣ୍ଡ (ଧାତୁ)" is the root khaṇḍ, not the noun khaṇḍa
            articles = [self.book.articles[number] for number in numbers]
            found = [w for a in articles if (a.main or a) is not own for w in a.words if any(t or r for _, t, r in w.texts) and (n >= len(roots) or is_root(w))]
            if len(found) > 1:
                found.sort(key=lambda w: (not ref.sense or any(n in ref.sense.split("+") for n, _, _ in w.texts), signs(word, w, ref.form, kind), any(t for _, t, _ in w.texts),
                                          w.article.main is None, -abs(w.article.number - word.article.number)), reverse=True)
            if found:
                return found[0]
        return None

    def senses(self, word: Word, wanted: str, path: tuple[int, ...], classes: set[str] = frozenset(), texts: list[Text] | None = None) -> list[tuple[str, str]]:
        """(number, English) of the senses of a word, or of some of them, with references followed.

        A reference from an adjective takes the adjectival senses of a word that is a noun as well.
        """
        if texts is None:
            texts = [t for t in word.texts if t[0] in wanted.split("+")] if wanted else []
            texts = texts or fitting(word, classes)
        out = []
        for number, text, refs in texts:
            if text and not (refs and NO_WORD.fullmatch(text)):    # "Jībantī (plant) (See)" means jībantī
                out.append((number, text))
                continue
            for ref, roman in refs:
                other = self.target(word, ref, roman)
                if other is None:
                    if not path:
                        word.missing.append(ref.form or roman)
                elif id(other) not in path and len(path) <= DEEP:
                    if not path:
                        word.seen.append(other)
                    mark = next((c for t, c in zip(word.texts, word.classed) if t[2] is refs), set())
                    own = (mark - {"odia"} or classes) | ({"sanskrit"} if "sanskrit" in classes or not path and word.origin == "sanskrit" and "odia" not in mark else set())
                    chosen = None if path or ref.sense else self.chosen(word, other, ref, own)
                    further = (*path, id(word), id(other))
                    out += self.senses(other, ref.sense, further, own, chosen) or self.senses(other, ref.sense, further)
        return out

    def chosen(self, word: Word, other: Word, ref: Reference, classes: set[str]) -> list[Text] | None:
        """The senses of another word that one sense of a longer definition refers to; None for all.

        If the other word is no spelling of this one, it is a synonym in one of its senses only: a plant among plants,
        an animal among animals, one that shares a word with the definition, else its first, but no person's name unless the definition has some.
        """
        said, named = " ".join(text for _, text, _ in word.texts), kind_of(word, ref)
        texts = fitting(other, classes)
        if len(texts) < 2 or not named and (not said or alike(word, other, ref)):
            return None
        meant = [" ".join(text for _, text in self.senses(other, "", (id(word), id(other)), classes, [t])) for t in texts]
        first = next((t for t, text in zip(texts, meant) if text and (NAMED.search(said) or not NAME.match(text))), texts[0])
        for kind, rest, _ in KINDS:
            if (kind is named if named else kind.search(said) or any(kind_of(word, r) is kind for _, _, refs in word.texts for r, _ in refs)) and (same := [t for t, text in zip(texts, meant) if kind.search(text) and not (kind is PLANT and rest.search(text))]):
                sure = named or kind is PLANT and word.origin == "sanskrit" or all(kind.search(text) for _, text, _ in word.texts if text)
                return same if sure or first in same else [first, *same]
        if not said or alike(word, other, ref):
            return None
        shared = [t for t, text in zip(texts, meant) if content(text) & content(said)]
        return [t for t in texts if t is first or t in shared]

    def fill(self, word: Word) -> None:
        word.gloss = english.meaning(self.senses(word, "", ()), MOST if not any(t for _, t, _ in word.texts) else 0)
        if not word.gloss and word.nth == 0:                       # "(X—ଦେଖ)" before the senses
            for ref in word.article.entry.see:
                other = self.target(word, ref, "")
                if other is not None:
                    word.seen.append(other)
                    word.gloss = english.meaning(self.senses(other, ref.sense, (id(word), id(other))), MOST)
                    if word.gloss:
                        break
        word.gloss = english.finished(readable(word.gloss))
        word.missing = list(dict.fromkeys(word.missing))

    def settle(self, word: Word) -> None:
        """Take "feminine of Kamāra" out of a meaning. If nothing else is there, the word means what the other one means."""
        if id(word) in self.settled:
            return
        self.settled.add(id(word))
        said = [(sense, formed.remark(sense)) for sense in word.gloss.split("; ")]
        remarks = [found for _, found in said if found]
        if not remarks:
            return
        whole, left, bases = word.gloss, [], []
        own = {name for _, text, _ in word.texts for name in formed.names(text)}        # else the remark came with the meaning of another word
        for sense, found in said:
            kind, name, rest = found or ("", "", sense)
            if found:
                base = self.bases.find(word, kind, name, len(remarks) == 1)
                bases.append((kind, base))
                if base is None and (kind == "other" or name[0].islower()) and not rest:
                    rest = sense                                   # "causative of leprosy"
                elif formed.plain(name.lower()) in own and name != "verb":
                    word.form_of.append((formed.LABELS[kind], base or name))
                if kind == "causative" and rest.startswith("to "):
                    rest = formed.caused(rest)
            left.append(rest)
        word.gloss = "; ".join(dict.fromkeys(text for text in left if text))
        if NO_WORD.fullmatch(word.gloss):
            if not own and word.seen:
                self.settle(word.seen[0])
                meant = [word.seen[0].gloss]
            else:
                meant = [self.taken(word, base, kind) for kind, base in bases if base is not None]
            word.gloss = " ".join(text for text in (word.gloss, "; ".join(dict.fromkeys(filter(None, meant)))) if text)
            if NO_WORD.fullmatch(word.gloss):
                word.gloss = whole

    def taken(self, word: Word, base: Word, kind: str) -> str:
        """What a form of another word means: "to cause to …", or the adjectival senses of the other word, or its first."""
        self.settle(base)
        if kind == "other":
            return base.gloss
        if kind in ("causative", "passive"):
            return formed.caused(base.gloss) if kind == "causative" else ""        # a passive needs a participle: see editorial.csv
        texts = [text for text, classes in zip(base.texts, base.classed) if "adj" in classes][:3] or base.texts[:1]
        meant = english.finished(readable(english.meaning(self.senses(base, "", (id(word), id(base)), frozenset(), texts))))
        return "; ".join((meant if not formed.remark(meant) else base.gloss).split("; ")[:3])
