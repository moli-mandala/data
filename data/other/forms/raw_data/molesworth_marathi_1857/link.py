"""Find the CDIAL entry that a word of Molesworth's belongs to.

``Cdial`` answers two questions from the compiled tables in ``cldf/`` (it is the matcher written for Turner's Nepali
dictionary, reduced to what Marathi needs):

``same_word(form, meaning)``
    Does CDIAL already print this Marathi word? The spelling must agree and the meanings must share a content word.
    The answer is the parent that Jambu gives CDIAL's word, so numbered sub-forms ("4696-2") and loans are followed.

``etymon(sanskrit, meaning)``
    Does CDIAL have the Sanskrit word that Molesworth names as the origin? Accents are ignored, vowel length is not.
    A word that the book itself marks as Sanskrit is looked up in the same way and becomes a loan of that headword, but
    only when ``supports`` finds the meanings alike. The 717 others were read, and ``links.csv`` has the 565 that are it.

Neither is answered by guessing. When several entries fit, or none does, there is no link, and ``Match.rejected``
lists what was considered so that the audit can show it.
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from romanise import romanise_learned

ACCENTS = {"\u0300", "\u0301", "\u0302", "\u0340", "\u0341", "\u0951", "\u0952"}
WEAK = set(                       # words that do not tell two definitions apart
    "a an and any are as at be been being but by etc for from had has have having he her him his in into is it "
    "its kind like made make not of off on one or out over own partic particular person phr place put sbdy "
    "sbd small smb some sort sp species still sth such than that the their them then thing to up upon used about "
    "very was when where which while who with without word would certain".split()
)
UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBERS = {word: str(n) for n, word in enumerate(UNITS) if n > 1} | {
    ten + unit: str(20 + 10 * t + u)
    for t, ten in enumerate(TENS) for u, unit in enumerate(("", *UNITS[1:10]))
}


@dataclass(frozen=True)
class Word:
    """A Marathi word that CDIAL prints, with the parent Jambu gives it."""

    ident: str
    form: str
    gloss: str
    parent: str
    kind: str                     # "reflex", or "borrowed" when CDIAL marks it as a loan


@dataclass(frozen=True)
class Head:
    """A headword of CDIAL, or a numbered form inside one of its articles."""

    ident: str
    form: str
    gloss: str


@dataclass
class Match:
    parent: str = ""
    kind: str = ""                # "reflex" or "borrowed"
    rule: str = ""                # what decided it
    rejected: list[str] = field(default_factory=list)


def spelling(form: str) -> str:
    """A form for comparison: no spaces or hyphens, and one letter for ``c``/``ts`` and for ``j``/``dz``."""
    form = unicodedata.normalize("NFC", form.casefold()).replace("ʰ", "h")
    form = form.replace("ʦ", "c").replace("ʣ", "j").replace("ċ", "c").replace("j̈", "j")
    form = form.replace("ē", "e").replace("ō", "o").replace("ŋ", "ṅ")
    return re.sub(r"[\s\-‐‑–—.,;:'’ʼʻ‘\"(){}\[\]<>*?°˚~0-9¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", form)


def loose(form: str) -> str:
    """The same without nasalisation: ``kā̃sav`` and ``kāsav`` are both in Molesworth, Turner prints one of them."""
    bare = unicodedata.normalize("NFD", spelling(form)).replace("\u0303", "")
    return unicodedata.normalize("NFC", bare)


def sanskrit(form: str) -> str:
    """A Sanskrit form without accents, asterisk, hyphens or homonym number; length is kept.

    CDIAL marks e and o as long (``kḗśa``), as most dictionaries do not; both are always long.
    """
    form = "".join(c for c in unicodedata.normalize("NFD", form.casefold().strip()) if c not in ACCENTS)
    form = unicodedata.normalize("NFC", form)
    form = form.replace("ṁ", "ṃ").replace("m̐", "ṃ").replace("r̥", "ṛ").replace("r̩", "ṛ").replace("l̥", "ḷ")
    form = form.replace("ʰ", "h").replace("ē", "e").replace("ō", "o")
    return re.sub(r"[^\w]+|[0-9_¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", form)


def from_nagari(word: str) -> str:
    """A Sanskrit word in Devanagari, letter by letter: ``अंग`` → aṅga."""
    return romanise_learned(word, final=True)


def stems(cited: str) -> list[str]:
    """The stems that a cited Sanskrit form can stand for, the form itself first. Molesworth cites bare stems."""
    word = sanskrit(cited)
    out = [word]
    for ending, stem in (
        ("aḥ", ("a", "as")), ("iḥ", ("i", "is")), ("uḥ", ("u", "us")), ("aṃ", ("a",)), ("am", ("a",)), ("ā", ("ṛ", "an")),
        ("a", ("an",)), ("ī", ("in",)), ("i", ("in",)), ("at", ("ant",)), ("āt", ("āt",)),
    ):
        if word.endswith(ending) and len(word) > len(ending) + 1:
            out += [word[: -len(ending)] + s for s in stem]
    return list(dict.fromkeys(out))


@lru_cache(maxsize=None)
def content(meaning: str) -> tuple[frozenset[str], frozenset[str]]:
    """The words of a definition cut back to a stem: those that say something, and all of them."""
    meaning = re.sub(r"<[^>]+>|&\w+;", " ", meaning or "")
    meaning = "".join(c for c in unicodedata.normalize("NFD", meaning.casefold()) if not unicodedata.combining(c))
    strong, every = set(), set()
    joined = [a + b for a, b in re.findall(r"([a-z]+)[- ](?=([a-z]+))", meaning)]     # axle-tree, axletree
    for word in re.findall(r"[a-z]+|\d+", meaning) + [w for w in joined if w in NUMBERS or len(w) > 7]:
        word = NUMBERS.get(word, word)
        forms = {word}
        for ending in ("ing", "ed", "es", "s", "er", "ly", "y", "e"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                forms.add(word[: -len(ending)])
        every |= forms
        if word not in WEAK and (len(word) > 2 or word.isdigit() or word in ("ox", "go", "do", "ax")):
            strong |= forms
    return frozenset(strong), frozenset(every)


def shares(one: str, other: str) -> bool:
    """Whether two definitions have a word in common, or a word and its derivative (repent, repentance)."""
    (strong, every), (strong2, every2) = content(one), content(other)
    if not (strong and strong2):
        return bool(every & every2)
    if strong & strong2:
        return True
    return any(a.startswith(b) or b.startswith(a) for a in strong for b in strong2 if min(len(a), len(b)) > 4)


VERBAL = re.compile(r"(?:\([^)]*\) )?(?:to |is |\w+s\b)")               # "to rub", "is produced", "coughs", "(of a cow) to run dry"


def clash(gloss: str, verb: bool | None) -> bool:
    """Whether a meaning in CDIAL belongs to the other part of speech: "to weep" to the noun, "weeping" to the verb."""
    if verb is None or not gloss:
        return False
    parts = [p.strip() for p in gloss.split(";")]
    return bool(re.match(r"\w+ing\b", gloss)) if verb else all(p.startswith("to ") for p in parts)


class Cdial:
    """CDIAL as Jambu has compiled it, with its Marathi words."""

    def __init__(self, repository: Path, language: str = "M"):
        self.words: dict[str, list[Word]] = defaultdict(list)
        self.loose: dict[str, list[Word]] = defaultdict(list)
        self.heads: dict[str, list[Head]] = defaultdict(list)
        self.head: dict[str, Head] = {}
        self.under: dict[str, set[str]] = defaultdict(set)                    # entry → the meanings of its reflexes
        rows, glosses = {}, {}
        for row in self._read(repository / "cldf/forms.csv"):
            if row["Language_ID"] == "Indo-Aryan" and re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", row["ID"]):
                if "ext:" not in row["Tags"] and not row["Redirect"]:         # not the build's own extended stems
                    head = Head(row["ID"], row["Original"] or row["Form"], row["Gloss"])
                    self.head[head.ident] = head
                    self.heads[sanskrit(head.form)].append(head)
            elif re.search(r"(?:^|;)CDIAL(?:\[|;|$)", row["Source"]):
                glosses[row["ID"]] = row["Gloss"]
                if row["Language_ID"] == language:
                    rows[row["ID"]] = row
        for edge in self._read(repository / "cldf/edges.csv"):
            child, parent = edge["Child_ID"], edge["Parent_ID"]
            if edge["Rank"] != "1":
                continue
            if child in glosses:
                self.under[parent.split("-")[0]].add(glosses[child])
            if child in rows and edge["Kind"] in ("reflex", "borrowed"):
                row = rows[child]
                word = Word(child, row["Form"], row["Gloss"], parent, edge["Kind"])
                self.words[spelling(word.form)].append(word)
                self.loose[loose(word.form)].append(word)

    @staticmethod
    def _read(path: Path):
        with path.open(encoding="utf-8", newline="") as handle:
            if handle.readline().startswith("version https://git-lfs"):
                raise SystemExit(f"{path} is a Git LFS pointer; fetch the real file first (git lfs pull)")
            handle.seek(0)
            yield from csv.DictReader(handle)

    def found(self, form: str) -> tuple[list[Word], str]:
        """CDIAL's words with this spelling; failing that, those that differ in a nasalisation only."""
        exact = self.words.get(spelling(form), [])
        return (exact, "") if exact else (self.loose.get(loose(form), []), ", nasalisation aside")

    def same_word(self, form: str, meaning: str, named: str = "", verb: bool | None = None) -> Match:
        """CDIAL's own placing of this word. ``form`` is the form in the repository's spelling.

        ``named`` is the entry of the Sanskrit word that the source gives as the origin, if it does. It decides
        where the meanings do not: between homonyms, or when the two books word the meaning apart.
        ``verb`` tells a verb in -ṇẽ from the noun of the same form.
        """
        found, how = self.found(form)
        found = [w for w in found if not clash(w.gloss, verb)]
        if verb and any(VERBAL.match(w.gloss) for w in found):
            found = [w for w in found if VERBAL.match(w.gloss) or not w.gloss]
        if not found:
            return Match()
        fitting = [w for w in found if (not w.gloss and not how) or shares(meaning, w.gloss)]
        parents = {(w.parent, w.kind) for w in fitting}
        rule = "same word and meaning in CDIAL" + how
        if len(parents) > 1:                                 # a word with a meaning beats one without
            parents = {(w.parent, w.kind) for w in fitting if w.gloss} or parents
        if len(parents) != 1 and named:
            agreeing = {(w.parent, w.kind) for w in found if w.parent.split("-")[0] == named.split("-")[0]}
            if len(agreeing) == 1:
                parents, rule = agreeing, "same word in CDIAL, under the Sanskrit word named here" + how
        if len(parents) == 1:
            parent, kind = next(iter(parents))
            return Match(parent, kind, rule, [self._show(w) for w in found if w.parent != parent])
        rule = "several CDIAL entries fit" if parents else "same form in CDIAL with another meaning"
        return Match(rule=rule, rejected=[self._show(w) for w in found])

    def agreement(self, form: str, parent: str, gloss: str, meaning: str) -> int:
        """How well a word agrees with CDIAL's under this entry: 3 in its first meanings (``gloss``), 2 further on
        (``meaning``), 1 not with the word but with the entry, 0 not at all."""
        glosses = [w.gloss for w in self.found(form)[0] if w.parent == parent]
        if any(g and shares(gloss, g) for g in glosses) or ("" in glosses and self.supports(parent, gloss)):
            return 3
        if any(g and shares(meaning, g) for g in glosses) or ("" in glosses and self.supports(parent, meaning)):
            return 2
        return int(self.supports(parent, meaning))

    def placed(self, form: str, parent: str) -> str:
        """How CDIAL's Marathi word hangs on this entry: "reflex", "borrowed", or "" when it does not."""
        return next((w.kind for w in self.words.get(spelling(form), []) if w.parent == parent), "")

    def etymon(self, forms: list[str], meaning: str = "", gloss: str = "") -> Match:
        """The one CDIAL entry whose headword is among ``forms``, Sanskrit words named as the origin.

        ``gloss`` is the meaning that the source gives the Sanskrit word, ``meaning`` that of its own word.
        """
        found = {h.ident: h for form in forms for key in stems(form) for h in self.heads.get(key, ())}
        for ident in [i for i in found if "-" in i and i.split("-")[0] in found]:
            del found[ident]                                 # an article and one of its own sub-forms
        attested = {i: h for i, h in found.items() if not h.form.lstrip().startswith("*")}
        found = attested or found                            # a word cited without a star is not a reconstruction
        if not found:
            return Match(rule="CDIAL has no such headword")
        shown = [self._show(h) for h in found.values()]
        exact = {sanskrit(f) for f in forms}
        tests = (
            lambda h: bool(gloss) and shares(gloss, h.gloss),
            lambda h: shares(meaning, h.gloss),
            lambda h: self.supports(h.ident, meaning),
            lambda h: sanskrit(h.form) in exact,
        )
        chosen, rule = list(found.values()), "named Sanskrit word is a CDIAL headword"
        for test in tests if len(chosen) > 1 else ():
            closer = [h for h in chosen if test(h)]
            chosen = closer or chosen
            if len(chosen) == 1:
                rule = "named Sanskrit word is a CDIAL headword (homonym chosen by meaning)"
                break
        if len(chosen) > 1:
            return Match(rule="several CDIAL headwords fit", rejected=shown)
        return Match(chosen[0].ident, "reflex", rule, [s for s in shown if s != self._show(chosen[0])])

    def supports(self, ident: str, meaning: str) -> bool:
        """Whether the meaning shares a content word with an entry's headword or its reflexes."""
        head = self.head.get(ident)
        return shares(meaning, "; ".join([head.gloss if head else "", *self.under[ident.split("-")[0]]]))

    @staticmethod
    def _show(item: Word | Head) -> str:
        where = getattr(item, "parent", item.ident)
        return f"{where} {item.form} '{item.gloss}'"
