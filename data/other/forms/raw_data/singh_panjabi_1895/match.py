"""Find the CDIAL entry that a word from another dictionary belongs to.

Nothing here is particular to Turner's Nepali dictionary: ``Cdial(repository, "N")`` works for any
language code. It answers three questions from the compiled tables in ``cldf/``.

``same_word(form, meaning)``
    Does CDIAL already print this word of this language? The form must agree after the repository's
    sound profile and the meanings must share a content word. A word that CDIAL prints without a
    meaning is compared with all the meanings in its article; pronouns and particles, whose articles
    have none, are linked by hand. The answer is the parent that Jambu already gives CDIAL's word, so
    an entry's own sub-parts ("4696-2") and loans are followed too.

``etymon(sanskrit, meaning)``
    Does CDIAL have the Sanskrit word that the source itself names as the origin? Accents and the
    nominative ending are ignored, vowel length is not.

``donor(language, form, meaning)``
    Does CDIAL print the word of another modern language that the source names as the lender?

None of them is answered by guessing. When several entries fit, or none does, there is no link,
and ``Match.rejected`` lists what was considered so that an audit can show it.
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ACCENTS = {"\u0300", "\u0301", "\u0302", "\u0340", "\u0341", "\u0951", "\u0952"}
WEAK = set(                       # words that do not tell two definitions apart
    "a an and any are as at be been being but by etc for from had has have having he her him his in into is it "
    "its kind like made make not of off on one or out over own partic particular person phr place put sbdy "
    "sbd small smb some sort sp species still sth such than that the their them then thing to up upon used "
    "very was when where which while who with without word would".split()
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
    """A word of the source's language that CDIAL prints, with the parent Jambu gives it."""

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
    parent: str = ""              # CDIAL entry, or the word borrowed from when kind is "borrowed"
    kind: str = ""                # "reflex" or "borrowed"
    rule: str = ""                # what decided it
    rejected: list[str] = field(default_factory=list)
    others: list[tuple[str, str]] = field(default_factory=list)    # (parent, kind) where CDIAL lists the word as well


def converter(repository: Path, profile: str = "cdial"):
    """The sound profile that the build applies to a source's spelling."""
    from segments.tokenizer import Tokenizer

    convert = Tokenizer(str(repository / f"conversion/{profile}.txt"))
    return lambda form: unicodedata.normalize(
        "NFC", convert(form, column="IPA").replace(" ", "").replace("#", " ")
    )


def spelling(form: str) -> str:
    """A form without spaces, hyphens, length-neutral marks or homonym numbers, for comparison."""
    form = unicodedata.normalize("NFC", form.casefold())
    return re.sub(r"[\s\-‐‑–—.,;:'’ʼʻ‘\"(){}\[\]<>*?°˚~0-9¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", form)


def sanskrit(form: str) -> str:
    """A Sanskrit form without accents, asterisk, hyphens or homonym number; length is kept.

    CDIAL marks e and o as long (``kḗśa``), as most dictionaries do not; both are always long.
    """
    form = "".join(c for c in unicodedata.normalize("NFD", form.casefold().strip()) if c not in ACCENTS)
    form = unicodedata.normalize("NFC", form).replace("ʰ", "h").replace("ē", "e").replace("ō", "o")
    form = form.replace("ṁ", "ṃ").replace("m̐", "ṃ").replace("r̥", "ṛ").replace("r̩", "ṛ").replace("l̥", "ḷ")
    return re.sub(r"[^\w]+|[0-9_¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", form)


def stems(cited: str) -> list[str]:
    """The stems that a cited Sanskrit form can stand for, the form itself first.

    ``añjalíḥ m.`` → añjali, ``nā́ma n.`` → nāman, ``rā́jā m.`` → rājan. A final hyphen marks a stem.
    """
    form, _, rest = cited.strip().partition(" ")
    genders = set(re.findall(r"\b([mfn])\.", rest)) or {"m", "f", "n"}
    word = sanskrit(form)
    out = [word]
    if form.endswith("-"):
        return out + ([word[:-1] + "nt"] if word.endswith("at") else [])
    for ending, gender, stem in (
        ("aḥ", "mfn", ("a",)), ("aḥ", "n", ("as",)), ("iḥ", "mfn", ("i",)), ("iḥ", "n", ("is",)), ("uḥ", "mfn", ("u",)),
        ("uḥ", "n", ("us",)), ("īḥ", "f", ("ī",)), ("ūḥ", "f", ("ū",)), ("am", "mfn", ("a",)), ("aṃ", "mfn", ("a",)),
        ("āḥ", "mf", ("a", "ā")), ("āni", "n", ("a", "an")), ("ā", "mf", ("ṛ",)), ("ā", "m", ("an", "ant", "as")),
        ("ān", "m", ("ant",)), ("ī", "m", ("in",)), ("a", "n", ("an",)), ("i", "n", ("in",)), ("t", "mfn", ("d", "nt")),
        ("k", "mfn", ("c", "j", "ś")), ("ṭ", "mfn", ("ṣ", "j", "ś")),
    ):
        if word.endswith(ending) and len(word) > len(ending) and genders & set(gender):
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


class Cdial:
    """CDIAL as Jambu has compiled it, with the words of ``language`` and of the ``donors`` it borrows from."""

    def __init__(self, repository: Path, language: str, donors: tuple[str, ...] = ()):
        self.language = language
        self.words: dict[tuple[str, str], list[Word]] = defaultdict(list)     # (language, spelling)
        self.heads: dict[str, list[Head]] = defaultdict(list)
        self.head: dict[str, Head] = {}
        self.under: dict[str, set[str]] = defaultdict(set)                    # entry → the meanings of its reflexes
        self.gloss: dict[str, str] = {}                                       # CDIAL's word → its meaning
        rows, glosses = {}, {}
        for row in self.read(repository / "cldf/forms.csv"):
            if row["Language_ID"] == "Indo-Aryan" and re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", row["ID"]):
                if "ext:" not in row["Tags"] and not row["Redirect"]:         # not the build's own extended stems
                    head = Head(row["ID"], row["Original"] or row["Form"], row["Gloss"])
                    self.head[head.ident] = head
                    self.heads[sanskrit(head.form)].append(head)
            elif re.search(r"(?:^|;)CDIAL(?:\[|;|$)", row["Source"]):
                glosses[row["ID"]] = self.gloss[row["ID"]] = row["Gloss"]
                if row["Language_ID"] in (language, *donors):
                    rows[row["ID"]] = row
        for edge in self.read(repository / "cldf/edges.csv"):
            child, parent = edge["Child_ID"], edge["Parent_ID"]
            if edge["Rank"] != "1":
                continue
            if child in glosses:
                self.under[parent.split("-")[0]].add(glosses[child])
            if child in rows and edge["Kind"] in ("reflex", "borrowed"):
                row = rows[child]
                word = Word(child, row["Form"], row["Gloss"], parent, edge["Kind"])
                self.words[row["Language_ID"], spelling(word.form)].append(word)

    @staticmethod
    def read(path: Path):
        with path.open(encoding="utf-8", newline="") as handle:
            if handle.readline().startswith("version https://git-lfs"):
                raise SystemExit(f"{path} is a Git LFS pointer; fetch the real file first (git lfs pull)")
            handle.seek(0)
            yield from csv.DictReader(handle)

    # ------------------------------------------------------------------ the three questions

    def same_word(self, form: str, meaning: str, named: str = "") -> Match:
        """CDIAL's own placing of this word. ``form`` is the form after the sound profile.

        ``named`` is the entry of the Sanskrit word that the source gives as the origin, if it does. It
        decides where the meanings do not: between homonyms, or when the two books word the meaning apart.
        """
        found = self.words.get((self.language, spelling(form)), [])
        if not found:
            return Match()
        fitting = [w for w in found if (shares(meaning, w.gloss) if w.gloss else self.supports(w.parent, meaning))]
        parents = {(w.parent, w.kind) for w in fitting}
        rule = "same word and meaning in CDIAL"
        if len(parents) > 1:                                 # a word with a meaning beats one without
            parents = {(w.parent, w.kind) for w in fitting if w.gloss} or parents
        if len(parents) != 1 and named:
            agreeing = {(w.parent, w.kind) for w in found if w.parent.split("-")[0] == named.split("-")[0]}
            if len(agreeing) == 1:
                parents, rule = agreeing, "same word in CDIAL, under the Sanskrit word named here"
        if len(parents) == 1:
            parent, kind = next(iter(parents))
            root = parent.split("-")[0]
            others = {(w.parent, w.kind) for w in fitting if w.gloss and w.parent.split("-")[0] != root}
            return Match(parent, kind, rule, [self._show(w) for w in found if w.parent != parent], sorted(others))
        rule = "several CDIAL entries fit" if parents else "same form in CDIAL with another meaning"
        return Match(rule=rule, rejected=[self._show(w) for w in found])

    def etymon(self, forms: list[str], meaning: str = "", gloss: str = "") -> Match:
        """The one CDIAL entry whose headword is among ``forms``, Sanskrit words named as the origin.

        ``gloss`` is the meaning that the source gives the Sanskrit word, ``meaning`` that of its own word.
        """
        found = {h.ident: h for form in forms for key in stems(form) for h in self.heads.get(key, ())}
        for ident in [i for i in found if "-" in i and i.split("-")[0] in found]:
            del found[ident]                                 # an article and one of its own sub-forms
        starred = any(form.lstrip().startswith("*") for form in forms)
        attested = {i: h for i, h in found.items() if h.form.lstrip().startswith("*") == starred}
        found = attested or found                            # a word cited without a star is not a reconstruction
        if not found:
            return Match(rule="CDIAL has no such headword")
        shown = [self._show(h) for h in found.values()]
        accented = {unicodedata.normalize("NFC", f.split(" ")[0].strip("-*")) for f in forms}
        accented |= {re.sub("(?:ḥ|m)$", "", f) for f in accented}
        tests = (
            lambda h: bool(gloss) and shares(gloss, h.gloss),
            lambda h: shares(meaning, h.gloss),
            lambda h: self.supports(h.ident, meaning),
            lambda h: re.sub("[0-9¹²³⁴⁵⁶⁷⁸⁹⁰*-]", "", unicodedata.normalize("NFC", h.form)) in accented,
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

    def donor(self, language: str, form: str, meaning: str) -> Match:
        """The word of another modern language that this one was borrowed from. ``parent`` is that word's ID."""
        found = self.words.get((language, spelling(form)), [])
        fitting = [w for w in found if w.gloss and shares(meaning, w.gloss)] or [w for w in found if not w.gloss]
        parents = {w.parent for w in fitting}
        shown = [self._show(w) for w in found]
        if len(parents) == 1:
            return Match(fitting[0].ident, "borrowed", "CDIAL prints the lender's word", shown)
        return Match(rule="several words of the lender fit" if parents else "lender's word has another meaning" if found
                     else "CDIAL does not print the lender's word", rejected=shown)

    def supports(self, ident: str, meaning: str) -> bool:
        """Whether the meaning shares a content word with an entry's headword or its reflexes.

        ``ident`` may also be a word that lent others (``f_…``): then it is that word and its loans.
        """
        head = self.head.get(ident)
        own = head.gloss if head else self.gloss.get(ident, "")
        return shares(meaning, "; ".join([own, *self.under.get(ident.split("-")[0], ())]))

    @staticmethod
    def _show(item: Word | Head) -> str:
        where = getattr(item, "parent", item.ident)
        return f"{where} {item.form} '{item.gloss}'"


if __name__ == "__main__":
    # match.py N form "meaning"  – look one word up
    cdial = Cdial(Path(__file__).resolve().parents[5], sys.argv[1])
    print(cdial.same_word(sys.argv[2], sys.argv[3]))
    print(cdial.etymon([sys.argv[2]], sys.argv[3]))
