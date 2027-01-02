"""The meanings of the words, in plain English: abbreviations written out, references followed, senses numbered."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path

from book import Book, Word
from english import expand
from words import begin, joined, latin, translit, variant

WORD = re.compile(r"[A-Za-zÀ-ɏ̀-ͯ'’-]+")
NAME = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])+")
SEPARATOR = re.compile(r"([.;:!?]\s+(?:[\"“(]\s*)?|[—–]\s*|\(\s*)([A-Z][a-z]+)(?![À-ɏḀ-ỿ̀-ͯ])")
MALAYALAM = re.compile(r"⟨([^⟩]*)⟩")
ROMAN = re.compile(r"\b(?:I{1,3}|IV)\b")
LIGATURES = str.maketrans({"æ": "ae", "œ": "oe", "Æ": "Ae", "Œ": "Oe"})
OPENING = re.compile(r"^((?:(?:perhaps|probably|also|for instance|in compounds):? )?)([A-Z][A-Za-zÀ-ɏḀ-ỿ̀-ͯ'’-]*)")
LITERAL = re.compile(r"\(((?!(?:in|with|of|as|also|before|bef|often|from|fr|for|rare|old|or|and|done|said|song|loc|mod|vu|fig|abusing)\b)[a-z][A-Za-z '’,?-]{2,60})\)"
                     r"\s*[.,;:]?\s*(?:[—–-]\s*)?(?=[A-Za-z0-9])")           # (drinking twice), an elephant


@dataclass
class Meaning:
    """What a word means: (number in the book, text) of each sense, and the word that a meaning was taken from."""

    senses: list[tuple[str, str]] = field(default_factory=list)
    how: str = ""                                          # "", "hand", "=", "id.", "see", "Tdbh"
    target: Word | None = None
    others: dict[str, Word] = field(default_factory=dict)  # sense → the word whose meaning it took
    literal: str = ""                                      # what the word means literally: (not falling) Vishṇu

    @property
    def gloss(self) -> str:
        """The senses, numbered anew if there are several. A meaning that is a quotation as a whole stands without its marks."""
        if len(self.senses) != 1:
            return " ".join(f"{n}. {text}" for n, (_, text) in enumerate(self.senses, 1))
        text = self.senses[0][1]
        return text[1:-1] if re.fullmatch(r'"[^"]*"', text) else text

    def shown(self, number: str) -> str:
        """The number under which a sense of the book is shown: "" for the only one, None if it is not shown."""
        if len(self.senses) < 2:
            return "" if self.senses and self.senses[0][0] in ("", number) else None
        return next((str(n) for n, (old, _) in enumerate(self.senses, 1) if old == number), None)


class Glosses:
    def __init__(self, book: Book, folder: Path):
        self.book = book
        self.capital = set((folder / "capitals.txt").read_text(encoding="utf-8").split())
        with (folder / "names.csv").open(encoding="utf-8", newline="") as table:
            self.names = {row["printed"]: row["shown"] for row in csv.DictReader(table)}
        self.before, self.after, self.done = {}, {}, {}
        rows = [word for word in book.words if word.forms and not word.run]
        for one, two in zip(rows, rows[1:]):
            self.before[two], self.after[one] = one, two

    def lower(self, word: str) -> str:
        """The first word of a meaning in small letters, unless it is a name; an Indian word keeps its capital."""
        plain = re.fullmatch(r"[A-Z][a-z][A-Za-z'’-]*|A", word)
        name = word in self.capital or re.sub(r"['’]s$", "", word) in self.capital
        return word[0].lower() + word[1:] if plain and not name else word

    def named(self, text: str) -> str:
        """One spelling for each name: the book has Kr̥ṣṇa as Cr̥shṇa, Cr̥shna, Kr̥shṇa and five more.

        ``æ`` and ``œ`` become two letters, as the other sources of Jambu write them: Nymphaea, diarrhoea."""
        return NAME.sub(lambda m: self.names.get(m.group(0), m.group(0)), text.translate(LIGATURES))

    def clean(self, text: str) -> str:
        text = text.translate(LIGATURES)
        text = re.sub(r"^[Ii]n (⟨[^⟩]*⟩),? (?=[A-Za-z(])", r"(in \1) ", text)                  # a word that is used only in the one phrase
        text = MALAYALAM.sub(lambda m: translit(joined(m.group(1))), text)
        text = re.sub(r"(?<=[a-z])- (?!(?:or|and|&|to)\b)(?=[a-z])", "-", expand(text)).strip()            # morning- star, at the end of a line
        text = re.sub(r"(?<=[a-z]{3})(?<!\betc)\. (?=[a-z])", "; ", text)                          # slight acquaintance. So. experience
        text = OPENING.sub(lambda m: m.group(1) + self.lower(m.group(2)), text)
        return SEPARATOR.sub(lambda m: m.group(1) + self.lower(m.group(2)), text)

    # ------------------------------------------------------------------ references

    def target(self, word: Word, refer: str) -> Word | None:
        """The one word of the dictionary that a reference names; ``⟨അരു⟩ II`` is the second one of that spelling."""
        which = ROMAN.search(MALAYALAM.sub("⟨⟩", refer))
        for name in MALAYALAM.findall(refer):
            short = f"⟨{name}⟩—" in word.text.replace("⟩ —", "⟩—")                      # ⟨കുമിറുക⟩ see ⟨കുമു⟩ —
            for part in re.split(r"\s*[,&]\s*", name):
                native = joined(part).strip(" .:?")
                whole = begin(word.native, native) if short and part == name else ""
                if whole and self.book.find(whole, but=word):
                    native = whole
                if which:
                    same = [other for other in self.book.find(native) if other.step == 0]
                    at = ("I", "II", "III", "IV").index(which.group(0))
                    if at < len(same) > 1 and same[at] is not word:
                        return same[at]
                    continue
                found = self.book.find(native, but=word)
                if len(found) == 1:
                    return found[0]
        return None

    def follow(self, word: Word, how: str, refer: str) -> tuple[Word | None, str]:
        """(word, numbers of its senses) that a reference points to."""
        numbers = (re.search(r"[⟩.IV] ([\d,]+)$", refer) or [None, ""])[1]
        if how == "id." or refer.startswith("prec."):
            return self.before.get(word), numbers
        if refer.startswith("foll."):
            return self.after.get(word), numbers
        return self.target(word, refer), numbers

    def borrowed(self, word: Word, how: str, refer: str) -> tuple[list[tuple[str, str]], Word | None]:
        """The senses that a word takes from the one it refers to; none when it is not clear which."""
        other, numbers = self.follow(word, how, refer)
        if not other:
            return [], None
        senses = self.meaning(other).senses
        if numbers:
            return [(number, text) for number, text in senses if number in numbers.split(",")], other
        whole = len(senses) == 1 or how == "id." or refer[:5] in ("prec.", "foll.") or variant(word.native, other.native)
        return (senses if whole else []), other

    def same(self, word: Word) -> Word | None:
        """The word that this one stands for: the one that it refers to, or the one that is named in editorial.csv."""
        key = self.book.decision(word, "same")
        if key:
            return self.book.at(key)
        found = [self.follow(word, how, refer)[0] for how, refer in word.par.refers]
        return next((other for other in found if other), None)

    def spelling(self, word: Word) -> Word | None:
        """The word of which this one is only another spelling: ``⟨കവുങ്ങു⟩ see ⟨കമുങ്ങു⟩``."""
        if word.run:                                       # ``variant 2``: the key of the word of which the second one here is a spelling
            key = self.book.decision(word, f"variant {word.run}")
            return self.book.at(key) if key else None
        decided, meaning = self.book.decision(word, "variant"), self.meaning(word)
        if decided == "none" or not meaning.target:
            return None
        if decided == "yes" or meaning.how in ("=", "see") and variant(word.native, meaning.target.native):
            return meaning.target
        return None

    # ------------------------------------------------------------------ meanings

    def meaning(self, word: Word) -> Meaning:
        if word not in self.done:
            self.done[word] = Meaning()                    # a reference that comes back here finds nothing
            self.done[word] = self._meaning(word)
            self.done[word].senses = [(number, self.named(latin(text))) for number, text in self.done[word].senses]
        return self.done[word]

    def _meaning(self, word: Word) -> Meaning:
        fixed = word.meaning or self.book.decision(word, "gloss")
        if fixed == "=":                                   # all senses of the word that it refers to
            other = self.same(word)
            return Meaning(list(self.meaning(other).senses) if other else [], "=", other)
        if fixed and fixed != "none":
            parts, other = re.split(r"(?:^|\s)(\d)\. ", fixed), self.same(word) if self.book.decision(word, "variant") == "yes" else None
            if len(parts) > 2 and not parts[0]:
                return Meaning([(number, text.strip()) for number, text in zip(parts[1::2], parts[2::2])], "hand", other)
            return Meaning([("", fixed)], "hand", other)
        out = Meaning()
        if fixed == "none" and self.book.decision(word, "same") == "none":     # not even the meaning of the word to which it points
            return out
        for sense in word.par.senses if not fixed else ():
            alone = self.book.decision(word, f"gloss {sense.number}") if sense.number else None
            if alone:                                      # the meaning of this one sense, which stands behind an example
                if alone != "none":
                    out.senses.append((sense.number, alone))
                continue
            literal = LITERAL.match(sense.meaning) if not out.senses and not word.par.literal else None
            if not literal and not sense.number and len(word.par.senses) > 1:          # (killer). 1. Kāma 2. a husband
                literal = LITERAL.match(sense.meaning + " .1")
            if literal:
                out.literal = literal.group(1)
            text = self.clean(sense.meaning[literal.end():] if literal else sense.meaning)
            if not out.senses:                             # ``Tīṇṭal, esp. atmospheric pollution``: nothing went before
                text = re.sub(r"^(?:especially|chiefly|mostly):? (?!of )", "", text)
            if text.startswith("of ") and "N. pr" in word.par.labels + sense.labels:       # N. pr. of men
                text = "name " + re.sub(r"(?<=^of )(?:wo)?man\b", lambda m: m.group(0)[:-2] + "en", text)
            if not text:
                for how, refer in sense.refers:
                    if how != "=" and how != "id.":
                        continue
                    senses, other = self.borrowed(word, how, refer)
                    if senses and other:
                        text = "; ".join(t for _, t in senses)
                        out.others[sense.number] = other
                        break
            if text:
                out.senses.append((sense.number, text))
        if out.senses:
            return out
        for how, refer in word.par.refers + [("Tdbh", f"⟨{word_}⟩") for word_ in self.tadbhava(word)]:
            if how not in ("=", "id.", "i. q.", "i.q.", "the same as", "same as", "see", "see also", "see under", "Tdbh"):
                continue
            senses, other = self.borrowed(word, how, refer)
            if senses and other and (how[:3] != "see" or variant(word.native, other.native)):
                return Meaning(list(senses), "see" if how[:3] == "see" else how, other)
        return out

    def literal(self, word: Word) -> str:
        """What a word means literally, as the book gives it in brackets before the meaning."""
        text = self.book.decision(word, "literal") or word.par.literal or self.meaning(word).literal
        return "" if text == "none" else text

    @staticmethod
    def tadbhava(word: Word) -> list[str]:
        """The Sanskrit words of which this one is a changed form: ``Tdbh. ⟨ഹിമം⟩``."""
        if "Tdbh" not in word.par.languages:
            return []
        return [name for text in word.par.origin if re.match(r"\s*(?:Tdbh\b|fr\.)", text) for name in MALAYALAM.findall(text)[:1]]
