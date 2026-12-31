"""Jambu's rows: one for every word of the dictionary, and one for every other spelling or form printed beside it."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from book import Book, Form, Word
from etymology import Origins
from gloss import Glosses
from malayalam import LETTER, VIRAMA
from notes import Notes, label_tags
from parents import Parents
from words import joined, variant, written

FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
    "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags",
]
LANGUAGE = "Malayalam"
NAMED = re.compile(r"⟨([^⟩]*)⟩")
CONTENT = re.compile(r"[a-z]{3,}")
EMPTY = set("the and for with from who which that one its his her their not are was were has have had being having any some other another used said also "
            "etc esp especially kind sort species name called into upon out off over under all very".split())


def content(text: str) -> set[str]:
    """The words of a meaning that say something."""
    return {re.sub(r"(?<=...)s$", "", word) for word in CONTENT.findall(text.lower()) if word not in EMPTY}


def sentence(text: str) -> str:
    """The line on the origin of a word as a sentence."""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "?", "!")) else text + "."


class Rows:
    def __init__(self, book: Book, folder: Path):
        self.book = book
        self.glosses = Glosses(book, folder)
        self.origins = Origins(book, self.glosses, folder)
        self.notes = Notes(book, self.glosses)
        self.parents = Parents(book)
        self.forms: list[dict[str, str]] = []
        self.made: dict[Word, list[str]] = defaultdict(list)             # the rows of each word
        self.remarks: dict[Word, list[str]] = defaultdict(list)          # what else the audit says about it
        self.elsewhere: dict[Word, Word] = {}                            # a mere pointer → the word that explains it
        self.main: dict[Word, Word] = {}                                 # another spelling → the word itself
        self.base: dict[Word, Word] = {}                                 # → the word that it is made from

    # ------------------------------------------------------------------ what belongs together

    def _explained(self) -> None:
        """Find the words that only point to the article where they are explained: ``⟨അടവി⟩ see ⟨അടക്ക⟩``."""
        spelled = defaultdict(list)
        for word in self.book.words:
            for form in word.forms:
                spelled[form.native].append(word)
        for word in self.book.words:
            meaning = self.glosses.meaning(word) if word.forms else None
            if not meaning or meaning.gloss and meaning.how in ("", "hand") or len(spelled[word.native]) < 2:
                continue
            own = {form.native for form in word.forms}
            named = {joined(re.sub(rf"[^{LETTER}]", "", part)) for text in NAMED.findall(word.text) for part in re.split(r"[,;&=()\s]", text)} - own
            articles = {(other.page, other.entry) for name in named for end in ("", VIRAMA) for other in spelled.get(name + end, ())}
            for other in spelled[word.native]:
                there = self.glosses.meaning(other)
                if other is not word and there.gloss and there.how in ("", "hand") and (other.page, other.entry) in articles:
                    self.elsewhere[word] = other
                    break

    def home(self, word: Word) -> Word:
        """The word whose row stands for this one."""
        return self.elsewhere.get(word, word)

    def _related(self) -> None:
        """Find the word of which each word is a spelling, or else the one that it is made from."""
        for word in self.book.words:
            if not word.forms or word in self.elsewhere:
                continue
            main = self.glosses.spelling(word)
            if main and self.home(main) is not word:
                self.main[word] = self.home(main)
        for word in self.main:
            seen = [word]
            while self.main[word] in self.main:                            # a spelling of another spelling
                self.main[word] = self.main[self.main[word]]
                seen.append(self.main[word])
                if len(seen) > 5:
                    raise ValueError(f"spellings in a circle: {[one.key for one in seen]}")
        for word in self.book.words:
            if word.forms and word not in self.elsewhere and word not in self.main:
                base = self.parents.parent(word)[0]
                if base and self.home(base) is not word:
                    self.base[word] = self.home(base)

    # ------------------------------------------------------------------ rows

    def source(self, word: Word) -> str:
        """The page, and for a word under another one the word to look for."""
        top = word
        while top.up:
            top = top.up
        return f"{word.source[:-1]}, s.v. {written(top.native, self.sanskrit(top))}]" if top is not word and top.native else word.source

    @staticmethod
    def sanskrit(word: Word) -> bool:
        return "S" in word.par.languages or bool(word.up and "S" in word.up.par.languages)

    def add(self, word: Word, key: str, form: Form, tags: list[str], **values: str) -> None:
        sanskrit = self.sanskrit(word) or "loan:Sanskrit" in tags and "Tdbh" not in word.par.languages
        row = dict.fromkeys(FIELDS, "") | {
            "Language_ID": LANGUAGE, "Form": written(form.native, sanskrit), "Native": form.native,
            "Source": self.source(word), "Entry_Key": key, "Tags": " ".join(dict.fromkeys(tags)), **values}
        self.forms.append({name: unicodedata.normalize("NFC", value) for name, value in row.items()})
        self.made[word].append(key)

    def build(self) -> None:
        self._explained()
        self._related()
        for word in self.book.words:
            if word.forms and word not in self.elsewhere:
                self._word(word)
        self.taken = {(row["Variant_Of_Key"] or row["Entry_Key"], row["Native"]) for row in self.forms}
        for word in self.book.words:
            for number, form in enumerate(word.forms[1:], 1):
                self._further(word, number, form)
        order = {word: number for number, word in enumerate(self.book.words)}
        place = {key: order[word] for word, keys in self.made.items() for key in keys}
        self.forms.sort(key=lambda row: place[row["Entry_Key"]])           # behind the word beside which they are printed

    def _tags(self, word: Word) -> tuple[list[str], list[str], str]:
        """The tags, the notes and the origin of a word."""
        line = self.origins.line(word)
        tags, notes = self.notes.read(word, line)
        senses = [text for _, text in self.glosses.meaning(word).senses]
        if word.native.endswith("ക") and senses and all(re.match(r"(?:\([^()]*\) ?)?to [a-z]", text) for text in senses) and "verb" not in tags:
            tags.append("verb")
        return tags, notes, line

    def _loan(self, word: Word) -> list[str]:
        loans = self.origins.loans(word)
        return ["loanword", *(f"loan:{name.replace(' ', '%20')}" for name in loans)] if loans else []

    def _word(self, word: Word) -> None:
        tags, notes, line = self._tags(word)
        main, base = self.main.get(word), self.base.get(word)
        self.add(
            word, word.key, word.forms[0], tags + ["multiword-expression"] * (" " in word.native) + ["alternate"] * bool(main) + self._loan(word),
            Gloss=self.glosses.meaning(word).gloss, Notes="; ".join(notes), Etymology=sentence(line) if line else "",
            Variant_Of_Key=main.key if main else "", Derivation_Parent_Keys=base.key if base else "")

    def _further(self, word: Word, number: int, form: Form) -> None:
        """A row for a word that is printed beside the first one, unless it has one of its own."""
        main = self.home(word)
        main = self.main.get(main, main)
        if (main.key, form.native) in self.taken:
            return
        meaning = self.glosses.meaning(word).gloss or self.glosses.meaning(main).gloss
        pointer = word in self.elsewhere or not meaning                    # ``⟨ഭഗവതി, ഭഗവാൻ⟩ see ⟨ഭഗം⟩``
        for other in self.book.find(form.native, but=word):
            if other in self.elsewhere or other is main:
                continue
            if pointer or other.native == form.native and (
                    content(meaning) & content(self.glosses.meaning(other).gloss) or self.main.get(other) is main):
                self.remarks[word].append(f"{form.native} has a row of its own: {other.key}")
                return
        self.taken.add((main.key, form.native))
        tags, notes = self.notes.further(word, form)
        general = [tag for tag in self._tags(word)[0] if not tag.startswith("dialect:")] if form.relation == "variant" else []
        relation = {"Variant_Of_Key": main.key} if form.relation == "variant" else {}
        if form.relation == "beside":
            base = main if {"f", "fem", "pl", "plur", "Pl"} & set(form.labels) else self.base.get(main)
            relation = {"Derivation_Parent_Keys": base.key if base else ""}
        self.add(
            word, f"{word.key}:{'variant' if form.relation == 'variant' else 'also'}:{number}", form,
            [*general, *tags, *["alternate"] * (form.relation == "variant"), *["multiword-expression"] * (" " in form.native), *self._loan(word)],
            Gloss=meaning, Notes="; ".join(notes), **relation)
