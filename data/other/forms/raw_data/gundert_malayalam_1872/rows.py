"""Jambu's rows: one for every word of the dictionary, and one for every other spelling or form printed beside it."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from book import Book, Form, Word
from etymology import Origins
from gloss import Glosses
from links import FOUND_BY, Links
from malayalam import LETTER, VIRAMA
from notes import Notes
from parents import Parents
from words import joined, translit, variant, written

FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
    "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source",
]
LANGUAGE = "Malayalam"
NAMED = re.compile(r"⟨([^⟩]*)⟩")
CITED = re.compile(r"<i>([^<]*)</i>")
CONTENT = re.compile(r"[a-z]{3,}")
SENSE = re.compile(r"(?:^|(?<= ))(\d+)\. ")
REMARK = re.compile(r"(?:^|(?<=[;.] ))(\d+(?:, \d+)*): ")
VERBAL = {"verb", "tr", "intr"}                                             # said of a word, and so also of another word for the same thing
FORMED = {"caus", "denom", "noun", "participle", "ppp", "conjunctive-participle", "inf", "neg", "pass", "intensive", "desiderative", "diminutive",
          "pl", "f"}                                                        # labels that call a word a form of another
SHARED = {"noun", "adj", "adv", "num", "pron", "interj", "onomatopoeia", "proper-noun"}
EMPTY = set("the and for with from who which that one its his her their not are was were has have had being having any some other another used said also "
            "etc esp especially kind sort species name called into upon out off over under all very".split())


def content(text: str) -> set[str]:
    """The words of a meaning that say something."""
    return {re.sub(r"(?<=...)s$", "", word) for word in CONTENT.findall(text.lower()) if word not in EMPTY}


def stem(form: str) -> str:
    """capala for capalam, as the book names a Sanskrit word in its remarks."""
    return re.sub(r"[mn]$", "", form)


def sentence(text: str) -> str:
    """The line on the origin of a word as a sentence."""
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "?", "!")) else text + "."


def numbered(gloss: str) -> str:
    """``1. dog 2. cat`` as ``(1) dog; (2) cat``: concepts.py links only meanings that are numbered in this way."""
    before, *parts = SENSE.split(gloss)
    if not parts:
        return gloss
    if before and not before.endswith(": ") or parts[::2] != [str(number) for number in range(1, len(parts) // 2 + 1)]:
        raise ValueError(f"meanings out of order: {gloss}")
    return before + "; ".join(f"({number}) {meaning.strip()}" for number, meaning in zip(parts[::2], parts[1::2]))


def printed(gloss: str) -> str:
    """A meaning as the row gives it: numbered, without a leading "also", and with a question mark behind the word that it doubts."""
    gloss = re.sub(r"(^|\(\d\) )also (?=\w)", r"\1", numbered(gloss))
    return re.sub(r"(^|\(\d\) )\? ([^;]+)", r"\1\2 (?)", gloss)


def referred(remark: str) -> str:
    """``2: poetic``, a remark on the second meaning, as ``(2) poetic``."""
    return REMARK.sub(r"(\1) ", remark)


class Rows:
    def __init__(self, book: Book, folder: Path):
        self.book = book
        self.glosses = Glosses(book, folder)
        self.origins = Origins(book, self.glosses, folder)
        self.notes = Notes(book, self.glosses)
        self.parents = Parents(book)
        self.links = Links(folder)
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
        if top.group:                                                      # ``(വി): വിദൂഷകൻ``: the book's reminder of what the following words begin with
            return f"{word.source[:-1]}, s.v. {translit(top.group.strip(' :'), '')}]"
        return word.source if top is word or not top.native else f"{word.source[:-1]}, s.v. {written(top.native, self.sanskrit(top))}]"

    @staticmethod
    def sanskrit(word: Word) -> bool:
        return "S" in word.par.languages or bool(word.up and "S" in word.up.par.languages)

    def add(self, word: Word, key: str, form: Form, tags: list[str], loan: list[str], like: str, **values: str) -> None:
        """``loan``: the tags that follow from what the book says of the origin; ``like``: the key of the row whose origin this one shares."""
        sanskrit = self.sanskrit(word) or "loan:Sanskrit" in loan and "Tdbh" not in word.par.languages
        row = dict.fromkeys(FIELDS, "") | {
            "Language_ID": LANGUAGE, "Form": written(form.native, sanskrit), "Native": form.native,
            "Source": self.source(word), "Entry_Key": key, "Tags": " ".join(dict.fromkeys(tags + self.links.tags(key, like, loan))), **values}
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
            for number, form in enumerate(word.forms[1:] + word.beside, 1):
                self._further(word, number, form)
        order = {word: number for number, word in enumerate(self.book.words)}
        place = {key: order[word] for word, keys in self.made.items() for key in keys}
        self.forms.sort(key=lambda row: place[row["Entry_Key"]])           # behind the word beside which they are printed
        self.links.attach(self.forms)
        self._credit()

    def _rows_of(self, word: Word) -> set[str]:
        """The row of a word and, where it is a spelling, that of its main word."""
        home = self.home(word)
        return {home.key, self.main.get(home, home).key}

    def _credit(self) -> None:
        """Name Claude behind each base word that the book does not give itself, by its order or by its own words.

        The order gives the words under which a word is printed: the main word, the word before it where it is printed a step
        deeper, the word in whose paragraph it is explained, or beside which it stands. A label such as CV. (causative verb) or
        VN. (verbal noun) says that the word is formed from one before it in the article.
        """
        rows = {row["Entry_Key"]: row for row in self.forms}
        before: dict[tuple[int, int], set[str]] = defaultdict(set)
        for word, keys in self.made.items():
            above = [self.parents.at.get((word.page, word.entry, word.paragraph))] if word.run else []
            top = word
            while top.up:
                top = top.up
                above.append(top)
            if top.group:
                above.append(self.parents.group(top))
            given = {key for other in filter(None, above) for key in self._rows_of(other)}
            if FORMED & set(self.notes.grammar(word)):
                given |= before[word.page, word.entry]
            before[word.page, word.entry] |= self._rows_of(word)
            for key in keys:
                row = rows[key]
                bases = [base for base in row["Derivation_Parent_Keys"].split("|") if base]
                beside = self._rows_of(word) if key != word.key else set()
                named = {stem(name) for name in CITED.findall(row["Etymology"] + row["Notes"])}
                if any(base not in given | beside and stem(rows[base]["Form"]) not in named for base in bases):
                    row["Link_Source"] = FOUND_BY

    def _tags(self, word: Word) -> tuple[list[str], list[str], str]:
        """The tags, the notes and the origin of a word."""
        line = self.origins.line(word)
        tags, notes = self.notes.read(word, line)
        senses = [text for _, text in self.glosses.meaning(word).senses]
        verbal = self.book.decision(word, f"verb {word.run}" if word.run else "verb") or word.native.endswith("ക") and senses and re.match(r"(?:\([^()]*\) ?)?to [a-z]", senses[0])
        if verbal and "verb" not in tags:                                  # by hand where the verb stands with its subject: ``cattle to snort``
            tags.append("verb")
        return tags, notes, line

    def _loan(self, word: Word) -> list[str]:
        loans = self.origins.loans(word)
        return ["loanword", *(f"loan:{name.replace(' ', '%20')}" for name in loans)] if loans else []

    def _word(self, word: Word) -> None:
        tags, notes, line = self._tags(word)
        main, base = self.main.get(word), self.base.get(word)
        self.add(
            word, word.key, word.forms[0], tags + ["multiword-expression"] * (" " in word.native) + ["alternate"] * bool(main),
            self._loan(word), main.key if main else "",
            Gloss=printed(self.glosses.meaning(word).gloss), Notes=referred("; ".join(notes)), Etymology=referred(sentence(line)) if line else "",
            Variant_Of_Key=main.key if main else "", Derivation_Parent_Keys=base.key if base else "")

    def _further(self, word: Word, number: int, form: Form) -> None:
        """A row for a word that is printed beside the first one, unless it has one of its own."""
        main = self.home(word)
        main = self.main.get(main, main)
        if (main.key, form.native) in self.taken:
            self.remarks[word].append(f"{form.native} has a row of its own: a spelling of {main.key}")
            return
        said = self.glosses.meaning(word)
        said = said if said.gloss else self.glosses.meaning(main)
        if form.sense and int(form.sense) > len(said.senses):
            raise ValueError(f"{word.key} has no meaning {form.sense}, which beside.csv gives to {form.native}")
        meaning = said.senses[int(form.sense) - 1][1] if form.sense else said.gloss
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
        if form.relation == "variant":
            general = [tag for tag in self._tags(word)[0] if not tag.startswith("dialect:")]
            relation = {"Variant_Of_Key": main.key}
        else:
            general = [tag for tag in self._tags(word)[0] if tag in SHARED or tag in VERBAL and form.native.endswith("ക")]
            decided = form.base or self.book.decision(word, f"base {number}" + f" {word.run}" * bool(word.run))
            base = main if form.inflected or form.gender else self.base.get(main)
            if decided:
                base = self.home(self.book.at(decided)) if decided != "none" else None
            relation = {"Derivation_Parent_Keys": base.key if base else ""}
        self.add(
            word, f"{word.key}:{'variant' if form.relation == 'variant' else 'also'}:{number}", form,
            [*general, *tags, *["alternate"] * (form.relation == "variant"), *["multiword-expression"] * (" " in form.native)],
            [] if form.native_word else self._loan(word), "" if form.native_word else main.key,
            Gloss=printed(meaning), Notes=referred("; ".join(notes)), **relation)
