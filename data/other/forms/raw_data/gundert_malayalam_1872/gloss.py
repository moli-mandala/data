"""The meanings of the words, in plain English: abbreviations written out, references followed, senses numbered."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from book import Book, Word
from english import expand
from words import translit

WORD = re.compile(r"[A-Za-zÀ-ɏ̀-ͯ'’-]+")
SEPARATOR = re.compile(r"([.;:!?]\s+(?:[\"“(]\s*)?|[—–]\s*|\(\s*)([A-Z][a-z]+)")


class Glosses:
    def __init__(self, book: Book, folder: Path):
        self.book = book
        self.capital = set((folder / "capitals.txt").read_text(encoding="utf-8").split())
        self.before, self.after = {}, {}
        for one, two in zip(book.words, book.words[1:]):
            self.before[two], self.after[one] = one, two

    def lower(self, word: str) -> str:
        """The first word of a meaning in lower case, unless it is a name."""
        return word if word in self.capital or not re.match(r"[A-Z][a-z]", word) and word != "A" else word[0].lower() + word[1:]

    def clean(self, text: str) -> str:
        text = re.sub(r"⟨([^⟩]*)⟩", lambda m: translit(m.group(1)), text)
        text = expand(text).strip()
        text = re.sub(r"^[A-Z][A-Za-z'’-]*", lambda m: self.lower(m.group(0)), text)
        return SEPARATOR.sub(lambda m: m.group(1) + self.lower(m.group(2)), text)

    def own(self, word: Word) -> list[str]:
        """The meanings printed at the word itself."""
        return [text for text in (self.clean(sense.meaning) for sense in word.par.senses) if text]

    @staticmethod
    def number(senses: list[str]) -> str:
        return senses[0] if len(senses) == 1 else " ".join(f"{n}. {text}" for n, text in enumerate(senses, 1))
