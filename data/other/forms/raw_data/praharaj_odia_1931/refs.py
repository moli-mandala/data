"""Find the entry that ``X (ଦେଖ)`` or ``X (See)`` points to."""

from __future__ import annotations

import collections
import re
from collections.abc import Iterator

from headwords import letters
from labels import pattern
from odia import fold_printed, printed, tidy

LOOSE = [(re.compile(tidy(wrong)), letter) for wrong, letter in (       # the letters that the page heads call interchangeable
    ("[ଯୟ]", "ଜ"), ("[ଵୱ]", "ବ"), ("ଳ", "ଲ"), ("ଖ୍[ଯୟ]|ଖ୍ଜ", "କ୍ଷ"), ("[ଶଷ]", "ସ"), ("[ଣଙଞ]", "ନ"), ("ଡ଼", "ଡ"), ("ଢ଼", "ଢ"), ("ୀ", "ି"), ("ୂ", "ୁ"),
    ("ଈ", "ଇ"), ("ଊ", "ଉ"), ("[ନମ]୍|ଁ", "ଂ"), (r"[୍\s().,-]", ""))]
KIND = pattern(r"^(?:ପ୍ରସିଦ୍ଧ|ଅଶୁଦ୍ଧ|ଶୁଦ୍ଧ|ନାମ|ସ୍ତ୍ରୀ)\s+|\s+(?:ଗଛ|ବୃକ୍ଷ|ଲତା|ମାଛ|ମତ୍ସ୍ୟ|ପୋକ|କୀଟ|ପକ୍ଷୀ|ଘାସ|ତୃଣ|ଶାଗ|ଶାକ|ଫଳ|ଫୁଲ|ପୁଷ୍ପ|ଚଢ଼େଇ|ସାପ|ଧାନ|ରୋଗ|ଧାତୁ|ଛନ୍ଦ|ନଦୀ|ପର୍ବତ|ତୀର୍ଥ|ଶବ୍ଦ(?:ର.*)?|ଶବ୍ଦର ଅର୍ଥ.*|ତଳେ.*|ନୋଟ.*)$|(?<=[^\s])(?:ଗଛ|ବୃକ୍ଷ|ମାଛ)$")

AROUND = pattern(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff\u0900-\u097f][^\u0b00-\u0b7f]*|\s*(?:ଇତ୍ୟାଦି|ପ୍ରଭୃତି).*$|\s+ଶବ୍ଦ(?:ରେ)?(?:\s.*)?$|(?<=[^\s])ର (?:ସ୍ତ୍ରୀଲିଙ୍ଗ|ସ୍ତ୍ରୀ|ଣିଜନ୍ତ|ବିକଳ୍ପ|ଅନ୍ୟ ?ରୂପ|ରୂପ).*$")    # words around the name


def exact(text: str) -> str:
    return re.sub(r"[\s().,\-—–]", "", tidy(text))


def loose(text: str) -> str:
    text = tidy(text)
    for expression, letter in LOOSE:
        text = expression.sub(letter, text)
    return text


def shorter(key: str) -> set[str]:
    return {key} | {key[:i] + key[i + 1:] for i in range(len(key))}


class Index:
    def __init__(self):
        self.exact: dict[str, list[int]] = collections.defaultdict(list)
        self.loose: dict[str, list[int]] = collections.defaultdict(list)
        self.roman: dict[str, list[int]] = collections.defaultdict(list)
        self.near: dict[str, set[str]] = {}

    def add(self, number: int, words: list[str], roman: str) -> None:
        for word in words:
            for table, key in ((self.exact, exact(word)), (self.loose, loose(word))):
                if key and number not in table[key][-1:]:
                    table[key].append(number)
        key = letters(fold_printed(roman))
        if key and number not in self.roman[key][-1:]:
            self.roman[key].append(number)

    def candidates(self, form: str, roman: str = "") -> Iterator[tuple[list[int], str]]:
        """Numbers of the entries that a reference can mean, and how they were found; the surest first."""
        form = AROUND.sub(" ", re.sub(r"\([^()]*\)|\([^()]*$", " ", form)).strip()
        bare = KIND.sub("", form).strip()
        for word in dict.fromkeys((form, bare)):
            for table, key, how in ((self.exact, exact(word), "exact"), (self.loose, loose(word), "loose")):
                if key and table.get(key):
                    yield table[key], how
        for key in dict.fromkeys((letters(fold_printed(roman)), letters(printed(form)), letters(printed(bare)))):
            if key and self.roman.get(key):
                yield self.roman[key], "roman"
        if len(loose(bare)) >= 4:
            found = self.nearby(loose(bare)) - {loose(bare)}
            if len(found) == 1:
                yield self.loose[found.pop()], "near"

    def find(self, form: str, roman: str = "") -> tuple[list[int], str]:
        return next(self.candidates(form, roman), ([], ""))

    def nearby(self, key: str) -> set[str]:
        """Other spellings with one letter more, less or changed."""
        if not self.near:
            self.near = collections.defaultdict(set)
            for other in self.loose:
                if len(other) >= 4:
                    for part in shorter(other):
                        self.near[part].add(other)
        out = set()
        for part in shorter(key):
            for other in self.near.get(part, ()):
                if abs(len(other) - len(key)) <= 1:
                    out.add(other)
        return out
