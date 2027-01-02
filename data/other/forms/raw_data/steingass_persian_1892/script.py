"""The book's Persian script: one shape for each letter, and how well a roman form fits a Persian spelling."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

MARKS = re.compile("[\u064b-\u0652\u0670]")
HAMZA = "ءئأإؤ"


def plain_script(text: str) -> str:
    """Letters as they are usually encoded for Persian, without the joiners and positional forms of DSAL's copy."""
    text = re.sub("[\u200b-\u200f\u0640\ufeff]", "", unicodedata.normalize("NFC", text))
    text = "".join(unicodedata.normalize("NFKC", ch) if "\ufb50" <= ch <= "\ufeff" else ch for ch in text)
    text = text.translate(str.maketrans({"ك": "ک", "ڱ": "گ", "ي": "ی", "ى": "ی", "ہ": "ه", "ھ": "ه", "ڀ": "پ"}))
    for letter, with_hamza in (("ا", "أ"), ("و", "ؤ"), ("ی", "ئ"), ("ه", "ۀ")):
        text = re.sub(letter + "\\s?[\u0674\u0654]", with_hamza, text)
    text = re.sub("\\s?[\u0674\u0654]", "ء", text)
    text = re.sub("\\s+(?=[\u064b-\u0652\u0670])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def letters(text: str) -> str:
    """Only the letters of a Persian spelling."""
    text = MARKS.sub("", plain_script(text)).replace("ۀ", "ه")
    return re.sub(r"[^\w]", "", text)


# ------------------------------------------------------------------------------------------ roman letters

SOUNDS = {
    "g̠ẖ": "غ", "ḵẖ": "خ", "sˌh": "سه", "zˌh": "زه", "ch": "چ", "sh": "ش", "zh": "ژ", "s̤": "ث", "t̤": "ط", "z̤": "ظ",
    "ḥ": "ح", "ṣ": "ص", "ẓ": "ض", "ẕ": "ذ", "ẉ": "و", "b": "ب", "p": "پ", "t": "ت", "j": "ج", "d": "د", "r": "ر",
    "z": "ز", "s": "س", "ʻ": "ع", "f": "ف", "q": "ق", "k": "ک", "g": "گ", "l": "ل", "m": "م", "n": "ن", "ṃ": "ن",
    "w": "و", "v": "و", "h": "ه", "y": "ی", "ʼ": "ء",
}
SOUNDS = {unicodedata.normalize("NFC", k): v for k, v in SOUNDS.items()}
LONG = {"ā": "اآأ", "ī": "یئ", "ū": "وؤ", "e": "یئ", "o": "وؤ", "ai": "یئ", "au": "وؤ", "á": "یا"}
SOUND = re.compile("|".join(sorted([*SOUNDS, *LONG, "a", "i", "u"], key=len, reverse=True)))
SUN = set("تثدذرزسشصضطظلن")
SAME = str.maketrans({"ō": "o", "ē": "e", "î": "ī", "â": "ā", "à": "ā", "û": "ū", '"': "ʻ"})


def sounds(roman: str) -> list[tuple[str, bool, bool, str]]:
    """(sound, first of its word?, last of its word?, word)."""
    out = []
    roman = unicodedata.normalize("NFC", roman).replace('"', "ʻʻ").translate(SAME)
    for word in re.findall(r"[^\s\-=.,?()]+", roman):
        found = SOUND.findall(word)
        out += [(sound, i == 0, i == len(found) - 1, word) for i, sound in enumerate(found)]
    return out


@lru_cache(maxsize=200_000)
def misfit(persian: str, roman: str) -> float:
    """How many letters or sounds have to be changed so that ``roman`` can be read from ``persian``: 0 for a fit."""
    a, b = letters(persian), sounds(roman)
    rows, size = len(b), len(a)
    best = [[99.0] * (size + 1) for _ in range(rows + 1)]
    best[rows][size] = 0.0
    for i in range(rows, -1, -1):
        for j in range(size, -1, -1):
            if i < rows or j < size:
                best[i][j] = min(best[i][j], *(cost + best[i + di][j + dj] for cost, di, dj in _steps(a, b, i, j)))
    return best[0][0]


def _steps(a: str, b: list, i: int, j: int):
    """The ways on from sound ``i`` and letter ``j``: (cost, sounds taken, letters taken)."""
    ahead = a[j] if j < len(a) else ""
    if ahead:
        yield 1, 0, 1
        if i and (ahead in HAMZA or ahead == "ه" and b[i - 1][0] == "a" and i < len(b)):       # bahra-war
            yield .1, 0, 1
    if i == len(b):
        return
    sound, first, last, word = b[i]
    after = b[i + 1][0] if i + 1 < len(b) else ""
    before = b[i - 1][0] if i else ""
    yield 1, 1, 0
    if ahead:
        yield 1, 1, 1
    if sound in SOUNDS:
        letter = SOUNDS[sound]
        if sound == "ʼ":
            yield 0, 1, 0
            for k in (1, 2):
                if len(a[j:j + k]) == k and all(x in HAMZA + "اآیوه" for x in a[j:j + k]):
                    yield 0, 1, k
            if a.startswith("ال", j):
                yield 0, 1 + (after == "l"), 2
        if a.startswith(letter, j):
            yield 0, 1, len(letter)
            if after == sound:
                yield 0, 2, len(letter)
        if sound in "th" and ahead == "ة":
            yield 0, 1, 1
        if sound == "n" and before == "a" and last and (j == len(a) or ahead in "اة" and j == len(a) - 1):
            yield 0, 1, min(1, len(a) - j)
        if after == sound and letter in SUN and ahead == "ل":
            yield 0, 1, 1
        return
    if sound in LONG:
        fit = LONG[sound]
        if ahead and ahead in fit:
            yield 0, 1, 1
        if first and sound != "ā" and ahead and ahead in "اآأإ" and a[j + 1:j + 2] and a[j + 1] in fit:
            yield 0, 1, 2
        if sound == "ā" and a[j:j + 2] in {x + y for x in HAMZA for y in "اآ"} | {x + y for x in "اآ" for y in HAMZA + "ا"}:
            yield 0, 1, 2
        if sound == "ā" and ahead == "و" and after == "t":
            yield 0, 1, 1
        for glide, kinds, letter in (("y", ("ī", "ai"), "ی"), ("w", ("ū", "au"), "و"), ("v", ("ū", "au"), "و")):
            if sound in kinds and after == glide:
                if ahead == letter:
                    yield 0, 2, 1
                if first and a[j:j + 2] in ("ا" + letter, "آ" + letter):
                    yield 0, 2, 2
        if sound == "ī" and last:
            if ahead and ahead in "ئء":
                yield 0, 1, 1
            if ahead in ("ه", ""):
                yield .5, 1, 0
        if sound in "īe" and last and a[j:j + 2] in ("ئی", "ءی"):
            yield 0, 1, 2
        return
    if first and ahead and ahead in "اآأإ":
        yield 0, 1, 1
    if not first or i:
        yield 0, 1, 0
    if last and sound == "a":
        if ahead and ahead in "هةای":
            yield 0, 1, 1
        if a[j:j + 2] in ("هء", "اء", "اه"):
            yield 0, 1, 2
    if sound == "u" and ahead == "و" and (word[:2] == "du" or word in ("u", "tu", "chu") or last):
        yield 0, 1, 1
    if sound == "i" and last and ahead and (ahead in "یءئ" or ahead == "ه" and word.endswith(("ki", "chi", "bi"))):
        yield 0, 1, 1
    if ahead and ahead in HAMZA:
        yield 0, 1, 1


def fits(persian: str, roman: str) -> bool:
    return misfit(persian, roman) < .5
