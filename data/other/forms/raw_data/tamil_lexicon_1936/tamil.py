"""Tamil script and the Lexicon's romanisation (its table, vol. I, p. lxviii), and its alphabetical order."""

from __future__ import annotations

import re
import unicodedata

VOWELS = dict(zip("அ ஆ இ ஈ உ ஊ எ ஏ ஐ ஒ ஓ ஔ".split(), "a ā i ī u ū e ē ai o ō au".split()))
SIGNS = dict(zip("ா ி ீ ு ூ ெ ே ை ொ ோ ௌ".split(), "ā i ī u ū e ē ai o ō au".split()))
CONSONANTS = dict(
    zip("க ங ச ஞ ட ண த ந ப ம ய ர ல வ ழ ள ற ன ஜ ஶ ஷ ஸ ஹ".split(), "k ṅ c ñ ṭ ṇ t n p m y r l v ḻ ḷ ṟ ṉ j š ṣ s h".split())
)
VIRAMA, AYTAM = "்", "ஃ"
_VOWEL = {roman: letter for letter, roman in VOWELS.items()}
_SIGN = {roman: letter for letter, roman in SIGNS.items()} | {"a": ""}
_CONSONANT = {roman: letter for letter, roman in CONSONANTS.items()}
_ORDER = {vowel: i for i, vowel in enumerate(VOWELS.values())}
_RANK = {consonant: i for i, consonant in enumerate(CONSONANTS.values())}


def roman(text: str) -> str:
    """Tamil script -> romanisation; other characters stay as they are."""
    text = unicodedata.normalize("NFC", text)
    out, i = [], 0
    while i < len(text):
        letter = text[i]
        i += 1
        if letter in VOWELS:
            out.append(VOWELS[letter])
        elif letter in CONSONANTS:
            after = text[i:i + 1]
            out.append(CONSONANTS[letter] + ("" if after == VIRAMA else SIGNS.get(after, "a")))
            i += after == VIRAMA or after in SIGNS
        else:
            out.append("ḵ" if letter == AYTAM else letter)
    return "".join(out)


def _vowel(text: str, i: int) -> str:
    return next((text[i:i + n] for n in (2, 1) if text[i:i + n] in _VOWEL), "")


def script(text: str) -> str:
    """Romanisation -> Tamil script, without the hyphens between the parts of a word."""
    text = unicodedata.normalize("NFC", text).replace("-", "")
    out, i = [], 0
    while i < len(text):
        if vowel := _vowel(text, i):
            out.append(_VOWEL[vowel])
            i += len(vowel)
            continue
        letter = text[i]
        i += 1
        if letter in _CONSONANT:
            vowel = _vowel(text, i)
            out.append(_CONSONANT[letter] + (_SIGN[vowel] if vowel else VIRAMA))
            i += len(vowel)
        else:
            out.append(AYTAM if letter == "ḵ" else letter)
    return "".join(out)


def order(text: str) -> list[tuple[int, int]]:
    """Sorting key of a romanised word: letter by letter, a consonant without a vowel first, kṣ last."""
    text = re.sub(r"[-\s]", "", text).lower().replace("kṣ", "X")
    out, i = [], 0
    while i < len(text):
        if vowel := _vowel(text, i):
            out.append((0, _ORDER[vowel]))
            i += len(vowel)
            continue
        letter = text[i]
        i += 1
        if letter == "ḵ":
            out.append((1, 0))
            continue
        vowel = _vowel(text, i)
        out.append((90 if letter == "X" else 2 + _RANK.get(letter, 97), 1 + _ORDER[vowel] if vowel else 0))
        i += len(vowel)
    return out
