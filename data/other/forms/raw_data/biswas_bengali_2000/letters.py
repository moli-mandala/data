"""Bengali script cut into units: the consonants before a vowel, the vowel, and the signs after it."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

VOWELS = dict(zip("অআইঈউঊঋএঐওঔ", "a ā i ī u ū r̥ e ai o au".split()))
SIGNS = dict(zip("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c7\u09c8\u09cb\u09cc", "ā i ī u ū r̥ e ai o au".split()))
CONSONANTS = dict(zip(
    "কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহ\u09dc\u09dd\u09df\u09ce",
    "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m j r l ś ṣ s h ṛ ṛh y t".split(),
))
VIRAMA = "\u09cd"
FINAL_T = "\u09ce"                                     # ৎ, a t that has no vowel
AE = "অ্যা"                                            # the vowel of English "cat"
INHERENT = "@"                                         # the vowel that the script leaves out: spoken (a) or silent

VOWEL_LETTER = {roman: letter for letter, roman in VOWELS.items()} | {"ä": AE}
VOWEL_SIGN = {roman: sign for sign, roman in SIGNS.items()} | {INHERENT: "", None: VIRAMA}


@dataclass
class Unit:
    """``vowel`` is a roman letter, INHERENT, or None for a consonant with a virama. ``signs`` are ং, ঃ, ঁ or a character
    that is no letter."""

    onset: list[str] = field(default_factory=list)
    vowel: str | None = None
    signs: str = ""


def compose(text: str) -> str:
    """ড়, ঢ় and য় as one code point each. NFC has two for them, which the installed files use."""
    return text.replace("\u09a1\u09bc", "\u09dc").replace("\u09a2\u09bc", "\u09dd").replace("\u09af\u09bc", "\u09df")


def units(word: str) -> list[Unit]:
    word = compose(word).replace("\u200c", "").replace("\u200d", "")
    out, i = [], 0
    while i < len(word):
        letter = word[i]
        if word.startswith(AE, i):
            out.append(Unit(vowel="ä"))
            i += len(AE)
            continue
        i += 1
        if letter in VOWELS:
            out.append(Unit(vowel=VOWELS[letter]))
        elif letter in CONSONANTS:
            onset = [letter]
            while i + 1 < len(word) and word[i] == VIRAMA and word[i + 1] in CONSONANTS:
                onset.append(word[i + 1])
                i += 2
            if onset == [FINAL_T]:
                out.append(Unit(onset))
            elif word[i:i + 1] == VIRAMA:
                out.append(Unit(onset))
                i += 1
            elif word[i:i + 1] and word[i] in SIGNS:
                out.append(Unit(onset, SIGNS[word[i]]))
                i += 1
            else:
                out.append(Unit(onset, INHERENT))
        elif letter in "ংঃঁ" and out:
            out[-1].signs += letter
        else:
            out.append(Unit(signs=letter))
    return out


def script(parts: list[Unit]) -> Iterator[str]:
    """The units in Bengali letters again."""
    for unit in parts:
        if unit.onset:
            yield VIRAMA.join(unit.onset) + VOWEL_SIGN[unit.vowel] + unit.signs
        else:
            yield (VOWEL_LETTER[unit.vowel] if unit.vowel else "") + unit.signs
