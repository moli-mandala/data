"""Whether two answers in one cell of a word list are spellings of one word or two different words.

Surveys write everything a village answered into one cell: "hɑftʌ / ɑwtʌ" 'week' is one Pashto word in
two pronunciations, "sin / dɑryɑb" 'river' are two words. Only the first kind may be joined by a
`variant` link, because a variant shares the origin of its word.

`look_alike` compares the consonants in their order. Changes that are common between neighbouring
villages cost little (voicing, aspiration, dental for retroflex, v for b), a nasal vowel stands for
a nasal, h and the glides hardly count, and the vowels not at all. It is strict on purpose: a missed
variant is a word without a link, a false one is a word with a wrong origin.
"""

from __future__ import annotations

import re
import unicodedata

# The letters of each group differ in voicing, aspiration or the place of the tongue tip.
GROUPS = {
    "p": "p b ɓ", "f": "f v ʋ β ɸ w ʍ", "t": "t d ɗ θ ð ʈ ɖ ᶑ", "r": "r ɾ ɹ ɻ ʀ ɽ", "l": "l ɭ ɫ ʎ ɬ ɮ",
    "s": "s z ʃ ʒ ʂ ʐ ɕ ʑ", "c": "c ɟ ʄ ʦ ʣ ʧ ʤ ʨ ʥ", "k": "k g ɡ ɠ q ɢ", "x": "x ɣ χ ʁ ç ʝ",
    "n": "n ɳ ŋ ɲ ɴ", "m": "m ɱ", "h": "h ɦ ʔ ʕ ħ", "y": "j y ɥ",
}
GROUP = {letter: group for group, letters in GROUPS.items() for letter in letters.split()}
# What one group can stand for in the next village.
NEAR = {
    frozenset(pair.split("-")): cost
    for cost, pairs in {
        0.3: "n-m s-c",
        0.4: "p-f k-x r-l n-l c-y s-y s-x f-m s-h x-h",
    }.items()
    for pair in pairs.split()
}
# h and the glides come and go. A "j" can be the glide or, in the surveys of Pakistan, the sound of "jar".
WEAK = dict.fromkeys("hɦʔʕħyɥwʍʋN", 0.3) | {"j": 0.6}
RETROFLEX = set("ʈɖᶑɽ")
AFFRICATES = {"tʃ": "ʧ", "dʒ": "ʤ", "ʈʃ": "ʧ", "ɖʒ": "ʤ", "ts": "ʦ", "dz": "ʣ", "tɕ": "ʨ", "dʑ": "ʥ", "tʂ": "ʧ", "dʐ": "ʤ"}


def consonants(form: str) -> list[tuple[str, str]]:
    """The consonants of a word as (group, letter). A nasal vowel leaves an "N"."""
    text = unicodedata.normalize("NFD", form.casefold())
    text = re.sub("[͜͡]", "", text)
    for written, letter in AFFRICATES.items():
        text = text.replace(written, letter)
    found: list[tuple[str, str]] = []
    before = ""
    for character in text:
        if character in GROUP:
            if character != before:  # a doubled consonant counts once
                found.append((GROUP[character], character))
        elif character == "̃" and before not in "nmñ":
            found.append(("N", "N"))
        if not unicodedata.combining(character) or character in GROUP:
            before = character
    return found


def _weight(one: tuple[str, str]) -> float:
    return WEAK.get(one[1], 1.0)


def _cost(one: tuple[str, str], other: tuple[str, str]) -> float:
    if one[1] == other[1]:
        return 0.0
    if one[0] == other[0] or one[1] in RETROFLEX and other[1] in RETROFLEX:
        return 0.2
    return NEAR.get(frozenset((one[0], other[0])), 1.0)


def _distances(word: list[tuple[str, str]], other: list[tuple[str, str]]) -> list[float]:
    """What it costs to turn ``word`` into each beginning of ``other``."""
    row = [0.0]
    for one in other:
        row.append(row[-1] + _weight(one))
    for index, letter in enumerate(word):
        previous, row = row, [row[0] + _weight(letter)]
        for column, one in enumerate(other):
            replaced = _cost(letter, one)
            if not index and not column and replaced == 1:
                replaced = 1.5  # bʰaḷ- and saḷ- 'burn', ʈaŋg and jaŋg 'leg': words that only rhyme
            row.append(min(
                previous[column] + replaced, previous[column + 1] + _weight(letter), row[column] + _weight(one),
            ))
    return row


def look_alike(form: str, other: str) -> bool:
    """Whether ``other`` can be another spelling or a longer form of the word ``form``."""
    short, long = sorted((consonants(form), consonants(other)), key=lambda word: sum(map(_weight, word)))
    if not short:
        return not long
    size = max(1.0, sum(map(_weight, long)))
    if _distances(short, long)[-1] <= 0.4 * size:
        return True
    # "tabar / tabargay" 'axe', "gobay / gwal gobay" 'cauliflower': one is the beginning or the end of the other.
    size = sum(map(_weight, short))
    begins = short[0][1] == long[0][1] and min(_distances(short, long)) <= 0.15 * size
    return size >= 1.6 and (begins or min(_distances(short[::-1], long[::-1])) <= 0.15 * size)
