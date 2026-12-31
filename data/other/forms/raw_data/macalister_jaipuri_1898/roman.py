"""Devanagari to Jambu's house transcription for a Rajasthani dictionary.

``letters`` spells every written letter, inherent vowels included.  ``romanise``
leaves out the inherent vowels that are not pronounced, as Macalister himself
does wherever he writes the language in roman letters (rúnkan for रूंकण, pag
for पग, chálko for चालको).  The rule is the ordinary one for Hindi and
Rajasthani: a final inherent vowel is silent, and so is a medial one between
single consonants that have a pronounced vowel on both sides, working from the
end of the word.  A ``|`` in the input marks the seam of a compound or a
prefix; each part then follows the rule on its own, and a hyphen keeps a
consonant apart from an h after the seam (hal-halāvṇī).
"""

from __future__ import annotations

import re
import unicodedata

VIRAMA, NUKTA, ANUSVARA, CANDRABINDU = "्", "़", "ं", "ँ"
VOWELS = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
SIGNS = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}
CONSONANTS = {
    "क": "k", "ख": "kʰ", "ग": "g", "घ": "gʰ", "ङ": "ṅ",
    "च": "c", "छ": "cʰ", "ज": "j", "झ": "jʰ", "ञ": "ñ",
    "ट": "ṭ", "ठ": "ṭʰ", "ड": "ḍ", "ढ": "ḍʰ", "ण": "ṇ",
    "त": "t", "थ": "tʰ", "द": "d", "ध": "dʰ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʰ", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "ḷ", "व": "v",
    "श": "ś", "ष": "ṣ", "स": "s", "ह": "h",
}
# ऱ is the first half of the printed ligature ऱ्य, an ordinary r before y.
WITH_NUKTA = {"ड": "ṛ", "ढ": "ṛʰ", "र": "r"}
NASALS = {"k": "ṅ", "g": "ṅ", "c": "ñ", "j": "ñ", "ṭ": "ṇ", "ḍ": "ṇ",
          "t": "n", "d": "n", "p": "m", "b": "m"}


class Unit:
    """One written syllable: consonants, a vowel, and what is known about it."""

    __slots__ = ("onset", "vowel", "nasal", "inherent", "silent")

    def __init__(self, onset, vowel, nasal, inherent):
        self.onset, self.vowel, self.nasal = onset, vowel, nasal
        self.inherent, self.silent = inherent, False


def units(word: str) -> list[Unit]:
    text = unicodedata.normalize("NFD", word).replace("\u200d", "").replace("\u200c", "")
    out, onset, i = [], [], 0
    while i < len(text):
        ch = text[i]
        if ch in CONSONANTS:
            i += 1
            if i < len(text) and text[i] == NUKTA:
                onset.append(WITH_NUKTA[ch])
                i += 1
            else:
                onset.append(CONSONANTS[ch])
            if i < len(text) and text[i] == VIRAMA:
                i += 1
                if i == len(text):
                    raise ValueError(f"word ends in a virama: {word}")
                continue
            vowel, inherent = "a", True
            if i < len(text) and text[i] in SIGNS:
                vowel, inherent = SIGNS[text[i]], False
                i += 1
        elif ch in VOWELS:
            if onset:
                raise ValueError(f"virama before a vowel letter: {word}")
            vowel, inherent = VOWELS[ch], False
            i += 1
        else:
            raise ValueError(f"unmapped character U+{ord(ch):04X} in {word}")
        nasal = i < len(text) and text[i] in (ANUSVARA, CANDRABINDU)
        i += nasal
        out.append(Unit(onset, vowel, nasal, inherent))
        onset = []
    return out


def light(onset: list[str], final: str) -> bool:
    """One consonant, or a stop after its own nasal, or a consonant with y."""

    if len(onset) == 1:
        return True
    if len(onset) != 2:
        return False
    return onset[1] == "y" if final == "after" else NASALS.get(onset[1][0]) == onset[0]


def mark_silent(part: list[Unit]) -> None:
    """Mark the inherent vowels of one simple word that are not pronounced."""

    last = len(part) - 1
    if last > 0 and part[last].inherent and not part[last].nasal:
        part[last].silent = True
    for i in range(last - 1, 0, -1):
        unit, before, after = part[i], part[i - 1], part[i + 1]
        unit.silent = (
            unit.inherent and not unit.nasal
            and light(unit.onset, "before") and light(after.onset, "after")
            and not before.silent and not after.silent
        )


def spell(sequence: list[Unit]) -> str:
    out = []
    for i, unit in enumerate(sequence):
        out.extend(unit.onset)
        if unit.silent:
            continue
        vowel = unit.vowel
        if unit.nasal:
            following = sequence[i + 1].onset if i + 1 < len(sequence) else []
            stop = following[0][0] if following else ""
            if vowel in ("a", "i", "u") and stop in NASALS:
                out.append(vowel + NASALS[stop])
                continue
            vowel += "\u0303"
        out.append(vowel)
    return unicodedata.normalize("NFC", "".join(out))


def letters(text: str) -> str:
    """Every letter as written, with all inherent vowels."""

    return re.sub(r"[^\s—-]+", lambda m: spell(units(m[0].replace("|", ""))), text)


def romanise(text: str) -> str:
    """The pronounced form; ``|`` in the input separates the parts of a word."""

    def word(match):
        sequence = []
        for part in match[0].split("|"):
            piece = units(part)
            mark_silent(piece)
            if sequence and sequence[-1].silent and piece[0].onset == ["h"]:
                piece[0].onset = ["-h"]  # a consonant and h side by side, not an aspirate
            sequence += piece
        return spell(sequence)

    return re.sub(r"[^\s—-]+", word, text)
