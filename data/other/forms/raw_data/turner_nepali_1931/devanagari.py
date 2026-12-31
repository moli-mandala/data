"""Write Turner's romanisation in Devanagari.

Turner romanises letter by letter, so the Devanagari headword follows from the roman one. DSAL's
own Devanagari is less reliable than its roman text (candrabindu keyed as anusvāra, viramas and
conjunct letters lost or swapped), so the Native column is written from the checked roman form.
"""

from __future__ import annotations

import re
import unicodedata

MACRON, TILDE, DIAERESIS, RING, DOT_ABOVE, DOT_BELOW = "\u0304", "\u0303", "\u0308", "\u0325", "\u0307", "\u0323"
INDEPENDENT = {"a": "अ", "ā": "आ", "i": "इ", "ī": "ई", "u": "उ", "ū": "ऊ", "r̥": "ऋ", "r̥̄": "ॠ", "l̥": "ऌ",
               "e": "ए", "ai": "ऐ", "o": "ओ", "au": "औ"}
SIGN = {"a": "", "ā": "ा", "i": "ि", "ī": "ी", "u": "ु", "ū": "ू", "r̥": "ृ", "r̥̄": "ॄ", "l̥": "ॢ",
        "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}
CONSONANT = {
    "kh": "ख", "gh": "घ", "ch": "छ", "jh": "झ", "ṭh": "ठ", "ḍh": "ढ", "th": "थ", "dh": "ध", "ph": "फ", "bh": "भ",
    "ṛh": "ढ़", "k": "क", "g": "ग", "ṅ": "ङ", "c": "च", "j": "ज", "ñ": "ञ", "ṭ": "ट", "ḍ": "ड", "ṇ": "ण", "t": "त",
    "d": "द", "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य", "r": "र", "l": "ल", "v": "व", "w": "व", "ś": "श",
    "ṣ": "ष", "s": "स", "h": "ह", "ṛ": "ड़", "ḷ": "ळ",
}
VIRAMA, CANDRABINDU = "्", "ँ"


def letters(word: str) -> list[tuple[str, str, bool]]:
    """(class, letter, nasalised) for every letter: V vowel, C consonant, N sign, X anything else."""
    clusters = re.findall("[^\u0300-\u036f][\u0300-\u036f]*", unicodedata.normalize("NFD", word.lower().replace("*", "")))
    out, i = [], 0
    while i < len(clusters):
        base, marks = clusters[i][0], clusters[i][1:]
        following = clusters[i + 1] if i + 1 < len(clusters) else ""
        i += 1
        if base in "aeiou":
            vowel, nasal = base + (MACRON if MACRON in marks else ""), TILDE in marks
            if clusters[i - 1] == "a" and following[:1] in ("i", "u") and not {MACRON, DIAERESIS} & set(following[1:]):
                vowel, nasal, i = "a" + following[0], TILDE in following, i + 1      # ai, au, aĩ, aũ
            out.append(("V", unicodedata.normalize("NFC", vowel), nasal))
        elif base in "rl" and RING in marks:
            out.append(("V", base + RING + (MACRON if MACRON in marks else ""), False))
        elif base == "m" and DOT_ABOVE in marks:
            out.append(("N", "ं", False))
        elif base == "h" and DOT_BELOW in marks:
            out.append(("N", "ः", False))
        else:
            letter = unicodedata.normalize("NFC", base + marks)
            if following == "h" and letter + "h" in CONSONANT:
                letter, i = letter + "h", i + 1
            out.append(("C", CONSONANT[letter], False) if letter in CONSONANT else ("X", letter, False))
    return out


def devanagari(roman: str, printed: str = "") -> str:
    """``ã̄khi`` → आँखि. ``printed`` (DSAL's Devanagari) decides between the two written forms of r before y, h."""
    word, out = letters(roman), ""
    for i, (kind, letter, nasal) in enumerate(word):
        if kind == "V":
            after_consonant = i > 0 and word[i - 1][0] == "C"
            out += (SIGN if after_consonant else INDEPENDENT)[letter] + (CANDRABINDU if nasal else "")
        else:
            out += letter
            if kind == "C" and (i + 1 == len(word) or word[i + 1][0] != "V"):
                out += VIRAMA
    for second in "यह":                      # the "eyelash" r, which DSAL keyed as a letter after y or h
        if second + VIRAMA + "र" in printed:
            out = out.replace("र" + VIRAMA + second, "र" + VIRAMA + "\u200d" + second)
    return unicodedata.normalize("NFC", out)
