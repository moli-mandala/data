"""Make the spellings of different languages and sources comparable.

`letters` writes a word of Jambu with one letter for each sound, whatever its source distinguishes:

    a i u e o    short vowels                    A I U E O              long vowels, ɛ ɔ, and ai au
    k ṭ t p …    plain stops                     K G C J T D θ δ P B    kʰ gʰ cʰ jʰ ṭʰ ḍʰ tʰ dʰ pʰ bʰ
    N            a nasal vowel, or a nasal before a stop
    ḍ s b        also ṛ, also ś ṣ, also v

The keys leave out more and more of that, so that a word meets its relatives under one of them:

    narrow       keeps the length of vowels; long consonants are single, a final -a is gone
    broad        no length, no nasal vowels, no final short vowel, no -a- where Hindi drops it
    stem         broad without any final vowel
"""
from __future__ import annotations

import functools
import re
import unicodedata

VOWELS = set("aAiIuUeEoO")
LONG = str.maketrans("AIUEO", "aiueo")
ASPIRATED = {"k": "K", "g": "G", "c": "C", "j": "J", "ṭ": "T", "ḍ": "D", "t": "θ", "d": "δ", "p": "P", "b": "B"}

MACRON, TILDE, DIAERESIS, DOT_BELOW = "\u0304", "\u0303", "\u0308", "\u0323"
VOWEL = {"a": "a", "ə": "a", "ʌ": "a", "ɐ": "a", "i": "i", "ɪ": "i", "ɨ": "i", "ı": "i", "u": "u", "ʊ": "u",
         "e": "e", "o": "o", "ɛ": "E", "æ": "E", "ɔ": "O"}
CONSONANT = {"ʃ": "s", "ʂ": "s", "z": "j", "ʒ": "j", "ɖ": "ḍ", "ɽ": "ḍ", "ɗ": "ḍ", "ʈ": "ṭ", "ɳ": "ṇ", "v": "b",
             "w": "b", "ʋ": "b", "ɓ": "b", "f": "P", "x": "K", "χ": "K", "ɣ": "g", "ɠ": "g", "q": "k", "ɟ": "j",
             "ʄ": "j", **{c: c for c in "kgcjtdpbmnlrshyñŋ"}}
WITH_DOT_BELOW = {"t": "ṭ", "d": "ḍ", "n": "ṇ", "l": "l", "r": "ḍ"}
# Two signs for one sound, in decomposed spelling; M stands for the anusvāra until the vowels are done.
RESPELLED = [("r\u0329", "ri"), ("r\u0325", "ri"), ("l\u0329", "li"), ("ʣ", "j"), ("ʦ", "c"), ("ʤ", "j"), ("ʧ", "c"),
             ("ⁿ", TILDE), ("m\u0323", "M"), ("m\u0307", "M"), ("n\u0307", "ŋ"), ("ɲ", "ñ")]
NASAL_BEFORE_STOP = re.compile("ŋ(?=[kKgG])|ñ(?=[cCjJ])|[ṇn](?=[ṭTḍD])|[nN](?=[tθdδ])|[mN](?=[pPbB])|n(?=[cCjJkKgG])")


@functools.lru_cache(maxsize=200_000)
def letters(form: str) -> str:
    """The word with one letter for each sound; of several forms ("a, b" or "a/b") the first."""
    text = unicodedata.normalize("NFC", form.strip().lstrip("*").lower())
    text = re.sub(r"\(.*?\)|\[.*?\]", "", text).split(",")[0].split("/")[0].strip()
    text = unicodedata.normalize("NFD", re.sub(r"[-·'’ʼ°˚√]", "", text))
    for old, new in RESPELLED:
        text = text.replace(old, new)
    signs: list[tuple[str, set[str]]] = []
    for character in text:
        if not unicodedata.combining(character):
            signs.append((character, set()))
        elif signs:
            signs[-1][1].add(character)
    out: list[str] = []
    for sign, marks in signs:
        if sign in "ʰʱ":
            if out and out[-1] in ASPIRATED:
                out[-1] = ASPIRATED[out[-1]]
            elif out:
                out.append("h")
        elif sign in VOWEL:
            vowel = VOWEL[sign]
            if out and out[-1] == "a" and vowel in "iu" and MACRON not in marks and DIAERESIS not in marks:
                out[-1] = "E" if vowel == "i" else "O"
            else:
                out.append(vowel.upper() if MACRON in marks and sign in "aiu" else vowel)
            if TILDE in marks:
                out.append("N")
        elif sign == "M":
            out.append("N")
        elif sign == "n" and TILDE in marks:
            out.append("ñ")
        elif DOT_BELOW in marks and sign in WITH_DOT_BELOW:
            out.append(WITH_DOT_BELOW[sign])
        elif sign in CONSONANT:
            out.append(CONSONANT[sign])
    return NASAL_BEFORE_STOP.sub("N", "".join(out)).translate(str.maketrans("ŋñṇ", "Nnn"))


def single(word: str) -> str:
    """Long consonants made single: kk > k, kK > K."""
    return "".join(c for c, following in zip(word, word[1:] + " ")
                   if c in VOWELS or c != following and ASPIRATED.get(c) != following)


def without_schwa(word: str) -> str:
    """Drop the a of VC_CV from the right, as Hindi does; nothing changes where the source has dropped it."""
    i = len(word) - 3
    while i >= 2:
        if (word[i] == "a" and word[i - 1] not in VOWELS | {"N"} and word[i - 2] in VOWELS
                and word[i + 1] not in VOWELS | {"N"} and word[i + 2] in VOWELS):
            word = word[:i] + word[i + 1:]
            i -= 2
        i -= 1
    return word


def blurred(word: str) -> str:
    """No length, no nasal vowels, no y between vowels, no dropped a."""
    word = re.sub("^y", "j", without_schwa(word)).replace("N", "").translate(LONG)
    return re.sub("(?<=[aiueo])y(?=[aiueo])", "", word)


def narrow(form: str) -> str:
    word = single(letters(form))
    return re.sub("(?<=[^aAiIuUeEoO])a$", "", word) if len(word) > 2 else word


def broad(form: str) -> str:
    word = single(letters(form))
    if len(word.replace("N", "")) > 2:
        word = re.sub("(?<=[^aAiIuUeEoO])[aiu]N?$", "", word)
    return blurred(word)


def stem(form: str) -> str:
    word = broad(form)
    return re.sub("(?<=[^aiueo])[aiueo]$", "", word) if len(word) > 3 else word
