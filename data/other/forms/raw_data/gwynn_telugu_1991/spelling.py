"""Gwynn's roman spelling: optional parts, the house spelling for running text, and the Telugu script."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
PROFILE = "gwynn-telugu"
LETTERS = re.compile(r"[A-Za-zśŋñṛṝḥ]+")
KEEP = {"Ph", "Rs", "PNR", "GEB"}                                  # Latin letters inside Telugu text


@lru_cache
def tokenizer(profile: str):
    from segments.tokenizer import Tokenizer

    return Tokenizer(str(ROOT / f"conversion/{profile}.txt"))


@lru_cache(maxsize=None)
def convert(word: str, profile: str = PROFILE) -> str:
    """One word in Jambu's spelling, by the sound profile that the build applies to the forms."""
    out = unicodedata.normalize("NFC", tokenizer(profile)(word, column="IPA").replace(" ", "").replace("#", " "))
    if "\ufffd" in out:
        raise ValueError(f"the profile does not know a letter of {word!r}")
    return out


def house(text: str) -> str:
    """Telugu words in running text. Single capitals stand for the names of persons and stay."""
    text = re.sub(r"\bo\.\s?-?\s?(?=(?:ni|ki|ku|too|loo|payna|pay|miida|koosam|ceeta|waddaku|daggara|waypu|baduluni|waLLa)\b)", "okari", text)
    text = re.sub(r"\bo\.\s?-\s?i\b", "okari", text)

    def word(match: re.Match) -> str:
        letters = match.group(0)
        return letters if letters in KEEP or (len(letters) == 1 and letters.isupper()) else convert(letters)

    return LETTERS.sub(word, text)


def expansions(roman: str) -> list[str]:
    """``anka[gaNita] śreeDhi`` → anka śreeDhi, ankagaNita śreeDhi; ``alaa[gaa/gu]`` → alaa, alaagaa, alaagu."""
    pieces = re.split(r"\[([^\]]*)\]", roman)
    choices = [[piece] if n % 2 == 0 else ["", *piece.split("/")] for n, piece in enumerate(pieces)]
    out = []
    for combination in product(*choices):
        form = re.sub(r"\s+", " ", "".join(combination)).strip()
        if form not in out:
            out.append(form)
    if not any("[" in r for r in [roman]) and "/" in roman:
        words = roman.split(" ")
        choices = [word.split("/") for word in words]
        out = [" ".join(combination) for combination in product(*choices)]
    return out


# ---------------------------------------------------------------- Telugu script

VOWELS = dict(zip("అఆఇఈఉఊఋౠఎఏఐఒఓఔ", ["a", "aa", "i", "ii", "u", "uu", "ṛ", "ṝ", "e", "ee", "ay", "o", "oo", "aw"]))
SIGNS = dict(zip("ాిీుూృౄెేైొోౌ", ["aa", "i", "ii", "u", "uu", "ṛ", "ṝ", "e", "ee", "ay", "o", "oo", "aw"]))
CONSONANTS = dict(zip("కఖగఘఙచఛజఝఞటఠడఢణతథదధనపఫబభమయరలవశషసహళఱ", (
    "k kh g gh ŋ c ch j jh ñ T Th D Dh N t th d dh n p ph b bh m y r l w ś S s h L r").split()))


def roman(script: str) -> str:
    """The Telugu script in Gwynn's letters."""
    script, out, at = unicodedata.normalize("NFC", script), [], 0
    while at < len(script):
        sign = script[at]
        following = script[at + 1 : at + 2]
        if sign in CONSONANTS:
            if following == "్":
                out.append(CONSONANTS[sign])
                at += 1
            elif following in SIGNS:
                out.append(CONSONANTS[sign] + SIGNS[following])
                at += 1
            else:
                out.append(CONSONANTS[sign] + "a")
        elif sign == "ం":
            out.append("N" if following and following in "టఠడఢణ" else "n" if following and following in "తథదధనచఛజఝకఖగఘ" else "m")
        elif sign in VOWELS:
            out.append(VOWELS[sign])
        elif sign == "ః":
            out.append("ḥ")
        elif sign not in "\u200c\u200d":
            out.append(sign)
        at += 1
    return "".join(out)


def key(text: str, open_e: str = "aa") -> str:
    """What the script and the roman spelling have in common.

    The script does not show the L that l becomes after T, D, N and L, and writes a nasal before a consonant with
    one sign. The open vowel EE stands for a, aa, ya or yaa, or for ee.
    """
    text = re.sub(r"[\s!?.,'’\-–~]+", "", text)
    text = text.replace("EE", open_e).replace("yaa", "aa").replace("ya", "a").replace("ayi", "ay").replace("ai", "ay").replace("au", "aw")
    text = re.sub(r"(?<=[TDNL])L", "l", text)
    text = re.sub(r"(?<=[TDNh])N", "n", text)
    text = re.sub(r"[mnNñ](?=[kgcjTDtdpbKśsw])", "n", text)
    return text.replace("aww", "av").replace("aw", "av").replace("ayy", "ay").replace("ḥ", "h").replace("aa", "a")


def pair(romans: list[str], scripts: list[str]) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """(roman, script) for each form in the order of the script, which puts the short form first; what is left over."""
    left, pairs, unmatched = list(romans), [], []
    for script in scripts:
        wanted = key(roman(script))
        found = next((form for form in left if wanted in (key(form), key(form, "ee"))), None)
        if found is None:
            pairs.append(("", script))
            unmatched.append(script)
        else:
            left.remove(found)
            pairs.append((found, script))
    return pairs, left, unmatched
