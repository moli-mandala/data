"""Macdonell's two spellings of a Sanskrit word: the Nāgarī of the headwords, which Cologne has typed in SLP1, and the
transliteration, in which hyphens cut a word into its parts and a hook (‿) stands where two vowels have run together."""
from __future__ import annotations

import re
import unicodedata as U

SLP1 = {"a": "a", "A": "ā", "i": "i", "I": "ī", "u": "u", "U": "ū", "f": "ṛ", "F": "ṝ", "x": "ḷ", "X": "ḹ", "e": "e", "E": "ai",
        "o": "o", "O": "au", "k": "k", "K": "kh", "g": "g", "G": "gh", "N": "ṅ", "c": "c", "C": "ch", "j": "j", "J": "jh",
        "Y": "ñ", "w": "ṭ", "W": "ṭh", "q": "ḍ", "Q": "ḍh", "R": "ṇ", "t": "t", "T": "th", "d": "d", "D": "dh", "n": "n",
        "p": "p", "P": "ph", "b": "b", "B": "bh", "m": "m", "y": "y", "r": "r", "l": "l", "v": "v", "S": "ś", "z": "ṣ",
        "s": "s", "h": "h", "M": "ṃ", "H": "ḥ", "L": "ḻ", "|": "ḻh", "~": "̐", "'": "'"}
SIGN = {"a": "", "ā": "ा", "i": "ि", "ī": "ी", "u": "ु", "ū": "ू", "ṛ": "ृ", "ṝ": "ॄ", "ḷ": "ॢ", "ḹ": "ॣ", "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}
VOWEL = {"a": "अ", "ā": "आ", "i": "इ", "ī": "ई", "u": "उ", "ū": "ऊ", "ṛ": "ऋ", "ṝ": "ॠ", "ḷ": "ऌ", "ḹ": "ॡ", "e": "ए", "ai": "ऐ", "o": "ओ", "au": "औ"}
CONSONANT = dict(zip("k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h ḻ ḻh".split(),
                     "क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न प फ ब भ म य र ल व श ष स ह ळ ळ्ह".split()))
AFTER = {"ṃ": "ं", "ḥ": "ः", "̐": "ँ", "'": "ऽ"}
ACUTE, GRAVE, CIRCUMFLEX = "\u0301", "\u0300", "\u0302"
ASPIRATED = frozenset("k g c j ṭ ḍ t d p b ḻ".split())


def nfc(s: str) -> str:
    return U.normalize("NFC", s)


def bare(s: str) -> str:
    """Without the accents (the acute, and the grave or circumflex of the svarita)."""
    out = []
    for c in U.normalize("NFD", s):
        if c in (ACUTE, GRAVE, CIRCUMFLEX) and not (c == ACUTE and out and out[-1] in "sS"):
            continue
        out.append(c)
    return nfc("".join(out))


def sounds(s: str) -> list[str]:
    """The sounds of a word, each with its accent: kh, ai and ā́ are one sound."""
    units: list[str] = []
    for c in U.normalize("NFD", s):
        if U.combining(c) and units:
            units[-1] += c
        else:
            units.append(c)
    out, i = [], 0
    while i < len(units):
        pair = "".join(units[i:i + 2])
        one = bare(units[i])
        if (pair.endswith("h") and len(pair) > 1 and one in ASPIRATED) or bare(pair) in ("ai", "au") and units[i + 1:i + 2] in (["i"], ["u"]):
            out.append(nfc(pair))
            i += 2
        else:
            out.append(nfc(units[i]))
            i += 1
    return out


def vowel(sound: str) -> bool:
    return bare(sound) in VOWEL


def accented(sound: str) -> str:
    return "á" + sound[1] if sound in ("ai", "au") else nfc(U.normalize("NFD", sound) + ACUTE)


def meet(left: str, right: str) -> list[str]:
    """What two vowels become when they meet inside a word."""
    a, b = bare(left), bare(right)
    accent = (a, b) != (left, right)
    say = accented if accent else str
    if a in "aā":
        if b in VOWEL and b not in "ṛṝḷ":
            return [say({"a": "ā", "ā": "ā", "i": "e", "ī": "e", "u": "o", "ū": "o", "e": "ai", "ai": "ai", "o": "au", "au": "au"}[b])]
        return [say("a"), "r"]
    long = {"i": "ī", "ī": "ī", "u": "ū", "ū": "ū", "ṛ": "ṝ", "ṝ": "ṝ"}
    if a in long and long[a] == long.get(b):
        return [say(long[a])]
    if a in ("e", "o") and b == "a":
        return [left, "'"]
    glide = {"i": "y", "ī": "y", "u": "v", "ū": "v", "ṛ": "r", "ṝ": "r", "e": "ay", "ai": "āy", "o": "av", "au": "āv"}[a]
    return [*glide, right]


# pairs that do not follow the rule: the end of the left word, the beginning of the right one, and the vowel between them
UNUSUAL = [("a", "oṣṭh", "o"), ("a", "odan", "o"), ("gava", "eṣ", "e"), ("upa", "oṣaṇ", "o"), ("pra", "ūḍh", "au"), ("sva", "īr", "ai")]


def together(left: str, right: str) -> str:
    """Two words with a hook between them."""
    a, b = sounds(left), sounds(right)
    if a and b and vowel(a[-1]) and vowel(b[0]):
        if bare(left) == "ā" and bare(b[0]) == "ṛ":        # the preverb ā
            return "".join([a[0], "r", *b[1:]])
        for end, start, result in UNUSUAL:
            if bare(left).endswith(end) and bare(right).startswith(start) and (end == "a" or bare(left) == end):
                accent = (bare(a[-1]), bare(b[0])) != (a[-1], b[0])
                return "".join([*a[:-1], accented(result) if accent else result, *b[1:]])
        return "".join(a[:-1] + meet(a[-1], b[0]) + b[1:])
    return nfc(left + right)


def solid(form: str) -> str:
    """The word without its hyphens: harita‿aśman is haritāśman."""
    out, hook = "", False
    for part in re.split(r"([-‿])", form):
        if part in "-‿" and part:
            hook = part == "‿"
        elif part:
            if out and re.search("[td]$", out) and bare(part)[0] in "śc":      # mat-śarīra, sat-candrikā
                out, part = out[:-1] + "c", "ch" + part[1:] if bare(part)[0] == "ś" else part
            out = together(out, part) if hook and out else nfc(out + part)
    return out


def roman(slp1: str) -> str:
    return nfc("".join(SLP1.get(c, c) for c in slp1))


def nagari(word: str) -> str:
    """A transliterated word in Nāgarī, as the book prints its headwords."""
    out, open_ = [], False                              # open_: the last consonant has no vowel yet
    for s in sounds(bare(word)):
        if s in CONSONANT:
            out.append(("्" if open_ else "") + CONSONANT[s])
            open_ = True
        elif s in VOWEL:
            out.append(SIGN[s] if open_ else VOWEL[s])
            open_ = False
        else:
            if open_:
                out.append("्")
                open_ = False
            out.append(AFTER.get(s, s))
    return "".join(out) + ("्" if open_ else "")


def without_end(form: str, letters: str) -> str:
    """The word without as many sounds at its end as the letters that replace them: -ī after paurūṣa stands for paurūṣī."""
    units = [u for part in re.split(r"([-‿ ])", form) if part for u in ([part] if part in "-‿ " else sounds(part))]
    left = len(sounds(re.sub(r"[-‿ ]", "", letters)))
    while units and left:
        left -= units.pop() not in "-‿ "
    return "".join(units)
