"""Compare the three spellings that Platts prints for one word.

``deva_key``, ``roman_key`` and ``arab_key`` reduce a spelling to what the scripts have in common.
Devanagari and roman agree on everything but the unwritten short a and the choice of nasal sign;
Arabic script and roman agree on consonants other than y, w and hamza.
"""
from __future__ import annotations

import re
import unicodedata

CONS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "N", "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "N",
    "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "N", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "N",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "M", "य": "y", "र": "r", "ल": "l", "व": "w", "श": "ś",
    "ष": "S", "स": "s", "ह": "h", "ळ": "l",
    "क़": "q", "ख़": "x", "ग़": "ɣ", "ज़": "z", "ड़": "ṛ", "ढ़": "ṛh", "फ़": "f", "य़": "y",
}
VOWEL = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ऋ": "R", "ॠ": "R", "ए": "e", "ऐ": "E",
    "ओ": "o", "औ": "O", "ऌ": "L", "ऎ": "e", "ऒ": "o", "ॲ": "a", "ऑ": "o",
}
SIGN = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "R", "ॄ": "R", "े": "e", "ै": "E", "ो": "o",
    "ौ": "O", "ॢ": "L", "ॆ": "e", "ॊ": "o", "ॅ": "e", "ॉ": "o",
}


def nfc_nukta(text: str) -> str:
    """NFC splits क़ and its like; join them again so that one letter is one key."""
    text = unicodedata.normalize("NFC", text)
    for pair in ("क़", "ख़", "ग़", "ज़", "ड़", "ढ़", "फ़", "य़"):
        joined = pair
        split = unicodedata.normalize("NFD", pair)
        text = text.replace(split, joined)
    return text


NUKTA = {unicodedata.normalize("NFD", key): value for key, value in CONS.items() if len(unicodedata.normalize("NFD", key)) == 2}


def deva_roman(text: str) -> str:
    """Devanagari letter by letter, the inherent vowel written a, nasals as N, M or ~."""
    text = unicodedata.normalize("NFD", text)
    out = []
    i = 0
    while i < len(text):
        two = text[i:i + 2]
        ch = text[i]
        if two in NUKTA:
            value, step = NUKTA[two], 2
        elif ch in CONS:
            value, step = CONS[ch], 1
        else:
            value = None
        if value is not None:
            i += step
            nxt = text[i] if i < len(text) else ""
            out.append(value)
            if nxt == "्":
                i += 1
            elif nxt in SIGN:
                out.append(SIGN[nxt])
                i += 1
            else:
                out.append("a")
            continue
        if ch in VOWEL:
            out.append(VOWEL[ch])
        elif ch in "ंँ":
            out.append("~")
        elif ch == "ः":
            out.append("H")
        elif ch in "-‐ ":
            out.append(" ")
        elif ch in "ऽ\u200c\u200d":
            pass
        else:
            out.append(f"?{ch}?")
        i += 1
    return "".join(out)


def fold(key: str) -> str:
    """What the spellings differ in by rule: nasals before a consonant, the unwritten a, w and v."""
    key = re.sub(r"[ \-]", "", key)
    key = re.sub(r"a", "", key)
    key = re.sub(r"[NM~]+(?=[kgcjṭḍtdpbNM~sśShlryw])", "~", key)
    key = re.sub(r"[NM~]+$", lambda m: "~" if set(m.group()) & {"~"} else m.group()[0], key)
    return key


def deva_key(text: str) -> str:
    return fold(deva_roman(text))


ROMAN = [
    ("ḵẖ", "x"), ("k̲h̲", "x"), ("g̠", "ɣ"), ("ćh", "ch"), ("ć", "c"), ("zh", "ž"), ("sh", "S"), ("ś", "ś"),
    ("t̤", "t"), ("s̤", "s"), ("ṣ", "s"), ("ẓ", "z"), ("z̤", "z"), ("ẕ", "z"), ("ḥ", "h"), ("h̥", "H"),
    ("r̤i", "R"), ("r̤", "R"), ("ṅ", "~"), ("ṉ", "N"), ("ñ", "N"), ("ṇ", "N"), ("n", "N"), ("m", "M"),
    ("ẉ", ""), ("v", "w"), ("ai", "E"), ("au", "O"), ("aʼī", "ī"), ("ě", "a"), ("ǒ", "a"), ("ạ̄", "ā"),
    ("ʼ", ""), ("ʻ", ""),
]


def roman_key(text: str) -> str:
    text = unicodedata.normalize("NFC", text.casefold())
    for a, b in ROMAN:
        text = text.replace(unicodedata.normalize("NFC", a), b)
    return fold(re.sub(r"[˚.,;:()?'\"!]", "", text))


# ------------------------------------------------------------------------------- Arabic script

ARAB = {
    "ب": "b", "پ": "p", "ت": "t", "ٿ": "ṭ", "ٹ": "ṭ", "ث": "s", "ج": "j", "چ": "c", "ح": "h", "خ": "x",
    "د": "d", "ڐ": "ḍ", "ڈ": "ḍ", "ذ": "z", "ر": "r", "ڙ": "ṛ", "ڑ": "ṛ", "ز": "z", "ژ": "ž", "س": "s",
    "ش": "S", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "غ": "ɣ", "ف": "f", "ق": "q", "ك": "k", "ک": "k",
    "گ": "g", "ل": "l", "م": "N", "ن": "N", "ں": "N", "ه": "h", "ہ": "h", "ﮩ": "h", "ھ": "h", "ة": "t",
}


def arab_key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(ARAB.get(ch, "") for ch in text)


def roman_arab_key(text: str) -> str:
    """The roman form's consonants that Arabic script writes with a letter of their own."""
    key = unicodedata.normalize("NFC", text.casefold())
    for a, b in ROMAN:
        key = key.replace(unicodedata.normalize("NFC", a), b)
    key = key.replace("R", "r").replace("ś", "S").replace("M", "N").replace("~", "N").replace("H", "h")
    return "".join(ch for ch in key if ch in "bpṭtsjchxdḍzrṛžSfɣqkglNh")


def single(key: str) -> str:
    """Doubled consonants are written once in Arabic script."""
    return re.sub(r"(.)\1+", r"\1", key)


# ---------------------------------------------------------- long vowels as well as consonants

FULL = dict(ARAB, **{
    "ا": "A", "آ": "A", "أ": "A", "إ": "A", "ٱ": "A", "و": "W", "ؤ": "W", "ي": "Y", "ی": "Y", "ے": "Y",
    "ى": "Y", "ئ": "", "ء": "", "ع": "ʻ", "ً": "",
})


def arab_full(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("ئي", "Y").replace("ئی", "Y").replace("ئے", "Y")
    return "".join(FULL.get(ch, ch if ch == "Y" else "") for ch in text)


def _full_from_key(key: str, initial: str = "A") -> str:
    """From ``fold``-like letters (E = ai, O = au, R = ri) to the letters Arabic script would show."""
    out = []
    start = True
    for ch in key:
        if ch in " -":
            start = True
            continue
        if ch in "aiuěǒ":
            out.append(initial if start else "")
        elif ch == "ā":
            out.append("A")
        elif ch in "īeE":
            out.append((initial if start else "") + "Y")
        elif ch in "ūoO":
            out.append((initial if start else "") + "W")
        elif ch == "y":
            out.append("Y")
        elif ch == "w":
            out.append("W")
        elif ch == "R":
            out.append((initial if start else "") + "r")
        elif ch in "NM~":
            out.append("N")
        elif ch == "ś":
            out.append("S")
        elif ch == "H":
            out.append("h")
        elif ch in "?ʼ":
            continue
        else:
            out.append(ch)
        start = False
    return "".join(out)


def roman_full(text: str) -> str:
    key = unicodedata.normalize("NFC", text.casefold()).replace("ʻ", "¤")
    for a, b in ROMAN:
        key = key.replace(unicodedata.normalize("NFC", a), b)
    return _full_from_key(re.sub(r"[˚.,;:()?'\"!]", "", key)).replace("¤", "ʻ")


def deva_full(text: str) -> str:
    return _full_from_key(deva_roman(text))


def collapse(key: str) -> str:
    """Doubled letters are one in Arabic script; initial A before ʻ or A is not doubled either."""
    key = re.sub(r"(.)\1+", r"\1", key)
    return re.sub(r"(?:h|A)$", "", key)      # silent final h, written for -a


def distance(one: str, other: str) -> int:
    row = list(range(len(other) + 1))
    for i, a in enumerate(one, 1):
        prev, row[0] = row[0], i
        for j, b in enumerate(other, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (a != b))
    return row[-1]
