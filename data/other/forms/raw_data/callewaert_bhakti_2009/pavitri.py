"""Decode the legacy Devanagari font PAVITRI-Normal (used throughout the PDF) into Unicode.

The PDF maps each glyph to a Latin character, so its text layer reads ``v¡dojh`` for अँकवरी. The
tables below give the glyph behind every character. They were drawn up from the embedded font
outlines and checked against rendered pages (README.md, "Character map"); every one of the 14
embedded font subsets uses the same character for the same glyph.
"""

from __future__ import annotations

import re
import unicodedata

VIRAMA = "\u094d"
NUKTA = "\u093c"

# glyphs that are whole consonants, independent vowels or conjuncts
FULL = {
    "#": "रु", ":": "रू", ",": "ए", ";": "य", "<": "ढ", "=": "त्र", ">": "झ", "B": "ठ", "G": "ळ",
    "J": "श्र", "K": "ज्ञ", "M": "ड", "N": "छ", "Q": "फ", "V": "ट", "_": "ऋ", "b": "इ", "c": "ब",
    "d": "क", "e": "म", "g": "ह", "i": "प", "j": "र", "l": "स", "m": "उ", "n": "द", "o": "व",
    "p": "च", "r": "त", "t": "ज", "u": "न", "v": "अ", "x": "ग", "y": "ल", "|": "द्य", "}": "द्व",
    "ƒ": "ख़", "„": "ग़", "…": "ज़", "†": "फ़", "‡": "क़", "‹": "ङ्क", "›": "ङ्ग", "ˆ": "ङ्ग", "œ": "ह्न",
    "Ÿ": "क्त", "ä": "क्त", "¬": "ॐ", "Á": "आ", "Â": "ख", "Ã": "ई", "Ä": "घ", "Å": "ऊ", "Æ": "ण",
    "É": "थ", "Ì": "ध", "Í": "आँ", "Î": "ओ", "Ï": "औ", "Ñ": "कृ", "Ó": "श", "Ô": "ष", "Õ": "क्ष",
    "Ø": "क्र", "Û": "क्र", "à": "ह्व", "á": "ह्य", "â": "हृ", "ã": "ह्म", "å": "द्ग", "æ": "द्र",
    "ç": "प्र", "é": "न्न", "ê": "ट्ट", "ë": "ट्ठ", "ì": "ड्ड", "í": "द्द", "ò": "स्र", "ó": "स्त्र",
    "ô": "क्क", "Ð": "ह्न", "ð": "द्ध", ")": "द्ध", "‰": "ड़ु", "³": "ङ", "·": "ऽ",
}
# half consonants, completed by the next consonant or by the vertical stem "k"
HALF = {
    '"': "ष्", "'": "श्", ".": "ण्", "/": "ध्", "?": "ध्", "è": "ध्", "C": "ब्", "D": "क्", "E": "म्",
    "F": "थ्", "H": "भ्", "I": "प्", "L": "स्", "O": "व्", "P": "च्", "R": "त्", "T": "ज्", "U": "न्",
    "X": "ग्", "Y": "ल्", "[": "ख्", "{": "क्ष्", "¶": "फ्", "¸": "य्", "Ö": "झ्", "Ù": "त्त्", "Ü": "श्",
    "×": "ञ्", "“": "फ़्", "’": "ख़्", "‘": "क़्", "\uf022": "ष्", "\uf027": "श्",
}
MATRA = {"k": "ा", "h": "ी", "q": "ु", "÷": "ु", "ù": "ु", "w": "ू", "û": "ू", "`": "ृ", "s": "े",
         "S": "ै", "¨": "ो", "©": "ौ"}
SIGN = {"a": "ं", "¡": "ँ", "¢": "ः"}
# glyphs that draw two signs at once; "Z" is the reph (र् before the syllable)
MULTI = {"®": "Sa", "—": "sa", "Š": "¨a", "°": "ha", "Ë": "hZ", "Ž": "Za"}
# the i-sign stands to the left of its consonant; some variants also carry a reph or an anusvara
SHORT_I = {"f": "", "£": "Z", "¯": "a", "²": "Za"}
PUNCT = {"$": "+", "%": ":", "&": "-", "-": ".", "@": "/", "A": "।", "\\": "?", "]": ",", "¼": "(",
         "½": ")", " ": " ", "ž": " ", "\uf020": " "}
VOWEL_PLUS_SIGN = {("ए", "े"): "ऐ", ("ए", "ै"): "ऐ", ("अ", "ो"): "ओ", ("अ", "ौ"): "औ",
                   ("आ", "े"): "ओ", ("आ", "ै"): "औ"}
SIGN_PLUS_SIGN = {("ा", "े"): "ो", ("ा", "ै"): "ौ", ("े", "ा"): "ो"}

# characters that can only continue a syllable, and characters that need something after them
DEPENDENT = frozenset(set(MATRA) | set(SIGN) | set(MULTI) | set("Zz~+îª"))
UNFINISHED = frozenset(set(SHORT_I) | set(HALF))


class _Syllable:
    __slots__ = ("cons", "matra", "sign", "reph", "open")

    def __init__(self, cons: str, open_: bool = False):
        self.cons, self.matra, self.sign, self.reph, self.open = cons, "", "", False, open_

    def text(self) -> str:
        return ("र" + VIRAMA if self.reph else "") + self.cons + self.matra + self.sign


def decode(raw: str, warnings: list | None = None) -> str:
    """Unicode text of one run of PAVITRI characters; odd sequences are added to ``warnings``."""
    out: list[str] = []
    cur: _Syllable | None = None
    short_i: str | None = None

    def warn(kind: str) -> None:
        if warnings is not None:
            warnings.append((kind, raw))

    def close() -> None:
        nonlocal cur
        if cur is not None:
            out.append(cur.text())
            cur = None

    def place_short_i() -> None:
        nonlocal short_i
        if short_i is not None and cur is not None and not cur.open:
            cur.matra = "ि" + cur.matra
            cur.reph = cur.reph or "Z" in short_i
            cur.sign += "ं" if "a" in short_i else ""
            short_i = None

    def close_half(kind: str) -> None:
        warn(kind)
        cur.cons = cur.cons[:-1]
        cur.open = False
        place_short_i()

    # a candrabindu typed after a blank belongs to the syllable before the blank; W is its bowl
    text = re.sub(r"[ \uf020]+(?=¡)", "", raw).replace("Wa", "¡").replace("aW", "¡")
    for ch in "".join(MULTI.get(c, c) for c in text):
        if ch in SHORT_I:
            close()
            if short_i is not None:
                warn("double-i")
            short_i = SHORT_I[ch]
        elif ch in FULL:
            if cur is not None and cur.open:
                cur.cons += FULL[ch]
                cur.open = False
            else:
                close()
                cur = _Syllable(FULL[ch])
            place_short_i()
        elif ch in HALF:
            if cur is not None and cur.open:
                cur.cons += HALF[ch]
            else:
                close()
                cur = _Syllable(HALF[ch], True)
        elif ch == "k" and cur is not None and cur.open:   # the stem that completes a half form
            cur.cons = cur.cons[:-1]
            cur.open = False
            place_short_i()
        elif ch in MATRA:
            sign = MATRA[ch]
            if cur is None:
                warn("stray-vowel-sign")
                out.append(sign)
                continue
            if cur.open:
                close_half("vowel-sign-on-half")
            if sign == "ा" and cur.cons == "अ" and not cur.matra:
                cur.cons = "आ"
            elif not cur.matra and (cur.cons, sign) in VOWEL_PLUS_SIGN:
                cur.cons = VOWEL_PLUS_SIGN[cur.cons, sign]
            elif (cur.matra[-1:], sign) in SIGN_PLUS_SIGN:
                cur.matra = cur.matra[:-1] + SIGN_PLUS_SIGN[cur.matra[-1:], sign]
            else:
                cur.matra += sign
        elif ch in SIGN:
            if cur is None:
                warn("stray-sign")
                out.append(SIGN[ch])
                continue
            if cur.open:
                close_half("sign-on-half")
            if SIGN[ch] not in cur.sign:
                cur.sign += SIGN[ch]
        elif ch == "Z":
            if cur is None:
                warn("stray-reph")
            elif cur.cons == "इ":
                cur.cons = "ई"
            elif cur.reph:
                warn("double-reph")
            else:
                cur.reph = True
        elif ch in "zª":
            if cur is None:
                warn("stray-subscript-r")
            elif cur.open:
                cur.cons += "र"
                cur.open = False
                place_short_i()
            elif not cur.cons.endswith(VIRAMA + "र"):         # typed twice in ब्रज
                cur.cons += VIRAMA + "र"
        elif ch == "î":
            if cur is not None and cur.open:
                cur.cons += "य"
                cur.open = False
                place_short_i()
            elif cur is not None and not cur.matra and not cur.sign:
                cur.cons += VIRAMA + "य"
            else:
                warn("subscript-y-after-vowel")
                close()
                cur = _Syllable("य")
        elif ch == "~":
            if cur is None:
                warn("stray-virama")
            elif cur.matra == "ि" and not cur.sign:           # "प ि द ् म नी" is पद्मिनी
                cur.cons, cur.matra, cur.open, short_i = cur.cons + VIRAMA, "", True, ""
            elif cur.matra or cur.sign:
                warn("virama-after-vowel")
            elif not cur.open:
                cur.cons += VIRAMA
                cur.open = True
        elif ch == "+":
            if cur is None:
                warn("stray-nukta")
            elif cur.cons.endswith(VIRAMA):
                cur.cons = cur.cons[:-1] + NUKTA + VIRAMA
            else:
                cur.cons += NUKTA
        elif ch == "%" and cur is not None and not cur.open:
            cur.sign += "ः"                                   # the colon glyph serves as visarga
        elif ch in PUNCT:
            close()
            if short_i is not None:
                warn("dangling-i")
                short_i = None
            out.append(PUNCT[ch])
        else:
            close()
            warn("unknown:" + ch)
            out.append("\ufffd")
    close()
    if short_i is not None:
        warn("dangling-i")
    return tidy(unicodedata.normalize("NFC", "".join(out)))


def tidy(text: str) -> str:
    """Drop vowel signs, nuktas and nasal signs that were typed twice over one another."""
    text = re.sub(r"([\u093c\u093e-\u094c])\1+", r"\1", text)
    text = text.replace("ौै", "ौ").replace("ैे", "ै")
    return re.sub(r"ंँ|ँं", "ँ", text)
