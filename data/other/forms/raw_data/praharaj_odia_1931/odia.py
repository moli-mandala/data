"""Odia script: tidy typing, the house romanisation, and the romanisation that the book prints."""

from __future__ import annotations

import re
import unicodedata

VIRAMA, NUKTA = "\u0b4d", "\u0b3c"
RRA, RRHA = "\u0b5c", "\u0b5d"                                     # ଡ଼, ଢ଼ as single letters
CONSONANTS = {
    "କ": "k", "ଖ": "kh", "ଗ": "g", "ଘ": "gh", "ଙ": "ṅ", "ଚ": "c", "ଛ": "ch", "ଜ": "j", "ଝ": "jh", "ଞ": "ñ",
    "ଟ": "ṭ", "ଠ": "ṭh", "ଡ": "ḍ", "ଢ": "ḍh", "ଣ": "ṇ", "ତ": "t", "ଥ": "th", "ଦ": "d", "ଧ": "dh", "ନ": "n",
    "ପ": "p", "ଫ": "ph", "ବ": "b", "ଭ": "bh", "ମ": "m", "ଯ": "j", "ର": "r", "ଲ": "l", "ଳ": "ḷ", "ଵ": "b",
    "ଶ": "ś", "ଷ": "ṣ", "ସ": "s", "ହ": "h", "ୟ": "y", "ୱ": "w", RRA: "ṛ", RRHA: "ṛh",
}
VOWELS = {"ଅ": "a", "ଆ": "ā", "ଇ": "i", "ଈ": "ī", "ଉ": "u", "ଊ": "ū", "ଋ": "r̥", "ୠ": "r̥̄", "ଌ": "l̥", "ୡ": "l̥̄",
          "ଏ": "e", "ଐ": "ai", "ଓ": "o", "ଔ": "au"}
SIGNS = {"ା": "ā", "ି": "i", "ୀ": "ī", "ୁ": "u", "ୂ": "ū", "ୃ": "r̥", "ୄ": "r̥̄", "େ": "e", "ୈ": "ai", "ୋ": "o", "ୌ": "au"}
MARKS = {"ଂ": "ṁ", "ଃ": "ḥ"}
NASAL = "ଁ"
LETTER = re.compile("[\u0b05-\u0b39\u0b5c-\u0b61\u0b71]")

# The romanisation of the book (preface to volume 1), folded to one letter for each sign
BOOK_CONSONANTS = CONSONANTS | {"ଚ": "ch", "ଛ": "chh", "ଯ": "J", "ଳ": "ḻ", "ଶ": "ṡ", "ଷ": "sh", RRA: "R", RRHA: "RH"}
BOOK_VOWELS = VOWELS | {"ଋ": "ṛu", "ୠ": "ṝu", "ଌ": "ḷu", "ୡ": "ḷū", "ଐ": "E", "ଔ": "O"}
BOOK_SIGNS = SIGNS | {"ୃ": "ṛu", "ୄ": "ṝu", "ୈ": "E", "ୌ": "O"}


def tidy(text: str) -> str:
    """One code for every sign: DSAL's typists mixed composed and decomposed letters."""
    text = text.replace("ଡ" + NUKTA, RRA).replace("ଢ" + NUKTA, RRHA)
    text = text.replace("\u0b47\u0b3e", "\u0b4b").replace("\u0b47\u0b56", "\u0b48").replace("\u0b47\u0b57", "\u0b4c")
    text = text.replace("\u0b4b\u0b57", "\u0b4c").replace("\u0b05\u0b3e", "\u0b06")
    text = re.sub("([\u0b01-\u0b03])([\u0b3e-\u0b4c])", r"\2\1", text)       # vowel sign typed after a nasal sign
    text = re.sub("([\u0b01-\u0b03\u0b3e-\u0b4d])\\1+", r"\1", text)         # the same sign typed twice
    text = re.sub(f"([ଡଢ])([\u0b01-\u0b03\u0b3e-\u0b4d]+){NUKTA}+", lambda m: {"ଡ": RRA, "ଢ": RRHA}[m.group(1)] + m.group(2), text)
    text = re.sub(f"{NUKTA}+([ଡଢ])", lambda m: {"ଡ": RRA, "ଢ": RRHA}[m.group(1)], text).replace(NUKTA, "")   # typed before its letter, or astray
    return re.sub("[\u200b-\u200d\ufeff]", "", text)


def settled(text: str) -> str:
    """ଯ after a virama is the sign ୟ, except after ର (ର୍ଯ୍ୟ): DSAL's typists mixed the two up."""
    return re.sub(f"(?<!ର){VIRAMA}ଯ", f"{VIRAMA}ୟ", tidy(text).replace(f"ର{VIRAMA}ୟ", f"ର{VIRAMA}ଯ"))


def syllables(text: str, consonants: dict[str, str], vowels: dict[str, str], signs: dict[str, str]):
    """(sound, kind) of every sign, with the inherent vowel written out."""
    i, size = 0, len(text)
    while i < size:
        char = text[i]
        i += 1
        if char in consonants:
            yield consonants[char], "consonant"
            if i < size and text[i] == VIRAMA:
                i += 1
            elif i < size and text[i] in signs:
                yield signs[text[i]], "vowel"
                i += 1
            else:
                yield "a", "vowel"
        elif char in vowels:
            yield vowels[char], "initial"
        elif char in signs:                                        # a sign without its letter, kept to be seen
            yield signs[char], "stray"
        else:
            yield char, "mark" if char in MARKS or char == NASAL else "other"


def romanise(text: str) -> str:
    """House romanisation, as CDIAL writes Odia: ଅଁଳା → ãḷā, କଇଁଚ → kaĩca, ଦଉଡ଼ି → daüṛi."""
    out: list[str] = []
    for sound, kind in syllables(tidy(text), CONSONANTS, VOWELS, SIGNS):
        if kind == "mark":
            if sound == NASAL:
                last = next((n for n in range(len(out) - 1, -1, -1) if re.search("[aeiouāīūïü\u0325\u0304]$", out[n])), None)
                if last is None:
                    out.append("m̐")
                else:                                              # typed after a consonant without a vowel, it belongs to the vowel before
                    out[last] = unicodedata.normalize("NFC", out[last] + "\u0303")
            else:
                out.append(MARKS[sound])
        elif kind == "initial" and out and out[-1][-1] in "aā" and sound in ("i", "u"):
            out.append({"i": "ï", "u": "ü"}[sound] if out[-1] == "a" else sound)
        else:
            out.append(sound)
    return unicodedata.normalize("NFC", "".join(out))


def printed(text: str) -> str:
    """The romanisation that the book would print under an Odia headword, in the letters of ``fold_printed``."""
    out = []
    for sound, kind in syllables(tidy(text), BOOK_CONSONANTS, BOOK_VOWELS, BOOK_SIGNS):
        out.append({"ଂ": "ṁ", "ଃ": "ḥ", NASAL: "ñ"}.get(sound, sound))
    return "".join(out)


BELOW = "[\u0331\u0332\u0320]"


def fold_printed(text: str) -> str:
    """DSAL's typing of the printed romanisation, with one letter for each sign."""
    text = unicodedata.normalize("NFD", text.lower()).replace("n\u0304", "n\u0303")
    text = re.sub(f"r[\u0331\u0332\u0320\u0323]*d[\u0323\u0331\u0332\u0320]*h{BELOW}", "RH", text)
    text = re.sub(f"r{BELOW}d[\u0323\u0331\u0332\u0320]*", "R", text)
    text = re.sub(f"a{BELOW}*i{BELOW}+|a{BELOW}+i{BELOW}*", "E", text)
    text = re.sub(f"a{BELOW}*u{BELOW}+|a{BELOW}+u{BELOW}*", "O", text)
    return unicodedata.normalize("NFC", text.replace("j\u0304", "J"))


def readable(text: str) -> str:
    """The romanisation of the book inside an English sentence, in ordinary letters: J̄oga → Joga, Oṟḍ̠iā → Oṛiā, Ṡiba → Śiba."""
    text = unicodedata.normalize("NFD", text)
    if not re.search("[\u0331\u0332\u0320\u0307]|[jn]\u0304|r\u0323u", text, re.I):
        return unicodedata.normalize("NFC", text)
    text = re.sub("(r)\u0323u", "\\1\u0325", text, flags=re.I)
    text = re.sub(f"(r)[\u0331\u0332\u0320\u0323]*d[\u0323\u0331\u0332\u0320]*(h){BELOW}", "\\1\u0323\\2", text, flags=re.I)
    text = re.sub(f"(r){BELOW}+d[\u0323\u0331\u0332\u0320]*", "\\1\u0323", text, flags=re.I)
    text = re.sub(f"(a){BELOW}*([iu]){BELOW}+|(a){BELOW}+([iu]){BELOW}*", lambda m: (m[1] or m[3]) + (m[2] or m[4]), text, flags=re.I)
    text = re.sub("(j)\u0304", "\\1", text, flags=re.I)
    text = re.sub("(n)\u0304", "\\1\u0303", text, flags=re.I)
    text = re.sub(f"(l){BELOW}", "\\1\u0323", text, flags=re.I)
    text = re.sub("(s)\u0307", "\\1\u0301", text, flags=re.I)
    return unicodedata.normalize("NFC", re.sub(BELOW, "", text))
