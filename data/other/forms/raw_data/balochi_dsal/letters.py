"""The letters of the five books: what they stand for, and how Jambu writes them.

Barker and Mumtaz Ahmad write phonemically, ‹y› and ‹w› being both the short vowels [ɪ ʊ] and the consonants [j w]:
"before and after vowels /y/ is interpreted as a consonant; elsewhere this symbol denotes a vowel" (Mumtaz Ahmad, p. vii).
`spoken` writes their forms in IPA; the tables in ``conversion/`` turn that, or the spelling of Collett and Dames, into the
letters that Jambu uses for all languages.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from pathlib import Path

PROFILES = {"barker": "barker-baluchi", "mumtaz": "barker-baluchi", "collett": "collett-baluchi", "dames": "dames-baluchi"}
VOWELS = "aeiouə"
PLAIN = {"č": "t͡ʃ", "c": "t͡ʃ", "j": "d͡ʒ", "š": "ʃ", "ž": "ʒ", "T": "ʈ", "D": "ɖ", "R": "ɽ", "G": "ɣ", "γ": "ɣ", "g": "ɡ",
         "ẓ": "z", "ẕ": "z", "z̤": "z", "ṣ": "s", "s̤": "s", "ḥ": "h", "ṭ": "t", "ʻ": ""}     # Arabic letters with one sound in Baluchi
LONG = {"a": "aː", "e": "eː", "i": "iː", "o": "oː", "u": "uː", "ə": "ə", "y": "ɪ", "w": "ʊ"}
STOPS = "kɡtdpbʈɖɽ"
here = Path(__file__).resolve()
CONVERSION = next((p / "conversion" for p in here.parents if (p / "conversion").is_dir()), here.parents[1] / "conv")


def spoken(form: str) -> str:
    """A form in the phonemic letters of Barker or Mumtaz Ahmad in IPA; letters in square brackets are left out by some speakers."""
    form = unicodedata.normalize("NFC", form).replace("[", "(").replace("]", ")")
    out = []
    units = re.findall(r"[zs]̤|.̃|.", unicodedata.normalize("NFC", form))
    units = [unicodedata.normalize("NFD", u)[0] + "̃" if unicodedata.normalize("NFD", u).endswith("̃") else u for u in units]
    for i, unit in enumerate(units):
        base, nasal = unit[0] if unit.endswith("̃") else unit, unit.endswith("̃")
        after = next((u[0] for u in units[i + 1:i + 2]), " ")
        before = units[i - 1][0] if i else " "
        if base in "yw" and not nasal and (after in VOWELS or before in VOWELS):
            glide = after in VOWELS or after == base
            out.append({"y": "j" if glide else "i̯", "w": "w" if glide else "u̯"}[base])
        elif base in LONG:
            vowel = LONG[base]
            out.append(vowel[0] + "̃" + vowel[1:] if nasal else vowel)
        else:
            out.append(PLAIN[unit] if unit in PLAIN else PLAIN.get(base, base) + ("̃" if nasal else ""))
    text = "".join(out)
    text = re.sub(rf"([{STOPS}]|t͡ʃ|d͡ʒ)h", r"\1ʰ", text)
    text = re.sub(rf"([{STOPS}]|t͡ʃ|d͡ʒ)ʰ\1ʰ", r"\1\1ʰ", text)              # ‹ThTh› is a long aspirate
    return unicodedata.normalize("NFC", text)


@functools.cache
def profile(name: str) -> dict[str, str]:
    """A table of ``conversion/``: each grapheme with what Jambu writes for it."""
    rows = [line.split("\t") for line in (CONVERSION / f"{name}.txt").read_text(encoding="utf-8").splitlines()[1:] if line.strip()]
    return {unicodedata.normalize("NFC", a): "" if b == "NULL" else b for a, b in rows}


def house(form: str, book: str) -> str:
    """A form of one of the books in Jambu's letters, as the build writes it."""
    text = spoken(form) if book in ("barker", "mumtaz") else unicodedata.normalize("NFC", form)
    table = profile(PROFILES[book])
    longest = max(map(len, table))
    out, i = [], 0
    while i < len(text):
        for size in range(min(longest, len(text) - i), 0, -1):
            if text[i:i + size] in table:
                out.append(table[text[i:i + size]])
                i += size
                break
        else:
            if text[i] not in " -":
                raise ValueError(f"{book}: no letter for {text[i]!r} (U+{ord(text[i]):04X}) in {form!r}")
            out.append(text[i])
            i += 1
    return unicodedata.normalize("NFC", "".join(out))
