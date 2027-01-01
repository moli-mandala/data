"""Spellings: clean up the roman forms, normalise the scripts, and choose the sound profile.

Platts writes ``sh`` for both ष and ش, and ``th`` both for थ and for ت + ه.  Which of the two is meant
follows from the scripts beside the word, so the words are divided over two profiles:

``indic``     conversion/platts-urdu.txt              sh = ṣ, th = tʰ, nk = ŋk
``perso``     conversion/platts-urdu-persoarabic.txt  sh = ś, th = t + h, nk = nk
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

INDIC, PERSO = "indic", "perso"
STOPS = "کگچجٹڈتدپبڑ"          # letters that an aspirate can follow


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


@lru_cache(maxsize=None)
def roman(text: str) -> str:
    """A printed roman form in one spelling: lower case, one sign for ain, ć and the short ě ǒ."""
    text = nfc(text).replace("\u00a0", " ").strip(" .,;:=")
    if text[:1].isupper() or re.search(r"[- ʻ][A-ZÁĀ]", text):
        text = nfc(unicodedata.normalize("NFD", text).replace("A\u0301", "ā")).casefold()
    text = re.sub(r"(?<![^\s\-])['‘](?=\w)", "ʻ", text)         # 'umr → ʻumr
    text = re.sub(r"['’]", "ʼ", text)
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"c(?!\u0301)", "c\u0301", text)              # a lost accent: caṛhānā
    text = re.sub(r"([eo])\u0306", "\\1\u030c", text)           # ĕ ŏ → ě ǒ
    text = nfc(text).replace("ë", "ě").replace("é", "ě")
    return re.sub(r"\s+", " ", re.sub(r"\s*-\s*", "-", text)).strip(" -.,;:=")


# ------------------------------------------------------------------------------- Arabic script

LETTERS = {"ٿ": "ٹ", "ڐ": "ڈ", "ڙ": "ڑ", "ك": "ک", "ى": "ی", "ي": "ی", "ﻧ": "ن", "ﮩ": "ہ", "ۃ": "ة", "ـ": "",
           "\u200c": "", "\u200d": "", "\u200e": "", "\u200f": ""}


def arabic(text: str, form: str, convert) -> list[str]:
    """Urdu spelling(s) of a printed Arabic-script form.

    DSAL types Sindhi letters for ٹ ڈ ڑ and one ه for both letters he.  Urdu writes an aspirate with ھ and
    the sound h with ہ; which of them a ه stands for follows from ``form``, the roman form beside it, read
    through its sound profile (``convert``).
    """
    form = roman(form)
    house = convert(re.sub("ḥ", "", form))
    breath = re.sub(r"[^hʰḣ]", "", house)                          # one sign for each he, in order
    out = []
    for part in re.split(r"\s*[,،]\s*", nfc(text)):
        part = "".join(LETTERS.get(ch, ch) for ch in part)
        part = part.replace("\u0674و", "ؤ")
        part = re.sub(r"\s+", " ", part.replace(".", " ")).strip()
        if not part:
            continue
        # DSAL types a final aspirate as two letters he (ابدهہ abidh)
        once = re.sub(r"[هہ]{2}(?!\w)", "ه", part)
        for part in dict.fromkeys((once, part, re.sub("[هہ]{2}", "ه", part))):
            spots = [i for i, ch in enumerate(part) if ch in "هہھ"]
            if len(spots) == len(breath):
                signs = breath
                break
            if len(spots) == len(breath) + 1 and part[-1] in "هہ":
                signs = breath + "h"                               # the silent he of پردہ parda
                break
        else:
            part = once
            spots = [i for i, ch in enumerate(part) if ch in "هہھ"]
            signs = "".join("ʰ" if i and part[i - 1] in STOPS and "ʰ" in breath else "h" for i in spots)
        chars = list(part)
        for i, sign in zip(spots, signs):
            chars[i] = "ھ" if sign == "ʰ" else "ہ"
        words, spoken = "".join(chars).split(" "), re.split(r"[ \-]", form)
        if len(words) != len(spoken):
            spoken = [""] * (len(words) - 1) + [form]
        words = [re.sub("ی$", "ے", w) if re.search(r"(?:e|ai)$", s) else w for w, s in zip(words, spoken)]
        out.append(" ".join(words))
    return list(dict.fromkeys(out))


def devanagari(text: str) -> str:
    text = nfc(text).replace("\u200c", "").replace("\u200d", "")
    return re.sub(r"\s+", " ", re.sub(r"\s*[-‐]\s*", "-", text)).strip(" .,;:-")


# ------------------------------------------------------------------------------------- profile

ASPIRATE = re.compile(r"(?:[kgjṭḍtdpbṛ]|ć)h(?!̥)")
# clusters that only Sanskrit words have, and spellings of Sanskrit words that begin otherwise
SANSKRIT = re.compile(r"ksh|shṭ|shṇ|shy|bishn|biśesh|pushp|jyotish")


def route(form: str, deva: list[str], label: str) -> str:
    """The profile that reads ``form`` rightly."""
    form = roman(form)
    letters = "".join(deva)
    if "sh" in form.replace("s-h", ""):
        if letters:
            return INDIC if "ष" in letters else PERSO if "श" in letters else INDIC
        # Platts writes श as ś, so sh is ष in a word that he calls Sanskrit
        marks = set(label.split())
        return INDIC if "S" in marks or not marks & {"P", "A", "T"} and SANSKRIT.search(form) else PERSO
    if letters:
        return INDIC
    if re.search(r"\b[HS]\b", label) or re.match(ASPIRATE, form):      # no Persian word begins with an aspirate
        return INDIC
    return INDIC if ASPIRATE.search(form) and not re.fullmatch(r"[APT]\.?(?: [APT]\.?)*", label) else PERSO
