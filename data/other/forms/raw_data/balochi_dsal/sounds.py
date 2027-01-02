"""A rough key for comparing words of the five books: consonants without breath or friction, vowels without length."""
from __future__ import annotations

import re
import unicodedata

PLAIN = {"ə": "a", "ɪ": "i", "ʊ": "u", "γ": "g", "ɣ": "g", "G": "g", "x": "k", "q": "k", "θ": "t", "ð": "d", "T": "t", "D": "d", "R": "r", "ṅ": "n", "f": "p", "v": "w", "ʻ": "", "ʿ": "", "ʾ": ""}
DIGRAPHS = {"sh": "š", "zh": "ž", "ch": "č", "kh": "k", "gh": "g", "ph": "p", "th": "t", "dh": "d", "bh": "b", "jh": "j", "ṭh": "t", "ḍh": "d", "ṛh": "r"}


def plain(form: str, book: str) -> str:
    """One spelling for all five books: š ž č j, plain stops, vowels a i u e o."""
    form = unicodedata.normalize("NFC", re.sub(r"[\[\]()!?.]", "", form))
    if book in ("barker", "mumtaz"):
        form = re.sub(r"(?<![aeiouəãẽĩõũ])y(?![aeiouəãẽĩõũ])", "i", re.sub(r"(?<![aeiouəãẽĩõũ])w(?![aeiouəãẽĩõũ])", "u", form))
        form = form.replace("c", "č") if book == "mumtaz" else form
        form = re.sub(r"(?<=[kgtpTcčjbdD])h", "", form)
    else:
        for two, one in DIGRAPHS.items():
            form = form.replace(two, one)
        form = re.sub(r"(?<=[čjbdgkptṭḍ])h", "", form)
    form = "".join(PLAIN.get(ch, ch) for ch in form)
    form = "".join(ch for ch in unicodedata.normalize("NFD", form) if ch == "\u030c" or not unicodedata.combining(ch))
    form = unicodedata.normalize("NFC", form)
    return re.sub(r"(.)\1", r"\1", form)


def skeleton(form: str, book: str) -> str:
    """The consonants alone, the endings of verbs and nouns included."""
    return re.sub(r"[aeiouyw\s-]", "", plain(form, book).replace("h", ""))
