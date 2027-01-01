"""Standard spelling of the Sanskrit words that the book names: Odia script writes v like b, l like ḷ, and doubles letters after r.

``sanskrit-b.txt`` lists the words that have b; it was drawn up with the dictionaries of Monier-Williams and Apte, and for words
that neither has from the letters around it (right for 3,967 of 4,000 words left out for a test).

``roots.csv`` corrects the names of verb roots (``read`` as ``root_name`` reads them, ``entry`` if only one place is meant): the digital
text often lacks the sign that a letter has no vowel (ମସଜ for ମସ୍ଜ୍) and mixes up the short and long vowels and ହୁ/ହୃ, ଦ୍ୱ/ଦୃ.
"""

from __future__ import annotations

import csv
import functools
import re
from pathlib import Path

from odia import romanise, tidy

NASALS = (("[kg]", "ṅ"), ("[cj]", "ñ"), ("[ṭḍ]", "ṇ"), ("[td]", "n"), ("[pb]", "m"))
VOWEL = "(?:[aāiīuūeo]|r̥)"
BEFORE_ROOT = {"ṇijanta", "ṇic", "ṇica", "kimvā", "kiṁvā", "kivā", "vā", "upapūrvaka", "samapūrvaka", "sautra", "sautrā"}       # the grammar's words, not names of roots


def plain(text: str) -> str:
    text = romanise(tidy(text).replace("ଯ", "ୟ").replace("ବ", "ୱ").replace("ଵ", "ୱ").replace("ଽ", "'")).replace("w", "v").replace("ḷ", "l").replace("ṛ", "ḍ")
    text = re.sub(r"r(k|g|c|j|ṇ|t|d|p|b|m|y|v|l|s|ś|ṣ)(?=\1)", "r", text)
    for before, nasal in NASALS:
        text = re.sub(f"ṁ(?={before})", nasal, text)
    return text


@functools.cache
def with_b() -> dict[str, str]:
    words = (Path(__file__).parent / "sanskrit-b.txt").read_text(encoding="utf-8").split()
    return {re.sub("b(?!h)", "v", w): w for w in words}


def sanskrit(text: str) -> str:
    """ବହୁବ୍ରୀହି → bahuvrīhi, ବିଦ୍ୟା → vidyā, ଧର୍ମ୍ମ → dharma."""
    return " ".join(with_b().get(w, w) for w in plain(text).split())


def root_name(form: str) -> str:
    """vaha → vah, bhanaj → bhañj, masaj → masj, ṇijanta yuj → yuj."""
    words = [w.strip(".,=—-") for w in form.split()]
    while len(words) > 1 and words[0] in BEFORE_ROOT:
        words.pop(0)
    for i, word in enumerate(words):
        if i and (word.startswith("ṇi") or word in ("kvip", "san")):
            words = words[:i]
            break
    if len(words) != 1:
        return " ".join(words)
    name = words[0]
    name = re.sub(r"([aiu̥])(?:([nṇñṅm])a(?=(?:[kgcjṭḍtdpb]h?|[śh])a?$)|sa(?=ja?$))", lambda m: m.group(1) + (m.group(2) or "s"), name)
    if re.fullmatch(f"[^aāiīuūeo]*{VOWEL}[^aāiīuūeo]+a", name.replace("r̥", "u")) or re.search("[ṣs]a$", name) and len(name) > 3:
        name = name[:-1]
    for before, nasal in (*NASALS, ("[śṣsh]", "ṁ")):
        name = re.sub(f"n(?={before})", nasal, name)
    return name


@functools.cache
def roots() -> dict[tuple[str, str], str]:
    with open(Path(__file__).parent / "roots.csv", encoding="utf-8", newline="") as handle:
        return {(row["read"], row["entry"]): row["meant"] for row in csv.DictReader(handle)}


def root(text: str, entry: str) -> str:
    """The name of a verb root in the entry with this key; empty where the book names none."""
    name, table = root_name(sanskrit(text)), roots()
    return table.get((name, entry), table.get((name, ""), name))
