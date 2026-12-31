"""Write the two sound profiles for Platts: conversion/platts-urdu.txt and platts-urdu-persoarabic.txt

The roman spelling is the same in both; what differs is `sh` (ष in Indic words, ش elsewhere), stop + h
(one aspirate in Indic words, two sounds in Persian and Arabic ones) and the nasal before a stop.
"""
import sys, unicodedata, re, itertools
from pathlib import Path
N = lambda s: unicodedata.normalize("NFC", s)
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[5] / "conversion"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from exceptions import INDIC, PERSO      # words whose spelling the rules would misread

VOWELS = {"a": "a", "ā": "ā", "i": "i", "ī": "ī", "u": "u", "ū": "ū", "e": "e", "o": "o", "ai": "ai", "au": "au",
          "ě": "ĕ", "ǒ": "ŏ", "ạ̄": "ā", "ụ": "u"}
NASAL = {"a": "ã", "ā": "ā̃", "i": "ĩ", "ī": "ī̃", "u": "ũ", "ū": "ū̃", "e": "ẽ", "o": "õ", "ai": "ãĩ", "au": "ãũ",
         "ě": "ĕ̃", "ǒ": "ŏ̃"}
STOPS = {"k": "k", "g": "g", "ć": "c", "j": "j", "ṭ": "ṭ", "ḍ": "ḍ", "t": "t", "d": "d", "p": "p", "b": "b"}
CONS = {**STOPS, "ṛ": "ṛ", "n": "n", "m": "m", "l": "l", "r": "r", "y": "y", "w": "v", "v": "v", "ś": "ś", "s": "s", "h": "h",
        "q": "q", "ḵẖ": "x", "g̠": "ɣ", "z": "z", "f": "f", "t̤": "t", "ṣ": "s", "s̤": "s", "ẓ": "z", "z̤": "z", "ẕ": "z",
        "ḥ": "h", "h̥": "ḣ", "r̤": "r", "ṇ": "ṇ", "ñ": "ñ", "ṉ": "n", "zh": "ź", "ʻ": "ʿ"}
SILENT = {"ẉ": ""}                                   # ḵẖẉāb: written, not spoken
MARKS = {"-": "-", " ": "#"}


def table(indic: bool) -> dict[str, str]:
    rules = {**VOWELS, **CONS, **SILENT, **MARKS}
    rules["sh"] = "ṣ" if indic else "ś"
    for v, out in NASAL.items():
        rules[v + "ṅ"] = out
        if indic:
            rules[v + "ṉ"] = out                     # vaṉś, śaṉsī: anusvāra again
    for v in ("a", "i", "u"):                        # aṅg, siṅghāṛā: a nasal stop after a short vowel
        for stop, to in (("kh", "kʰ"), ("k", "k"), ("gh", "gʰ"), ("g", "g")):
            rules[v + "ṅ" + stop] = VOWELS[v] + "ŋ" + to
        rules[v + "ṅg̠"] = VOWELS[v] + "ŋɣ"
    # vijṅān, mahṅgā, měhṅdī, lahṅḍā, lahṅṛā
    rules.update({"jṅ": "jñ", "jṅʼ": "jñʼ", "hṅg": "hŋg", "hṅd": "hnd", "hṅḍ": "hṇḍ", "hṅṛ": "hṇṛ"})
    for c in ("ćh", "ṭh", "ḍh", "ph", "kh", "gh", "ṛh"):        # never two sounds in Persian or Arabic words
        rules[c] = {**STOPS, "ṛ": "ṛ"}[c[:-1]] + "ʰ"
    if indic:
        for c, out in STOPS.items():
            rules[c + "h"] = out + "ʰ"
        rules.update({"nh": "nʰ", "mh": "mʰ", "lh": "lʰ"})
        for nasal, group in (("ŋ", "kg"), ("ñ", "ćj"), ("ṇ", "ṭḍ")):
            for c in group:
                rules["n" + c] = nasal + STOPS[c]
                rules["n" + c + "h"] = nasal + STOPS[c] + "ʰ"
        rules["ng̠"] = "nɣ"                           # not n + g with a line under nothing
    # hamza: silent between vowels, kept beside a consonant
    rules["ʼ"] = ""
    for c in [*CONS, "sh"]:
        rules["ʼ" + c] = "ʼ" + rules[c]
        if c not in ("h",):
            rules[c + "ʼ"] = rules[c] + "ʼ"
    if indic:
        for c in [*STOPS, "ṛ"]:
            rules["ʼ" + c + "h"] = "ʼ" + rules[c + "h"]
            rules[c + "hʼ"] = rules[c + "h"] + "ʼ"
    rules.update({k: v for k, v in (INDIC if indic else PERSO).items()})
    return {N(k): N(v) for k, v in rules.items()}


def write(path: Path, rules: dict[str, str]) -> None:
    lines = ["Grapheme\tIPA"] + [f"{k}\t{v}" for k, v in sorted(rules.items(), key=lambda kv: (len(kv[0]), kv[0]))]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    for name, indic in (("platts-urdu", True), ("platts-urdu-persoarabic", False)):
        rules = table(indic); write(OUT / f"{name}.txt", rules); print(name, len(rules))
