"""Romanise the printed Devanagari and settle two letters that the texts use with a second value.

* ष is written for kh in most of these manuscripts (देषै = dekhai) and for ṣ in learned words
  (पुरुष = puruṣa). The bracketed modern equivalent usually shows which: ख, ख़ or क्ष against ष.
* ङ stands for the flapped ṛ or ṛh in about a hundred headwords (गाङना = gāṛanā), again shown by
  the equivalent; it is ṅ only before a consonant sign or after an anusvara.

The romanisation keeps the final inherent a, which counts in the metre.
"""

from __future__ import annotations

import itertools
import os
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

VOWELS = {"अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ऋ": "r̥", "ए": "e", "ऐ": "ai",
          "ओ": "o", "औ": "au"}
SIGNS = {"ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "r̥", "े": "e", "ै": "ai", "ो": "o",
         "ौ": "au"}
CONSONANTS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ", "च": "c", "छ": "ch", "ज": "j",
              "झ": "jh", "ञ": "ñ", "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ", "त": "t",
              "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh",
              "म": "m", "य": "y", "र": "r", "ल": "l", "ळ": "ḷ", "व": "v", "श": "ś", "ष": "ṣ",
              "स": "s", "ह": "h", "क़": "q", "ख़": "x", "ग़": "ġ", "ज़": "z", "फ़": "f", "ड़": "ṛ",
              "ढ़": "ṛh"}
NUKTA, VIRAMA = "़", "्"
ANUSVARA, CANDRABINDU, VISARGA = "ं", "ँ", "ः"
TILDE = "̃"
AMBIGUOUS_SS = re.compile(f"ष(?!{VIRAMA}[टठणनपकमव])")
AMBIGUOUS_NG = re.compile(f"(?<!{ANUSVARA})ङ(?!{VIRAMA})")
SIX = re.compile("ष(?:ट|ड|ण|न्म|ष|ोड)")     # the numeral keeps its ṣ: षट, षोडश


class RomanError(ValueError):
    pass


def romanise(text: str, choices: dict[int, str] | None = None) -> str:
    """Letter-by-letter romanisation; ``choices`` gives the value of ambiguous letters by index."""
    choices = choices or {}
    out: list[str] = []
    i, inherent = 0, False                # inherent: a consonant without a vowel sign yet

    def close() -> None:
        nonlocal inherent
        if inherent:
            out.append("a")
            inherent = False

    while i < len(text):
        char = text[i]
        step = 1
        if i + 1 < len(text) and text[i + 1] == NUKTA:
            char, step = char + NUKTA, 2
        if char in CONSONANTS:
            close()
            out.append(choices.get(i, CONSONANTS[char]))
            inherent = True
        elif char in SIGNS:
            if inherent:
                out.append(SIGNS[char])
                inherent = False
            elif char in "ैौ" and out and out[-1] == "a":      # अै and अौ are older spellings of ऐ, औ
                out[-1] = SIGNS[char]
            else:
                raise RomanError(f"vowel sign without a consonant in {text!r}")
        elif char in VOWELS:
            after_a = inherent or (out and out[-1] == "a")
            close()
            value = VOWELS[char]
            out.append({"i": "ï", "u": "ü"}.get(value, value) if after_a else value)
        elif char == VIRAMA:
            if not inherent:
                raise RomanError(f"virama without a consonant in {text!r}")
            inherent = False
        elif char == ANUSVARA:
            close()
            out.append("ṃ")
        elif char == CANDRABINDU:
            close()
            if not out or out[-1][0] not in "aiueoāīūïür":
                raise RomanError(f"candrabindu without a vowel in {text!r}")
            last = out[-1]
            out[-1] = last[0] + TILDE + last[1] + TILDE if last in ("ai", "au") else last + TILDE
        elif char == VISARGA:
            close()
            out.append("ḥ")
        elif char == "ऽ":
            close()
            out.append("’")
        elif char == "ॐ":
            close()
            out.append("oṃ")
        elif char == "-":
            close()
            out.append("-")
        else:
            raise RomanError(f"unexpected {char!r} in {text!r}")
        i += step
    close()
    return "".join(out)


def spots(part: str) -> dict[int, tuple[str, str]]:
    """Letters with two possible values: index -> (value if nothing else is known, other value)."""
    found = {m.start(): ("kh", "ṣ") if m.start() == 0 and not SIX.match(part) else ("ṣ", "kh")
             for m in AMBIGUOUS_SS.finditer(part) if part[max(0, m.start() - 2):m.start()] != "क्"}
    found |= {m.start(): ("ṛ", "ṛh") for m in AMBIGUOUS_NG.finditer(part)}
    return found


def witness(word: str, loose: bool = False) -> str:
    """An equivalent as it bears on the choice. Sanskrit kṣ answers to kh; loosely, s and ś answer to ṣ
    and k to kh, since the printed ष must stand for something in the modern word."""
    word = word.replace("क्ष", "ख").replace("ख" + NUKTA, "ख")
    if loose:
        word = word.replace("स", "ष").replace("श", "ष").replace("क", "ख")
    try:
        return romanise(word)
    except RomanError:
        return ""


def by_equivalent(part: str, equivalents: list[str]) -> str:
    """The reading closest to an equivalent that bears on the letters in question, or ''."""
    found = spots(part)
    if not found:
        return ""
    velar = any("kh" in v for v in found.values())
    words = [w for e in equivalents for w in (*e.split("-"), e.replace("-", "")) if w]
    tiers = [({witness(w) for w in words if re.search("[खष]" if velar else "[डढ]", w)}, 0.3)]
    if velar:
        if not SIX.match(part):
            tiers.append(({witness(w, True) for w in words if re.search("[सशक]", w)}, 0.6))
    for tests, enough in tiers:
        scored = sorted(((max(SequenceMatcher(None, text, w, autojunk=False).ratio() for w in tests), text)
                         for values in itertools.product(*found.values())
                         for text in [romanise(part, dict(zip(found, values)))]), reverse=True) if tests - {""} else []
        if scored and scored[0][0] >= enough and scored[0][0] > scored[1][0]:
            return scored[0][1]
    return ""


class Reader:
    """Reads headwords in two passes, so that a form without evidence of its own can follow the same
    spelling elsewhere in the dictionary."""

    def __init__(self, manual: dict[tuple[str, str], str]):
        self.manual = manual                                  # (entry or "", printed part) -> romanisation
        self.known: dict[str, Counter] = defaultdict(Counter)

    def learn(self, word: str, equivalents: list[str]) -> None:
        for part in word.split("-"):
            text = by_equivalent(part, equivalents)
            if text:
                self.known[part][self._values(part, text)] += 1

    @staticmethod
    def _values(part: str, text: str) -> tuple[str, ...]:
        """Which values were chosen, in order (recovered by comparing readings)."""
        found = spots(part)
        for values in itertools.product(*found.values()):
            if romanise(part, dict(zip(found, values))) == text:
                return values
        raise RomanError(f"{text!r} is not a reading of {part!r}")

    def read_part(self, part: str, equivalents: list[str], bracketless: bool, entry: str) -> tuple[str, str]:
        found = spots(part)
        if not found:
            return romanise(part), ""
        for key in ((entry, part), ("", part)):
            if key in self.manual:
                return self.manual[key], "manual"
        text = by_equivalent(part, equivalents)
        if text:
            return text, "equivalent"
        if part in self.known:
            return romanise(part, dict(zip(found, self.known[part].most_common(1)[0][0]))), "same spelling elsewhere"
        usual = {i: v[0] for i, v in found.items()}
        if bracketless and usual[min(found)] == "ṣ":
            return romanise(part, usual), "standard word"     # printed without an equivalent
        stem = part[:min(found) + 1]
        alike: dict[int, Counter] = defaultdict(Counter)
        for other, votes in self.known.items():
            if len(stem) > 1 and other.startswith(stem) and len(spots(other)) == len(found):
                alike[len(os.path.commonprefix([part, other]))].update(votes)
        if alike:
            values = alike[max(alike)].most_common(1)[0][0]
            return romanise(part, dict(zip(found, values))), "same stem elsewhere"
        return romanise(part, usual), "default"

    def read(self, word: str, equivalents: list[str], bracketless: bool, entry: str = "") -> tuple[str, str]:
        """(romanisation, how doubtful letters were settled)"""
        parts = [self.read_part(p, equivalents, bracketless, entry) if p else ("", "") for p in word.split("-")]
        return "-".join(p[0] for p in parts), "; ".join(dict.fromkeys(b for _, b in parts if b))
