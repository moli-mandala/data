"""McGregor's transliteration of Devanagari: the inherent a is dropped where Hindi does not say it, and ă where it is weak."""
from __future__ import annotations

import re
import unicodedata

CONSONANTS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलळवशषसह", (
    "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l ḷ v ś ṣ s h").split()))
DOTTED = {"क": "q", "ख": "ḵẖ", "ग": "ḡ", "ज": "z", "ड": "ṛ", "ढ": "ṛh", "फ": "f", "य": "y", "न": "n", "र": "r"}
VOWELS = {"अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ऋ": "r̥", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e", "ॠ": "r̥̄"}
SIGNS = {"ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "r̥", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e", "ॄ": "r̥̄"}
NASAL = {**dict.fromkeys(("k", "kh", "g", "gh"), "ṅ"), **dict.fromkeys(("c", "ch", "j", "jh"), "ñ"), **dict.fromkeys(("ṭ", "ṭh", "ḍ", "ḍh"), "ṇ"),
         **dict.fromkeys(("t", "th", "d", "dh"), "n"), **dict.fromkeys(("p", "ph", "b", "bh"), "m")}


def letters(word: str) -> list[list]:
    """[sound, kind]: C a consonant, V a vowel, A the inherent a, N a nasal sign."""
    word, out, i = unicodedata.normalize("NFD", word), [], 0
    while i < len(word):
        c = word[i]
        i += 1
        if c in CONSONANTS:
            sound = CONSONANTS[c]
            if word[i:i + 1] == "़":
                sound, i = DOTTED.get(c, sound), i + 1
            out.append([sound, "C"])
            if word[i:i + 1] == "्":
                i += 1
            elif word[i:i + 1] in SIGNS and i < len(word):
                out.append([SIGNS[word[i]], "V"])
                i += 1
            else:
                out.append(["a", "A"])
        elif c in VOWELS:
            out.append([VOWELS[c], "V"])
        elif c in "ंँ":
            out.append([c, "N"])
        elif c == "ः":
            out.append(["ḥ", "C"])
        elif c == "ऽ":
            out.append(["'", "X"])
        else:
            out.append([c, "X"])
    return out


WEAK = {"y", "r", "v", "l", "n", "m", "ñ"}


def roman(word: str, learned: bool = False) -> str:
    """One word without a hyphen. In words of Sanskrit McGregor keeps an inner a as ă: uttejănā, but bhejnā."""
    s = letters(word)
    # 1. nasal signs: a nasal consonant before a stop, a nasal vowel elsewhere
    for k, (sound, kind) in enumerate(s):
        if kind == "N":
            after = s[k + 1][0] if k + 1 < len(s) else ""
            # above the line there is no room for the sign of a nasal vowel, and the book prints the other one: धींगा dhīṁgā
            vowel = sound == "ँ" or after in ("", "e") or not learned and s[k - 1][0] in ("ī", "e", "ai", "o", "au")
            s[k] = ["ṁ", "M"] if vowel else [NASAL[after], "C"] if after in NASAL else ["ṃ", "M"]
    vowels = [k for k, x in enumerate(s) if x[1] in "VA"]
    # 2. the last a
    if len(vowels) > 1 and s[-1][1] == "A":
        cluster = [x[0] for x in s[:-1]][-2:] if len(s) > 2 and s[-3][1] == "C" else []
        weak = cluster and s[-2][0] in WEAK and cluster[0] != cluster[1] and not (cluster[0] == "r" and s[-2][0] in ("m", "n"))
        weak = weak and (learned or s[-2][0] not in ("r", "l", "m")) or s[-2][0] == "y" and s[-3][0] in ("i", "ī")
        s[-1][0] = "ă" if weak else ""
    # 3. from the end: V C a C V loses the a
    for k in range(len(s) - 2, 1, -1):
        if s[k][1] != "A" or not s[k][0]:
            continue
        before, after = s[k - 1], s[k + 1]
        if before[1] != "C" or after[1] != "C":
            continue
        two = s[k - 2]                                         # what stands before the consonant
        follows = s[k + 2] if k + 2 < len(s) else None
        if two[1] in "VAM" and two[0] not in ("", "ă") and follows and follows[1] in "VA" and follows[0] not in ("", "ă"):
            s[k][0] = "ă" if learned else ""
    # 4. two vowels, not one: kamaümr
    for x, y in zip(s, s[1:]):
        if x[0] == "a" and y[1] == "V" and y[0] in ("i", "u"):
            y[0] = {"i": "ï", "u": "ü"}[y[0]]
    return unicodedata.normalize("NFC", "".join(x[0] for x in s))
