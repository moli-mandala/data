"""How alike two words are in sound, and whether two English meanings have a word in common."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

# ---------------------------------------------------------------- the sound of words in roman letters

SOUNDS = (("kṣ", "kh"), ("ś", "s"), ("ṣ", "s"), ("ṇ", "n"), ("ñ", "n"), ("ṅ", "n"), ("ṁ", "n"), ("ḥ", ""), ("ṛ", "r"), ("r̥", "ri"), ("v", "b"))
ALIKE = (("g", "k"), ("j", "c"), ("d", "t"), ("b", "p"), ("l", "r"), ("m", "n"))


@lru_cache(None)
def sound(word: str) -> str:
    """A word without the letters that sound alike in Bengali: ś ṣ s, ṇ n, long and short vowels, nasal vowels."""
    word = "".join(c for c in unicodedata.normalize("NFD", word) if c not in "\u0303\u0304- ")
    word = unicodedata.normalize("NFC", word).lower()
    for old, new in SOUNDS:
        word = word.replace(old, new)
    return word


def ratio(one: str, other: str) -> float:
    return SequenceMatcher(None, one, other).ratio()


def likeness(one: str, other: str) -> float:
    return ratio(sound(one), sound(other))


def consonants(sounds: str) -> str:
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]", "", sounds).replace("y", ""))


def alike(one: str, other: str) -> bool:
    """Two spellings or forms of one word, against two words that only begin alike (bhujpāś, bhujbandhan)."""
    a, b = sound(one), sound(other)
    if a == b:
        return True
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    rest_a, rest_b = a[n:], b[n:]
    frame_a, frame_b = consonants(rest_a), consonants(rest_b)
    if n and max(len(frame_a), len(frame_b)) <= 1:
        return True
    if not n and consonants(a) != consonants(b):
        return ratio(a, b) >= 0.6 and ratio(consonants(a), consonants(b)) >= 0.6
    return bool(rest_a and rest_b) and (ratio(rest_a, rest_b) + ratio(frame_a, frame_b)) / 2 >= 0.6


@lru_cache(None)
def frames(word: str) -> frozenset[str]:
    """The consonants without what changes between two spellings: aspiration, voice, the kind of nasal, l and r. ch may be s."""
    word = word.lower().replace("ṅg", "ṅ").replace("ṭ", "t").replace("ḍ", "d").replace("mb", "m")
    out = set()
    for ch in "sc":
        text = sound(re.sub("c+h", ch, word)).replace("h", "")
        for old, new in ALIKE:
            text = text.replace(old, new)
        text = re.sub(r"([^aeiou])\1+", r"\1", text.replace("y", ""))              # a doubled consonant is one, but "anan" is not "an"
        out.add(re.sub("[aeiou]", "", text))
    return frozenset(out)


def vowels(word: str) -> str:
    return re.sub("[^aeiou]", "", sound(word).replace("ai", "e").replace("au", "o"))


def distance(one: str, other: str) -> int:
    """The number of letters to change, add or take away."""
    row = list(range(len(other) + 1))
    for i, x in enumerate(one, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(other, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


@lru_cache(None)
def respelled(one: str, other: str) -> bool:
    """Two spellings of one word: the same consonants, and about the same vowels."""
    if sound(one) == sound(other) or re.sub("no$", "", sound(one)) == re.sub("no$", "", sound(other)):     # a verb in -ā and in -āno
        return True
    return bool(frames(one) & frames(other)) and distance(vowels(one), vowels(other)) <= 2


# ---------------------------------------------------------------- the words of English meanings

WEAK = set(                                                                        # words that do not tell two meanings apart
    "a an and any are as at be been being but by etc for from had has have having he her him his in into is it its kind like made make not "
    "of off on one or out over own partic particular person phr place put sbdy sbd small smb some sort sp species still sth such than that "
    "the their them then thing to up upon used very was when where which while who with without word would".split()
)
UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
         "nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBERS = {word: str(n) for n, word in enumerate(UNITS) if n > 1} | {
    ten + unit: str(20 + 10 * t + u) for t, ten in enumerate(TENS) for u, unit in enumerate(("", *UNITS[1:10]))}


@lru_cache(None)
def content(meaning: str) -> tuple[frozenset[str], frozenset[str]]:
    """The words of a meaning cut back to a stem: those that say something, and all of them."""
    meaning = re.sub(r"<[^>]+>|&\w+;", " ", meaning)
    meaning = "".join(c for c in unicodedata.normalize("NFD", meaning.casefold()) if not unicodedata.combining(c))
    strong, every = set(), set()
    joined = [a + b for a, b in re.findall(r"([a-z]+)[- ](?=([a-z]+))", meaning)]                   # axle-tree, axletree
    for word in re.findall(r"[a-z]+|\d+", meaning) + [w for w in joined if w in NUMBERS or len(w) > 7]:
        word = NUMBERS.get(word, word)
        forms = {word}
        for ending in ("ing", "ed", "es", "s", "er", "ly", "y", "e"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                forms.add(word[:-len(ending)])
        every |= forms
        if word not in WEAK and (len(word) > 2 or word.isdigit() or word in ("ox", "go", "do", "ax")):
            strong |= forms
    return frozenset(strong), frozenset(every)


def shares(one: str, other: str, least: int = 1) -> bool:
    """Whether two meanings have a word in common (or ``least`` words), or a word and its derivative (repent, repentance)."""
    (strong, every), (strong2, every2) = content(one), content(other)
    if not (strong and strong2):
        return bool(every & every2)
    derived = any(a.startswith(b) or b.startswith(a) for a in strong - strong2 for b in strong2 - strong if min(len(a), len(b)) > 4)
    return len(strong & strong2) + derived >= least
