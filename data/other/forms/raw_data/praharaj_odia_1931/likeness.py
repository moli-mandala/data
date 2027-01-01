"""Are two forms spellings of one word? A distance that counts sounds which Odia spelling and speech exchange as nearly equal."""

from __future__ import annotations

import functools
import re
import unicodedata

TOKEN = re.compile(r"(?:kh|gh|ch|jh|ṭh|ḍh|ṛh|th|dh|ph|bh|ai|au|r̥|[^\W\d_])\u0303?")
VOWELS = {"a": "a", "ā": "a", "i": "i", "ī": "i", "ï": "i", "u": "u", "ū": "u", "ü": "u", "e": "e", "o": "o", "ai": "e", "au": "o", "r̥": "r"}
CLASS = {}                                                         # consonants that differ by voice or breath, or in one place
for group in ("k kh g gh", "c ch j jh y", "ṭ ṭh ḍ ḍh ṛ ṛh", "t th d dh", "p ph b bh w m", "ṅ ñ ṇ n m ṁ", "l ḷ n r ṛ ḍ", "ś ṣ s ch h", "r r̥ ṛ", "h ḥ"):
    for letter in group.split():
        CLASS.setdefault(letter, set()).update(group.split())
SAME = {frozenset(p.split()) for p in ("ā a", "i ī", "i ï", "ī ï", "u ū", "u ü", "ū ü", "ś ṣ", "ś s", "ṣ s", "ṇ n", "ṅ n", "ñ n", "ṁ n", "ṁ m", "ṁ ṅ", "ṁ ñ", "ṁ ṇ", "ṅ ñ", "ṅ ṇ", "ñ ṇ",
                                       "l ḷ", "ṛ ḍ", "ṛh ḍh", "b w", "j y", "ai e", "au o", "r̥ r", "ṛ r")}


def sounds(form: str) -> list[str]:
    text = unicodedata.normalize("NFC", re.sub(r"[\s\-'’(),.]+", "", form.lower()))
    text = unicodedata.normalize("NFD", text)
    for mark, letter in (("a\u0304", "ā"), ("i\u0304", "ī"), ("u\u0304", "ū"), ("i\u0308", "ï"), ("u\u0308", "ü"), ("t\u0323", "ṭ"), ("d\u0323", "ḍ"), ("n\u0323", "ṇ"), ("l\u0323", "ḷ"), ("s\u0323", "ṣ"),
                         ("s\u0301", "ś"), ("n\u0307", "ṅ"), ("m\u0307", "ṁ"), ("h\u0323", "ḥ"), ("r\u0323", "ṛ"), ("n\u0303", "ñ")):
        text = text.replace(mark, letter)
    return TOKEN.findall(text)


@functools.cache
def change(one: str, other: str) -> float:
    a, b = one.rstrip("\u0303"), other.rstrip("\u0303")
    if a == b:
        return 0.1
    if frozenset((a, b)) in SAME:
        return 0.2
    if a in VOWELS and b in VOWELS:
        return 0.4
    if a in CLASS and b in CLASS[a]:
        return 0.4
    return 1.2 if (a in VOWELS) != (b in VOWELS) else 1.0


def loss(sound: str, before: str, after: str) -> float:
    """A sound that only one of the two has."""
    a = sound.rstrip("\u0303")
    if a in VOWELS:
        return 0.3 if a == "a" else 0.5
    if sound[0] == before[:1] or sound[0] == after[:1]:            # a doubled consonant
        return 0.2
    if a in "ṅñṇnmṁ":
        return 0.4 if after and after not in VOWELS else 0.9
    return 0.5 if a in ("h", "ḥ", "y", "w", "r") else 1.0


def distance(one: list[str], other: list[str]) -> float:
    row = [0.0]
    for j, y in enumerate(other):
        row.append(row[-1] + loss(y, other[j - 1] if j else "", other[j + 1] if j + 1 < len(other) else ""))
    for i, x in enumerate(one):
        cost = loss(x, one[i - 1] if i else "", one[i + 1] if i + 1 < len(one) else "")
        new = [row[0] + cost]
        for j, y in enumerate(other):
            step = row[j] + (0 if x == y else change(x, y))
            new.append(min(step, row[j + 1] + cost, new[j] + loss(y, other[j - 1] if j else "", other[j + 1] if j + 1 < len(other) else "")))
        row = new
    return row[-1]


def unlike(one: str, other: str) -> float:
    """0 for the same form, about 1 for words that share nothing; short words must agree more closely."""
    a, b = sounds(one), sounds(other)
    if not a or not b:
        return 9.0
    return distance(a, b) / (0.5 * (len(a) + len(b)))


OPTIONAL = {"h", "ḥ", "y", "w"}


def frame(form: str) -> list[str]:
    """The consonants, without h and glides, doubled letters and nasals before a consonant."""
    all_ = sounds(form)
    out = []
    for i, sound in enumerate(all_):
        letter = sound.rstrip("\u0303")
        after = all_[i + 1].rstrip("\u0303") if i + 1 < len(all_) else ""
        if letter in VOWELS or letter in OPTIONAL or (letter in "ṅñṇnmṁ" and after and after not in VOWELS) or (after and sound[0] == after[0]):
            continue
        out.append(letter)
    return out


def limit(one: str, other: str) -> float:
    """How unlike two forms may be: more if their consonants are the same, less if one has a consonant more."""
    a, b = frame(one), frame(other)
    if len(a) != len(b):
        return 0.1
    if all(x == y or frozenset((x, y)) in SAME for x, y in zip(a, b)):
        return 0.3
    if all(x == y or frozenset((x, y)) in SAME or y in CLASS.get(x, ()) for x, y in zip(a, b)):
        return 0.2
    return 0.1


def spellings(one: str, other: str) -> bool:
    """True if the two are the same word, spelled or spoken a little differently. Phrases are compared word by word."""
    a, b = re.split(r"[\s-]+", one.strip()), re.split(r"[\s-]+", other.strip())
    if len(a) == len(b):
        return all(unlike(x, y) <= limit(x, y) for x, y in zip(a, b))
    return unlike(one, other) <= 0.1
