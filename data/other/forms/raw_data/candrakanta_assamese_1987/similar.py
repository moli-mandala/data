"""Tell whether two words that the book gives as one are spellings of one word (হাৱৰ, হাওৰ) or two words of one meaning."""

from __future__ import annotations

import re

VOWELS = "aāiueo"
NEAR = {frozenset(pair): cost for cost, pairs in {
    0.3: "pb td ṭḍ kg sj tṭ dḍ ḍr", 0.5: "rl nl nr ḍl bm nm", 0.6: "sh sk"}.items() for pair in pairs.split()}


def sounds(form: str) -> str:
    """A transliteration without the differences that Assamese does not make, nor nasal vowels and aspiration."""
    form = form.replace("r̥", "ri").replace("\u0303", "").replace("ã", "a").replace("ĩ", "i").replace("ũ", "u").replace("ẽ", "e").replace("õ", "o")
    form = form.replace("ā̃", "ā")
    form = re.sub("ṃ(?=[pbmv])", "m", re.sub("(?<=[aāiueoīū])ñ(?=[aāiueoīū])", "y", form.replace("ṅg", "ṅ")))
    form = re.sub("(?<![^ -])y|(?<=r)yy?|yy", "j", form)
    for a, b in (("ch", "s"), ("c", "s"), ("ś", "s"), ("ṣ", "s"), ("ñ", "n"), ("ṅ", "n"), ("ṇ", "n"), ("ṃ", "n"), ("ḥ", ""), ("v", "b"), ("ẏ", "y"),
                 ("ī", "i"), ("ū", "u"), ("ṛ", "r"), ("ai", "oi"), ("au", "ou"), ("'", "")):
        form = form.replace(a, b)
    form = re.sub("(?<=[kgjtdṭḍpb])h", "", form)
    return re.sub(r"(.)\1+", r"\1", form)


def _loose(letter: str, before: str, after: str) -> float:
    """What it costs to leave a sound out."""
    if letter in VOWELS:
        return 0.5 if before and after else 0.7
    if letter == "n" and after and after not in VOWELS:
        return 0.3
    if letter in "ybh" and (not after or after in VOWELS) and (not before or before in VOWELS):
        return 0.5
    return 1.0


def distance(one: str, other: str) -> tuple[float, int]:
    """``(cost, number of consonants that nothing on the other side answers)``"""
    a, b = sounds(one), sounds(other)
    row = [(0.0, 0)]
    drop = lambda word, i: _loose(word[i], word[i - 1] if i else "", word[i + 1] if i + 1 < len(word) else "")
    for j in range(len(b)):
        cost = drop(b, j)
        row.append((row[-1][0] + cost, row[-1][1] + (cost == 1)))
    for i, x in enumerate(a):
        last, row = row, [(row[0][0] + drop(a, i), row[0][1] + (drop(a, i) == 1))]
        for j, y in enumerate(b):
            if x == y:
                swap = 0.0
            elif x in VOWELS and y in VOWELS:
                swap = 0.4
            elif x in VOWELS or y in VOWELS:
                swap = 0.6 if {x, y} & set("yb") else 9.0
            else:
                swap = NEAR.get(frozenset((x, y)), 1.0)
            up, left = drop(a, i), drop(b, j)
            row.append(min((last[j][0] + swap, last[j][1] + (swap == 1) * 2), (last[j + 1][0] + up, last[j + 1][1] + (up == 1)),
                           (row[j][0] + left, row[j][1] + (left == 1))))
    return row[-1]


def alike(one: str, other: str) -> bool:
    """Compound words must agree in each of their parts, unless they hardly differ at all."""
    first, second = (re.split("[ -]+", word.strip("- ")) for word in (one, other))
    cost, lost = distance("".join(first), "".join(second))
    size = max(len(sounds("".join(first))), len(sounds("".join(second))), 1)
    if len(first) == len(second) > 1 and (lost or cost / size > 0.12):
        return all(alike(a, b) for a, b in zip(first, second))
    return cost / size <= (0.3 if size > 4 else 0.25) and lost <= (size > 4)
