"""Is a word inherited from its old word, or a learned loan from Sanskrit?  Judged by its sounds alone.

Inherited words have lost or changed the single consonants between vowels, the aspirates and most groups of consonants.
Words taken from Sanskrit later keep them: Hindi nagar 'town' beside the inherited nayar, both nágara."""
from __future__ import annotations

import functools
import re
from typing import NamedTuple

from .sounds import ASPIRATED, VOWELS, letters, single

# What it costs in the alignment that one letter of sounds.py stands for another.
COST = {
    .1: "Nn yi", .15: "jy Nm", .2: "ye", .3: "rl rḍ rD lḍ lD bu bo bU bO",
    .35: "kK gG cC jJ ṭT ḍD tθ dδ pP bB tṭ θT dḍ δD", .4: "mb sh sK", .45: "kg KG cj ṭḍ TD td θδ pb PB mn sC KC",
    .5: "nl Kh Gh Ch Jh Th Dh θh δh Ph Bh", .55: "sc", .6: "kC ji", .7: "dj",
}
SWAP = {frozenset(pair): cost for cost, pairs in COST.items() for pair in pairs.split()}
LOSS = {"a": .12, "N": .12, "y": .25, "h": .45, "r": .55, "b": .55, "n": .6, "s": .8, **{v: .3 for v in "AiIuUeEoO"}}
# The letters under which a kept consonant can appear: with or without voice.
KEPT = {"k": "kg", "g": "gk", "c": "cj", "j": "jc", "t": "td", "d": "dt", "p": "pb", "K": "KG", "G": "GK", "θ": "θδ",
        "δ": "δθ", "P": "PB", "B": "BP", "ṭ": "ṭ"}
PALATAL = {"t": "cC", "d": "jJ", "θ": "cC", "δ": "J"}


class Judgement(NamedTuple):
    kind: str  # 'borrowed', 'inherited', 'mixed' if signs of both are there, 'open' if none is
    signs: tuple[str, ...]


def swap(a: str, b: str) -> float:
    if a == b:
        return 0
    if (a in VOWELS) != (b in VOWELS):
        return SWAP.get(frozenset(a + b), 1) + .6
    if a in VOWELS:
        pair = {a.lower(), b.lower()}
        return .08 if len(pair) == 1 else .25 if "a" in pair or pair in ({"i", "e"}, {"u", "o"}) else .4
    return SWAP.get(frozenset(a + b), 1)


def align(old: str, new: str) -> dict[int, int]:
    """Which letter of the old word became which letter of the new one: {place in old: place in new}."""
    cost = [[0.0] * (len(new) + 1) for _ in range(len(old) + 1)]
    step = [["new"] * (len(new) + 1) for _ in range(len(old) + 1)]
    for i in range(len(old) + 1):
        for j in range(len(new) + 1):
            if i or j:
                ways = []
                if i and j:
                    ways.append((cost[i - 1][j - 1] + swap(old[i - 1], new[j - 1]), 0, "both"))
                if i:
                    ways.append((cost[i - 1][j] + LOSS.get(old[i - 1], 1), 1, "old"))
                if j:
                    ways.append((cost[i][j - 1] + LOSS.get(new[j - 1], 1), 2, "new"))
                cost[i][j], _, step[i][j] = min(ways)
    pairs = {}
    i, j = len(old), len(new)
    while i or j:
        way = step[i][j]
        i -= way != "new"
        j -= way != "old"
        if way == "both":
            pairs[i] = j
    return pairs


@functools.lru_cache(maxsize=100_000)
def judge(headword: str, form: str, verb: bool = False) -> Judgement:
    old, new = letters(headword.split(",")[0].rstrip("-")), single(letters(form))
    if verb:
        old = re.sub("(?:aya|ya|a|A|O|o)?(?:ti|te|tE)$", "", old) or old
    partner = align(old, new)
    kept: list[str] = []
    changed: list[str] = []
    for i, sound in enumerate(old):
        following = old[i + 1:i + 2]
        if sound in VOWELS or sound == "N" or not following:
            continue
        now = new[partner[i]] if i in partner else ""
        if following in VOWELS:
            if i and old[i - 1] in VOWELS:
                between_vowels(sound, now, kept, changed)
        elif following not in {"N", sound, ASPIRATED.get(sound)} and not (following == "h" and sound in "lmn"):
            second = new[partner[i + 1]] if i + 1 in partner else ""
            apart = partner[i + 1] - partner[i] if now and second else 0
            group(sound, following, now, second, apart, kept, changed)
    kind = "mixed" if kept and changed else "borrowed" if kept else "inherited" if changed else "open"
    return Judgement(kind, tuple(kept + changed))


def between_vowels(sound: str, now: str, kept: list[str], changed: list[str]) -> None:
    if sound in "kgcjtd":
        if now and now in KEPT[sound]:
            kept.append(f"{sound} between vowels" if now == sound else f"{sound} as {now}")
        elif not now or now in "yhb" or now in VOWELS:
            changed.append(f"{sound} lost")
    elif sound == "p":
        if now == "p":
            kept.append("p between vowels")
        elif not now or now == "b" or now in VOWELS:
            changed.append("p weakened")
    elif sound in "KGθδB":
        if now and now in KEPT[sound]:
            kept.append(f"{sound} between vowels")
        elif now == "h":
            changed.append(f"{sound} to h")
    elif sound == "ṭ":
        if now == "ṭ":
            kept.append("ṭ between vowels")
        elif now == "ḍ":
            changed.append("ṭ to ṛ")
    elif sound == "s" and now == "K":
        kept.append("ṣ as kh")


def group(first: str, second: str, now: str, then: str, apart: int, kept: list[str], changed: list[str]) -> None:
    """Two different consonants side by side in the old word."""
    def same(old: str, new: str) -> bool:
        return bool(new) and (old == new or new in KEPT.get(old, old) or old in "yj" and new in "yj"
                              or old in "lr" and new in "lrḍ")

    if first == "k" and second == "s":
        if now == "k" and then == "s":
            kept.append("kṣ unchanged")
    elif second == "y" and first in PALATAL and now and now in KEPT[first] and not same(second, then):
        kept.append(f"{first}y as {now}")
    elif second == "y" and first in PALATAL and (now and now in PALATAL[first] or then and then in PALATAL[first]):
        changed.append(f"{first}y to a palatal")
    elif second == "s" and then == "K" or first == "s" and now == "K":
        kept.append("ṣ as kh")
    elif same(first, now) and same(second, then) and apart:
        kept.append(f"group {first}{second}" + (" split by a vowel" if apart > 1 else ""))
    elif bool(now) != bool(then):
        changed.append(f"{first}{second} simplified")
