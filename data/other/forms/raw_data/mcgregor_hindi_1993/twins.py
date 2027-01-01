"""The same word in two places: a compound that is a headword too, or a phrase that stands under both of its words."""
from __future__ import annotations

import re

STOP = set("""a an the of or and to in on for as with by at from be is are was will do one one's etc see headword especially usually masculine feminine plural particular kind having
being that which who whose into out up used not it's (literally)""".split())
ENDS = re.compile(r"(?:ing|ed|es|s|ly|er|or)$")
ENOUGH = .6


def words(gloss: str) -> set[str]:
    bare = re.sub(r"\([^()]*\)", " ", gloss)
    text = bare if len(bare.strip(" ,;.")) > 3 else gloss
    return {ENDS.sub("", w) for w in re.findall(r"[a-z]+(?:'[a-z]+)?", text.casefold()) if w not in STOP}


def alike(one: str, two: str) -> bool:
    """Do the shorter meaning's words stand in the longer one?"""
    a, b = words(one), words(two)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= ENOUGH


def more(gloss: str, other: str) -> str:
    """The first meaning, and those of the second that have no word in common with it."""
    if not gloss:
        return other
    known, parts, last = words(gloss), [], 0
    for part in re.split(r"; (?![^()]*\))", re.sub(r"^\(\d+\) |(?<=; )\(\d+\) ", "", other)):
        if words(part) and not words(part) & known:
            parts.append(part)
    if not parts:
        return gloss
    numbers = [int(n) for n in re.findall(r"(?:^|[;:] )\((\d+)\) ", gloss)]
    return f"{gloss}; ({max(numbers) + 1}) {'; '.join(parts)}" if numbers else f"{gloss}; {'; '.join(parts)}"
