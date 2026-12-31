"""The texts that an article cites for its word, for the dating of words by their texts (attestations.py).

works.txt holds the book's printed lists of cited works (vol. 1, pp. lxix-xcvi; Supplement, pp. ix-xiv), one
work a line: signs separated by "/" | Tamil title | author. more-signs.txt has other spellings of the signs,
and misprints. commentaries.txt says which citations mean a commentary on a work or a modern editor's note:
"சிலப். 5, 32, உரை." is the commentary, some 700 years younger than the poem.
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
_JOINERS = re.compile("[\u200b-\u200d\u2060\ufeff]")


def _lines(name: str) -> list[str]:
    return [line for line in (HERE / name).read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]


def letters(text: str) -> str:
    """A sign without points, spaces and hyphens, ஶ்ரீ and ஸ்ரீ alike."""
    return re.sub(r"[\s.,;:\-–]+", "", _JOINERS.sub("", text).replace("\u0bb6\u0bcd\u0bb0\u0bc0", "\u0bb8\u0bcd\u0bb0\u0bc0"))


def _works() -> dict[str, str]:
    """Every spelling of a sign → the sign as the book's list gives it first."""
    known: dict[str, str] = {}
    for line in _lines("works.txt"):
        signs = [sign.strip() for sign in line.split("|")[0].split("/")]
        for sign in signs:
            known.setdefault(letters(sign), signs[0])
    for line in _lines("more-signs.txt"):
        other, sign = line.split("|")
        known.setdefault(letters(other), known[letters(sign)])
    return known


def _commentaries() -> list[tuple[list[str], re.Pattern[str], str]]:
    rules = []
    for line in _lines("commentaries.txt"):
        works, words, sign = (field.strip() for field in line.split(" | "))
        words = "|".join(word.strip() for word in words.split(", "))
        rules.append(([work.strip() for work in works.split(", ")], re.compile(rf"(?<!\S)(?:{words})"), sign))
    return rules


WORKS, COMMENTARIES = _works(), _commentaries()


def cite(citation: str) -> tuple[str | None, str]:
    """The sign of the text in which a cited word stands, and the place: பெருங். உஞ்சைக். 53 → (பெருங்., உஞ்சைக். 53)"""
    parts = [part for part in re.split(r"(?<=[.,;:])\s*|\s+", _JOINERS.sub("", citation).strip()) if part]
    for end in range(len(parts), 0, -1):
        if work := WORKS.get(letters("".join(parts[:end]))):
            place = " ".join(parts[end:])
            words = " ".join(filter(None, re.split(r"[\s.,;:()]+", place)))
            for works, pattern, sign in COMMENTARIES:
                if any(name in ("*", work) or name[-1] == "*" and work.startswith(name[:-1]) for name in works) and pattern.search(words):
                    return sign.replace("{}", work), place
            return work, place
    return None, citation.strip()


def brackets(text: str) -> list[tuple[int, str]]:
    """(position, contents) of the brackets in a marked text, the outer ones first."""
    text = re.sub("[‹›_^]", "", text)
    opened, out = [], []
    for i, letter in enumerate(text):
        if letter == "(":
            opened.append(i)
        elif letter == ")" and opened:
            start = opened.pop()
            out.append((start, text[start + 1:i]))
    return sorted(out)


def cited(text: str) -> list[tuple[str, str]]:
    """(sign, place) of every text that is cited in a marked text, each with the first place given for it."""
    out: dict[str, str] = {}
    done = -1
    for start, inside in brackets(text):
        if start < done:  # inside a bracket that has been read
            continue
        for citation in inside.split(";"):
            sign, place = cite(citation)
            if sign:
                out.setdefault(sign, place)
                done = start + len(inside)
    return list(out.items())
