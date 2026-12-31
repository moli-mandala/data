"""Headwords: look up the ones named in cross-references, and complete alternates printed in part."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

SUPERSCRIPT = "¹²³⁴⁵"


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


# ---------------------------------------------------------------- alternates printed in part

LETTER = re.compile("a(?:\u0303)?[iu](?!\u0308)(?:\u0303)?|[^\u0300-\u036f][\u0300-\u036f]*")
LIKE = [set(group) for group in ("aeiouyr", "vbw", "nm", "gkn", "td", "rl", "pb", "cjs")]       # letters that alternate


def _letters(word: str) -> list[str]:
    return [nfc(c) for c in LETTER.findall(nfd(word))]


def _base(letter: str) -> str:
    return "".join(c for c in nfd(letter) if not unicodedata.combining(c))


def _change(one: str, other: str) -> float:
    if one == other:
        return 0
    a, b = _base(one), _base(other)
    if a == b:
        return 0.2
    if one[0] in "aeiou" and other[0] in "aeiou":
        return 0.5
    return 0.6 if any(a[0] in group and b[0] in group for group in LIKE) else 1.6


def _distance(printed: list[str], piece: list[str]) -> float:
    """How far ``piece`` is from the letters it would replace; dropping letters is cheaper than adding them."""
    def add(letter: str) -> float:
        return 0.4 if letter == "h" else 1.1 if letter[0] in "aeiou" else 1.3

    row = [sum(map(add, piece[:j])) for j in range(len(piece) + 1)]
    for i, a in enumerate(printed, 1):
        above, row = row, [float(i)]
        for j, b in enumerate(piece, 1):
            row.append(min(above[j - 1] + _change(a, b), above[j] + (0.4 if a == "h" else 1), row[-1] + add(b)))
    return row[-1]


def complete(head: str, printed: str) -> str:
    """The whole word behind an alternate of which the book prints only the end or the beginning.

    ``adhikāri, l. -ī`` → adhikārī; ``avanati or aba-`` → abanati; ``cahal-mahal or -pahal`` → cahal-pahal.
    """
    ending, beginning = printed.startswith("-"), printed.endswith("-")
    if ending == beginning or (ending and head.startswith("-")) or (beginning and head.endswith("-")):
        return printed                                        # a whole word, or an affix like its headword
    piece, word = _letters(printed.strip("- ")), _letters(head)
    hyphens = [i for i, letter in enumerate(word) if letter in "- "]
    options = []
    for cut in range(len(word) + 1):
        replaced = word[cut:] if ending else word[:cut]
        cost = _distance(replaced, piece)
        if cut in ([h + 1 for h in hyphens] if ending else hyphens):
            cost -= min(2, len(piece) / 2)                    # a whole member of a compound
        options.append((round(cost, 2), len(replaced), cut))
    cut = min(options)[2]
    return nfc("".join(word[:cut] + piece if ending else piece + word[cut:]))


# ---------------------------------------------------------------- headwords named in the book

def _marks(form: str) -> str:
    """ä for ā, and the tilde and the macron of one vowel in either order."""
    form = nfd(form.replace("ä", "ā"))
    return nfc(re.sub("([aeiou])\u0304\u0303", "\\1\u0303\u0304", form))


def _nasal(form: str) -> str:
    return re.sub("ñ", "", _marks(form)).replace("ṅ", "n").replace("ṇ", "n")


def _joined(form: str) -> str:
    return re.sub(r"[\s-]", "", _marks(form))


class Headwords:
    """Articles by headword, with a ladder of spellings for references that are not exact."""

    LADDER = (("as printed", nfc), ("other diacritics", _marks), ("ñ or other nasal", _nasal), ("hyphen or space", _joined))

    def __init__(self, articles: list, alternates: list[tuple[str, object]] = ()):
        self.index = [defaultdict(list) for _ in self.LADDER]
        for article in articles:
            for table, (_, key) in zip(self.index, self.LADDER):
                table[key(article.head)].append(article)
        self.others = defaultdict(list)                   # spellings printed beside another headword
        for form, article in alternates:
            self.others[_marks(form)].append(article)

    def find(self, form: str, number: str = "", but=None) -> tuple[str, list]:
        """How ``form`` was found, and the articles with that headword (and homonym number, if given)."""
        form = form.strip().strip("*")
        for table, (how, key) in zip(self.index, self.LADDER):
            found = [a for a in table.get(key(form), ()) if a is not but]
            if found:
                numbered = [a for a in found if number and number in a.record["homonyms"]]
                return how, numbered or found
        found = [a for a in dict.fromkeys(self.others.get(_marks(form), ())) if a is not but]
        return ("beside another headword", found) if found else ("", [])
