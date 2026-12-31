"""Find the lists of borrowed words in CDIAL, such as ``H. makkhan m. (→ N. makkhan)``.

After an arrow Turner names the words that other languages took from the form before it. The list
stands in parentheses after that form (often behind its gender), without parentheses in the text,
or in the note of the headword. ``take_lists`` moves every list out of a text and leaves one
private-use character there. The paragraph's own words are then read as if the list were not
printed, and the word whose note keeps the character is the lender.

``loan-lists.csv`` gives the reading of the places that no rule can read.
"""

import csv
import re
from pathlib import Path
from typing import NamedTuple

from abbrevs import abbrevs

READINGS = Path(__file__).with_name("loan-lists.csv")

_LABEL = r"(?<!\w)[OM]?(?:" + "|".join(sorted(map(re.escape, abbrevs), key=len, reverse=True)) + r")\."
# ``→ Par.``, ``→ Dard.: Dm.`` and ``→ or poss. ← Par.``
_ARROW = re.compile(r"→\s*(?:\w+\.:\s*)?(or poss\. ←\s*)?(?=" + _LABEL + ")")
_DOUBT = re.compile(r"(?:\b(?:prob|perh|poss)\.|(?<![^(—])\?)\s*$", re.IGNORECASE)
# contrastive prose ends a list: its examples are no loans
_CONTRAST = re.compile(r"[:;,]\s*(?:but|though|while)\b.*")
_LABEL_LAST = re.compile(_LABEL + r"\s*$")
# a reconstruction, which is no word of its own (``MIA. *ubanimandrā- → Psht. blandrə``)
_RECONSTRUCTION = re.compile(
    r"(?:(" + _LABEL + r")|—|<br/>|^)\s*(?:<i>\*[^<]*</i>-?[,\s]*)+(?:'[^']*'\s*)?$"
)
# where a list without parentheses ends: ``;``, a closing bracket, a new sentence or paragraph
_LIST_END = re.compile(
    r"(?<!&lt)(?<!&gt)(?<!&amp);|[)\]]|[.,:?]\s+—|\.?\s*(?:<br/?>|</div>|$)"
    r"|(?<=[^A-Z])\.\s+(?!" + _LABEL + r")(?=[A-Z—√†]|<smallcaps>|<b>)"
)
_FIRST_MARK = 0xF0000
MARKS = re.compile("[\U000F0000-\U000FFFFD]")


class LoanList(NamedTuple):
    printed: str  # as the lender's note shows it
    words: str
    doubtful: bool  # ``(prob. → …)``
    language: str  # of the reconstruction that lends the words; empty if the word before them does


def readings():
    table = {}
    with READINGS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            table.setdefault(row["Entry_ID"], []).append((row["Printed"], row["Read_As"]))
    return table


def corrected(entry, corrections):
    """The entry with its readings; ``↛`` in a reading stands for an arrow that names no loan."""
    for printed, read_as in corrections:
        if entry.count(printed) != 1:
            raise ValueError(f"loan-lists.csv: {printed!r} stands {entry.count(printed)} times in its entry")
        entry = entry.replace(printed, read_as)
    return entry


def _pairs(text):
    """Where every pair of brackets opens and closes; a bracket without its partner is left out."""
    found, open_ones = [], []
    for position, character in enumerate(text):
        if character in "([":
            open_ones.append(position)
        elif character in ")]" and open_ones:
            found.append((open_ones.pop(), position))
    return found


def _brackets(text, position):
    """The innermost pair of brackets around a position, or None."""
    return max(((opening, closing) for opening, closing in _pairs(text) if opening < position < closing), default=None)


def _blank_brackets(text):
    """The text with every bracketed group overwritten, position for position."""
    for opening, closing in _pairs(text):
        text = text[:opening] + "_" * (closing + 1 - opening) + text[closing + 1:]
    return text


def _list_end(text, start):
    """Where the list that starts here without parentheses ends."""
    return start + _LIST_END.search(_blank_brackets(text[start:])).start()


def _mark_place(before):
    """Where the lender's note will keep the mark: before the full stop of ``makkhan m. (→ …)``."""
    plain = _blank_brackets(before)
    if _LABEL_LAST.search(plain) or plain.endswith("_"):
        return len(before), ""
    trail = max(plain.rfind(end) + len(end) for end in ("</i>", "</b>", "'"))
    stop = plain.find(".", trail)
    if stop < 0 or "—" in plain[trail:] or "<br" in plain[trail:]:
        return len(before), ""
    return stop, "; "


def take_lists(text, lists):
    """Append the loan lists of a text to ``lists`` and return the text with a mark for each."""
    position = 0
    while arrow := _ARROW.search(text, position):
        group = _brackets(text, arrow.start())
        if group and text[group[0]] == "(":
            start, end = group[0], group[1] + 1
            words = text[arrow.end():group[1]]
            printed = text[start:end]
        else:
            doubt = _DOUBT.search(text, 0, arrow.start())
            start = doubt.start() if doubt else arrow.start()
            end = _list_end(text, arrow.end())
            words = text[arrow.end():end]
            printed = f"({text[start:end].strip()})"
        if "<i>" not in words:  # it names a language only
            position = arrow.end()
            continue
        before = text[:start]
        enclosing = _brackets(text, start)
        plain = re.sub(r"_+\s*", "", _blank_brackets(before[enclosing[0] + 1 if enclosing else 0:])).rstrip()
        reconstruction = _RECONSTRUCTION.search(plain)
        lists.append(LoanList(
            printed=printed.replace("↛", "→"),
            words=_CONTRAST.sub("", words),
            doubtful=bool(arrow[1] or _DOUBT.search(text, start, arrow.start())),
            language=(reconstruction[1] or "Indo-Aryan").rstrip(".") if reconstruction else "",
        ))
        place, joint = (len(before), "") if enclosing else _mark_place(before)
        text = before[:place] + joint + chr(_FIRST_MARK + len(lists) - 1) + before[place:] + text[end:]
    return text.replace("↛", "→")


def marked_list(mark, lists):
    return lists[ord(mark) - _FIRST_MARK]


def restore(text, lists):
    """Put the printed lists back in place of their marks."""
    return MARKS.sub(lambda mark: restore(marked_list(mark.group(), lists).printed, lists), text)
