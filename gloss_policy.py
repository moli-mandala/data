"""What the site shows as the meaning of a word, from the meaning that its source row keeps.

The source files stay as their importers write them. ``assign_form_ids`` calls ``public_gloss``
beside ``form_note_policy``, once all identities are settled, so nothing here can change an ID.

Every meaning gets its joined letters apart (``ﬁre``), a sense that it repeats word for word is
said once, quotation marks around the whole of it and commas or semicolons with nothing on one side
go, and ``N. of`` is written out. The files of the
Munda Lexical Archive cite words in typing code; see ``munda_archive_notes``.
"""

from __future__ import annotations

import re

from form_note_policy import citation_keys, munda_archive_style
from munda_archive_notes import public_meaning

LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl"})
QUOTED = re.compile(r"“([^“”]+)”|‘([^‘]+)’|\"([^\"]+)\"|'([^']+)'")
NAME_OF = re.compile(r"\bN\. of\b")
NUMBERED = re.compile(r"(?:^|[\s(])\(?[1-9][0-9]?[.)]\s")
_MARK = r"(?:(?<!&lt)(?<!&gt)(?<!&amp);|,)"  # not the end of an entity


def senses(gloss: str) -> list[str]:
    """The parts of a meaning between semicolons, without cutting inside brackets or an entity."""
    parts, depth, start = [], 0, 0
    for place, char in enumerate(gloss):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == ";" and not depth and not re.search(r"&\w{2,6};$", gloss[start:place + 1]):
            parts.append(gloss[start:place].strip())
            start = place + 1
    return [*parts, gloss[start:].strip()]


def say_once(gloss: str) -> str:
    """``cow; cow`` is ``cow``. Numbered senses keep their numbers, so they stay as printed."""
    parts = senses(gloss)
    if len(parts) < 2 or NUMBERED.search(gloss):
        return gloss
    kept = {}
    for part in filter(None, parts):
        kept.setdefault(re.sub(r"[\s.]+", " ", part.casefold()).strip(), part)
    return gloss if len(kept) == len(parts) else "; ".join(kept.values())


def without_stray_marks(gloss: str) -> str:
    """``before,`` is ``before`` and ``1) recorder;; 2) typewriter`` ``1) recorder; 2) typewriter``."""
    gloss = re.sub(rf"{_MARK}(?:\s*{_MARK})+", lambda marks: ";" if ";" in marks[0] else ",", gloss)
    return re.sub(rf"^(?:[\s:]|{_MARK})+|(?:[\s:]|{_MARK})+$", "", gloss)


def unquoted(gloss: str) -> str:
    """``“width”`` is ``width``; marks around a part of the meaning stay."""
    whole = QUOTED.fullmatch(gloss)
    return next(filter(None, whole.groups())) if whole else gloss


def public_gloss(gloss: str, source: str) -> str:
    if not gloss:
        return gloss
    if style := munda_archive_style(citation_keys(source)):
        gloss = public_meaning(gloss, ho=style == "ho")
    gloss = unquoted(without_stray_marks(gloss.translate(LIGATURES)))
    return say_once(NAME_OF.sub("name of", gloss))
