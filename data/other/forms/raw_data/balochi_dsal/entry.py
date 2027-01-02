"""What the four readers hand over: one entry of a book, before it becomes rows."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Phrase:
    form: str
    gloss: str
    remarks: list[str] = field(default_factory=list)
    also: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)


@dataclass
class Entry:
    book: str
    page: str
    number: int                      # of the entry on the page
    text: str                        # as it stands on the page
    form: str = ""
    also: list[str] = field(default_factory=list)
    native: str = ""
    also_native: list[str] = field(default_factory=list)             # the native spelling of each form of `also`, where the book gives them
    classes: list[str] = field(default_factory=list)
    stems: list[str] = field(default_factory=list)
    inflected: list[tuple[str, str]] = field(default_factory=list)   # (imperative | future | …, form)
    gloss: str = ""
    remarks: list[str] = field(default_factory=list)
    origin: list[tuple[str, str]] = field(default_factory=list)
    see: str = ""
    see_under: bool = False
    only_in_phrase: bool = False
    phrases: list[Phrase] = field(default_factory=list)
    place: str = ""                  # page.number in DSAL's text
    scan: bool = False               # read from the page image, because DSAL's text lacks it
    group: list[str] = field(default_factory=list)   # the words that share one explanation in print
    forms_of_one: bool = False       # they are forms of one word
