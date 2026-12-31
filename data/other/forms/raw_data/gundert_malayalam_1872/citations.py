"""The texts that Gundert cites, and for which word he cites them.

``citations.csv`` has a line for each word (row) and each place in a text that stands behind it. A reference
belongs to the word printed before it: to the word of the paragraph with its examples, to another spelling if
it stands straight behind that (``⟨X⟩ & ⟨Y⟩ V1. to rub``), or to a word that is explained in passing.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterator
from pathlib import Path

import parse
from book import Word
from malayalam import LETTER

FIELDS = ["Entry_Key", "Siglum", "Locator"]
NOT_MALAYALAM = {"Plin.", "Ptol.", "Winsl."}                             # cited for Latin, Greek and Tamil words
M = r"\u0300-\u036f"
CHUNK = re.compile(r"⟨([^⟩]*)⟩|⟦[^⟧]*⟧")
NUMBER = re.compile(r"(?:^|\s)\d\. ")
LABEL = re.compile(r"\b(?:and|also|fem|masc|neut|plur|hon|the|old|vulg|loc|obs|Interj)\b")
# numbers behind the full stop belong to the reference only where they are too high for a meaning: ``GP. 76.``
PAGED = {"GP.", "RC.", "MR.", "Nid."}
UNDIVIDED = {"KU.", "TR.", "V1.", "V2.", "a. med."}                      # a number behind these counts something: ``KU 390``, 400 less 10
# no references: the year after "A. D.", the story of PR. (Parašu Rāma), the Vezir Sv.
FALSE = (("A. ", "D."), ("the story of ", "PR."), ("Vezir ", "Swarg."))


def signs(folder: Path) -> tuple[re.Pattern[str], dict[str, str]]:
    """A pattern for the signs of works.csv in all their spellings, and the printed sign for each spelling."""
    spelled = {}
    with open(folder / "works.csv", encoding="utf-8", newline="") as stream:
        for line in csv.DictReader(stream):
            for name in [line["Siglum"].removesuffix("."), *filter(None, line["Spellings"].split("|"))]:
                if spelled.setdefault(name, line["Siglum"]) != line["Siglum"]:
                    raise ValueError(f"works.csv has two works with the sign {name}")
    names = "|".join(re.escape(name).replace(r"\ ", r"\s") for name in sorted(spelled, key=len, reverse=True))
    return re.compile(rf"(?<![\w.{M}])({names})(?![\w{M}]*[^\W\d]|[{M}])(\.?)(\s?\d+(?:\s?[,&]\s?\d+)*)?"), spelled


def squeeze(text: str) -> str:
    return re.sub(rf"[^{LETTER}]", "", text)


class Citations:
    def __init__(self, rows, folder: Path):
        self.rows, self.book = rows, rows.book
        self.pattern, self.spelled = signs(folder)
        self.lines: list[dict[str, str]] = []

    def key(self, word: Word | None) -> str:
        """The row of a word, or else that of the word above it."""
        while word:
            home = self.rows.home(word)
            if self.rows.made.get(home):
                return home.key
            word = word.up
        return ""

    def build(self) -> list[dict[str, str]]:
        passing: dict[tuple, list[Word]] = {}
        for word in self.book.words:
            if word.run:
                passing.setdefault((word.page, word.entry, word.paragraph), []).append(word)
        seen = set()
        for word in self.book.words:
            if not word.run:
                for line in self.paragraph(word, passing.get((word.page, word.entry, word.paragraph), [])):
                    if line not in seen:
                        seen.add(line)
                        self.lines.append(dict(zip(FIELDS, line)))
        return self.lines

    # ------------------------------------------------------------------ one paragraph

    def forms(self, word: Word) -> list[tuple[str, str]]:
        """The spellings of a word, each with its row."""
        out = [(squeeze(word.native), self.key(word))]
        for number, form in enumerate(word.forms[1:] + word.beside, 1):
            key = f"{word.key}:{'variant' if form.relation == 'variant' else 'also'}:{number}"
            out.append((squeeze(form.native), key if key in self.rows.made.get(word, ()) else self.key(word)))
        return out

    def paragraph(self, word: Word, passing: list[Word]) -> Iterator[tuple[str, str, str]]:
        """The references of a paragraph as (row, sign, locator)."""
        text = word.par.text
        blank = CHUNK.sub(lambda match: "·" * len(match[0]), text)
        chunks = [match for match in CHUNK.finditer(text) if match[1]]
        main, own = self.key(word), dict(reversed(self.forms(word)))
        runs = {place: other for other, place in self.places(text, chunks, passing).items()}
        owner, run, behind, left = main, None, 0, 0                      # the row, the word explained in passing, the end of another spelling
        for start, kind, value in sorted(self.events(text, blank, chunks), key=lambda event: event[0]):
            if kind == "sense":
                left -= 1                                                # a numbered meaning of the word explained in passing
                if left < 0:
                    owner, run, behind = main, None, 0
            elif kind == "word":
                printed, spelled = chunks[value][1], squeeze(chunks[value][1])
                if value in runs:
                    run, behind = runs[value], 0
                    owner = next((key for form, key in self.forms(run) if form == spelled), self.key(run))
                    left = len(NUMBER.findall(self.rows.glosses.meaning(run).gloss))
                elif own.get(spelled, main) != main:
                    owner, run, behind = own[spelled], None, chunks[value].end()
                elif not run or not self.stands_for(printed, run.native, word.native):
                    owner, run, behind, left = main, None, 0, 0
            else:
                if behind and re.search("[a-z]{3}", LABEL.sub("", blank[behind:int(start)])):
                    owner, behind = main, 0                              # behind the meaning, which belongs to all spellings
                if owner and value[0] not in NOT_MALAYALAM:
                    yield owner, *value

    def events(self, text: str, blank: str, chunks: list[re.Match[str]]) -> Iterator[tuple[float, str, object]]:
        """What stands in a paragraph: Malayalam words, numbers of meanings and references."""
        numbers = [start for start, _, _ in parse.cuts(text)]
        yield from ((match.start(), "word", index) for index, match in enumerate(chunks))
        yield from ((start, "sense", None) for start in numbers)
        for match in self.pattern.finditer(blank):
            sign, locator, end = self.spelled[re.sub(r"\s", " ", match[1])], (match[3] or "").strip(), match.end()
            if any(sign == name and blank[:match.start()].endswith(before) for before, name in FALSE):
                continue
            if match[2] and locator and (sign not in PAGED or not 9 < int(re.match(r"\d+", locator)[0]) < 500 or not re.match(r"\s*(?:[.),;]|$)", blank[end:])):
                locator, end = "", match.end(2)                          # ``KR. 4. to go``: the number of the next meaning
            if locator and (sign in UNDIVIDED or int(re.match(r"\d+", locator)[0]) > 299):
                locator = ""                                             # above 299: a page of this dictionary
            yield match.start(), "text", (sign, locator)
            both = re.match(r"\s?(?:&\s?)?2\b\.?(?!\d)", blank[end:]) if sign == "V1." else None
            if both and not any(end <= start < end + both.end() for start in numbers):
                yield match.start() + 0.5, "text", ("V2.", "")            # ``V1. 2.``: both Verapoly dictionaries

    def stands_for(self, printed: str, native: str, above: str) -> bool:
        """Whether an example has the word explained in passing and not that of the paragraph: ``⟨വിരിയിക്ക⟩ … ⟨താമര കളെ വി'ക്കുന്നു⟩``."""
        if squeeze(native) in squeeze(printed):
            return True
        for beginning, sign, ending in re.findall(rf"([{LETTER}]+)(['’‘.])([{LETTER}]*)", printed):
            if native.startswith(beginning) and (
                    not above.startswith(beginning) or sign != "." and ending and self.shared(ending, native) > self.shared(ending, above)):
                return True
        return False

    @staticmethod
    def shared(ending: str, native: str) -> int:
        """How much of an ending two words share, from its beginning on, wherever it stands."""
        return max((length for length in range(1, len(ending) + 1) if ending[:length] in native[1:]), default=0)

    @staticmethod
    def places(text: str, chunks: list, passing: list[Word]) -> dict[Word, int]:
        """The printed word behind each word that is explained in passing, also where a part of it is left out."""
        out, used = {}, set()
        for whole in (True, False):
            for word in passing:
                if word in out:
                    continue
                best = (0, 0)
                for index, chunk in enumerate(chunks):
                    if index in used:
                        continue
                    for part in re.split(r"[,;&=]", chunk[1]):
                        spelled = squeeze(part)
                        names = [squeeze(form.native) for form in word.forms]
                        if spelled and spelled in names:
                            best = max(best, (1000 - index, index))
                        elif not whole and len(spelled) > 1:
                            behind, before = text[chunk.end():chunk.end() + 4], text[max(0, chunk.start() - 4):chunk.start()]
                            if (re.search(r"[.'’]\s*$", part) or re.match(r"\s*[—–.]", behind)) and names[0].startswith(spelled) \
                                    or re.search(r"[—–]\s*$", before) and names[0].endswith(spelled.lstrip("ാിീുൂൃെേൈൊോൌ")):
                                best = max(best, (len(spelled), index))
                if best[0]:
                    out[word] = best[1]
                    if whole:
                        used.add(best[1])
        return out
