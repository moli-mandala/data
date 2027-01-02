"""The origin of each word in Jambu: an entry of DEDR, DBIA or Turner, one of Jambu's own cognate sets, or the word of this
dictionary that it is made from.

links.csv holds the decisions, one line for every origin; the origin of the first meaning comes first. README.md says
how they were found. A word that is not listed keeps what the book says: its loan label and the word that it is made from.
The entries of other books are not Gundert's: they stand in the sidecar, which names the entry and who found it.

donors.csv has the loans whose source is no entry of Turner's: the Persian, Portuguese or English word that they come from,
a row of another dictionary or a record of data/other/params. A compound that was borrowed whole (paujdār 'general', Persian
faujdār) has its source there too, in place of the word that it seems to be made from. These links stand in the row, and so do
those to base words; the column Link_Source names who made them, unless the book itself does.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import Iterator, NamedTuple

FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
KEY = "gundert1872:"
FOUND_BY = "claude-opus-5-6"                                            # the key in cldf/sources.bib
SET = re.compile(r"(?:dbia|da)\d")                                      # words that DBIA and DEDR's appendix collect as loans
DRAVIDIAN = re.compile(r"d\d")
OWN = re.compile(r"j\d")                                                # Jambu's own cognate sets
UNDECIDED = {"dbia80", "dbia141", "dbia181", "dbia196", "dbia332", "dbia336", "da32", "da33"}      # … where data/dravidian-loan-sets.csv leaves open who borrowed


@cache
def families() -> dict[str, str]:
    """The family of each of Jambu's own cognate sets: j40 is Indo-Aryan."""
    folder = Path(__file__).resolve().parents[5] / "data/cognate-sets"
    return {row["ID"]: row["Language_ID"] for path in sorted(folder.glob("2*.csv")) if not path.name.endswith("-words.csv") for row in read(path)}


class Line(NamedTuple):
    """``origin`` is d1159, dbia15, da42, 13574-2, 4832:Hindi (Turner's entry, borrowed through Hindi), loan-dbia-38, j40 (one of
    Jambu's own sets), p620:e2 (a word of this dictionary) or loan:Persian (only the language, which the book does not name)."""
    key: str
    form: str
    origin: str
    basis: str
    evidence: str
    status: str

    @property
    def entry(self) -> str:
        return "" if self.origin.startswith(("p", "loan:")) else self.origin.partition(":")[0]

    @property
    def dravidian(self) -> bool:
        """Whether the entry holds the word's own family, and not the words from which it was borrowed."""
        return bool(DRAVIDIAN.match(self.origin) or OWN.match(self.origin) and families()[self.origin] == "PDr")

    @property
    def donor(self) -> str:
        """The tag for the language that Malayalam borrowed the word from."""
        if self.origin.startswith("loan:"):
            return self.origin
        if self.dravidian or self.origin.startswith("p") or self.origin in UNDECIDED:
            return ""
        return "loan:" + ("Indo-Aryan" if SET.match(self.origin) or OWN.match(self.origin) else self.origin.partition(":")[2] or "Sanskrit")

    def compared(self) -> str:
        """What was compared, for a line of the sidecar."""
        if DRAVIDIAN.match(self.origin) or SET.match(self.origin) or OWN.match(self.origin):
            book = "DBIA" if self.origin.startswith("dbia") else "Jambu's own set" if OWN.match(self.origin) else "DEDR"
            return f"{book} has {self.evidence} here" if self.evidence else ""
        language = "Indo-Aryan" if self.evidence.startswith("*") else "Sanskrit"
        through = self.origin.partition(":")[2]
        return f"{language} {self.evidence}" + (f", through {through}" if through else "")


class Donor(NamedTuple):
    """The foreign word that a loan comes from. ``source`` is its Entry_Key in another source file (platts1884:p0763:e006) or a
    record of data/other/params (id:loan-malayalam-pt-colher), ``word`` the same in writing. ``named`` is "book" where Gundert
    names this very word himself and "Claude" where the choice is Claude's; ``cited`` is the work that has the word."""
    key: str
    form: str
    source: str
    word: str
    named: str
    cited: str
    note: str

    @property
    def maker(self) -> str:
        """What the column Link_Source says: nothing of a link that the book states, else the work that has the word and Claude."""
        return "" if self.named == "book" else ";".join(filter(None, [self.cited, FOUND_BY]))


class Links:
    def __init__(self, folder: Path):
        self.lines: dict[str, list[Line]] = defaultdict(list)
        with (folder / "links.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                self.lines[KEY + row["key"]].append(Line(**row))
        with (folder / "donors.csv").open(encoding="utf-8", newline="") as handle:
            self.donors = {KEY + row["key"]: Donor(**row) for row in csv.DictReader(handle)}

    def tags(self, key: str, like: str, said: list[str]) -> list[str]:
        """The loan tags of a row. ``said`` are those that follow from the book, ``like`` is the row whose origin it shares.

        They are dropped where the first meaning proved to be Dravidian, and added where the book does not say that a word is a loan.
        A line with only a language goes before the book, which names another one for the second meaning: വികാരി 'changing; a parson'.
        """
        lines = self.lines.get(key) or self.lines.get(like) or []
        if not lines or lines[0].origin.startswith("p"):
            return said
        if lines[0].dravidian:
            return []
        if said and (not lines[0].origin.startswith("loan:") or lines[0].origin in said):
            return said
        donors = [line.donor for line in lines if line.donor]
        return ["loanword", *dict.fromkeys(donors)] * bool(donors)

    def attach(self, forms: list[dict[str, str]]) -> None:
        """Write into the rows which words of this dictionary they are made from, and which foreign words they come from."""
        rows = {row["Entry_Key"]: row for row in forms}
        for key, lines in self.lines.items():
            row = rows.get(key)
            if not row or row["Variant_Of_Key"] or any(line.form != row["Form"] for line in lines):
                raise ValueError(f"links.csv: {key} is {row and (row['Form'], row['Variant_Of_Key'])}, not {lines[0].form}")
            made = [KEY + line.origin for line in lines if line.origin.startswith("p")]
            if made and self.entries(key):
                raise ValueError(f"links.csv: {key} has an entry and is made from another word")
            if made or self.entries(key):
                row["Derivation_Parent_Keys"] = "|".join(made)
        for key, donor in self.donors.items():
            row = rows.get(key)
            if not row or row["Form"] != donor.form or row["Variant_Of_Key"] or any(not line.origin.startswith("loan:") for line in self.lines.get(key, ())):
                raise ValueError(f"donors.csv: {key} is {row and row['Form']}, not {donor.form}, or has another link")
            row["Borrowed_From_Key"], row["Derivation_Parent_Keys"], row["Link_Source"] = donor.source, "", donor.maker
            row["Notes"] = "; ".join(filter(None, (row["Notes"], donor.note)))

    def entries(self, key: str) -> list[Line]:
        """The entries of other books to which a row belongs."""
        return [line for line in self.lines.get(key, ()) if line.entry]

    def divided(self, key: str) -> bool:
        """Whether a row has several origins, or an uncertain one."""
        return len(self.lines[key]) > 1 or bool(self.lines[key][0].status)

    def sidecar(self, ids: dict[str, str], repository: Path) -> list[dict[str, str]]:
        """The links to entries of other books. A row with several origins or an uncertain one also says what was compared.

        ``ids`` are the permanent IDs of all rows.
        """
        chosen = {key: found for key in self.lines if (found := self.entries(key))}
        addresses = {row["Legacy_ID"]: row["Form_ID"] for row in read(repository / "cldf/form-id-aliases.csv")
                     if SET.match(row["Legacy_ID"]) or row["Legacy_ID"].startswith("loan-")}
        pages = {}                                                      # of DBIA's sets, and of the lending words that only DBIA and DEDR name
        for name, number, page in (("data/dbia/forms.csv", 1, 7), ("data/other/params/20261231-dravidian-loan-donors.csv", 0, 4)):
            with (repository / name).open(encoding="utf-8", newline="") as handle:
                pages |= {row[number]: row[page] for row in csv.reader(handle)}
        out = []
        for key, lines in chosen.items():
            for rank, line in enumerate(lines, 1):
                printed = pages.get(line.entry) or (f"dedr[{'appendix ' * line.entry.startswith('da')}entry {line.entry.lstrip('da')}]" if line.entry.startswith("d")
                                                    else "" if OWN.match(line.entry) else f"CDIAL[{line.entry.partition('-')[0]}]")
                out.append(dict(zip(FIELDS, (
                    ids[key], addresses.get(line.entry, line.entry), "reflex" if line.dravidian or SET.match(line.entry) else "borrowed", str(rank),
                    line.status or "accepted", ";".join(filter(None, (printed, FOUND_BY))), line.compared() if self.divided(key) else "", ""))))
        return out


def read(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def permanent_ids(forms: list[dict[str, str]], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give.

    A build derives a new ID from the Entry_Key and the row's place in the file, if the row has no ``Parameter_ID``.
    """
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in read(repository / "data/form-identities.csv")
             if row["Source_Key"].startswith(KEY) and row["Status"] == "active"}
    return {key: known.get(key) or mint_id(fingerprint({}, key), f"{stem}-{index}", set())
            for index, key in enumerate(row["Entry_Key"] for row in forms)}
