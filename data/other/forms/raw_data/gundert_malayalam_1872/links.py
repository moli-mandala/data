"""The origin of each word in Jambu: an entry of DEDR, DBIA or Turner, or the word of this dictionary that it is made from.

links.csv holds the decisions, one line for every origin; the origin of the first meaning comes first. README.md says
how they were found. A word that is not listed keeps what the book says: its loan label and the word that it is made from.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterator, NamedTuple

FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
KEY = "gundert1872:"
SET = re.compile(r"(?:dbia|da)\d")                                      # words that DBIA and DEDR's appendix collect as loans
DRAVIDIAN = re.compile(r"d\d")
UNDECIDED = {"dbia80", "dbia141", "dbia181", "dbia196", "dbia332", "dbia336", "da32", "da33"}      # … where data/dravidian-loan-sets.csv leaves open who borrowed


class Line(NamedTuple):
    """``origin`` is d1159, dbia15, da42, 13574-2, 4832:Hindi (Turner's entry, borrowed through Hindi), loan-dbia-38, p620:e2
    (a word of this dictionary) or loan:Persian (a loan whose source has no entry in Jambu)."""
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
    def donor(self) -> str:
        """The tag for the language that Malayalam borrowed the word from."""
        if self.origin.startswith("loan:"):
            return self.origin
        if DRAVIDIAN.match(self.origin) or self.origin.startswith("p") or self.origin in UNDECIDED:
            return ""
        return "loan:" + ("Indo-Aryan" if SET.match(self.origin) else self.origin.partition(":")[2] or "Sanskrit")

    def compared(self) -> str:
        """What was compared, for a line of the sidecar."""
        if DRAVIDIAN.match(self.origin) or SET.match(self.origin):
            book = "DBIA" if self.origin.startswith("dbia") else "DEDR"
            return f"{book} has {self.evidence} here" if self.evidence else ""
        language = "Indo-Aryan" if self.evidence.startswith("*") else "Sanskrit"
        through = self.origin.partition(":")[2]
        return f"{language} {self.evidence}" + (f", through {through}" if through else "")


class Links:
    def __init__(self, folder: Path):
        self.lines: dict[str, list[Line]] = defaultdict(list)
        with (folder / "links.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                self.lines[KEY + row["key"]].append(Line(**row))

    def tags(self, key: str, like: str, said: list[str]) -> list[str]:
        """The loan tags of a row. ``said`` are those that follow from the book, ``like`` is the row whose origin it shares.

        They are dropped where the first meaning proved to be Dravidian, and added where the book does not say that a word is a loan.
        """
        lines = self.lines.get(key) or self.lines.get(like) or []
        if not lines or lines[0].origin.startswith("p"):
            return said
        if DRAVIDIAN.match(lines[0].origin):
            return []
        donors = [line.donor for line in lines if line.donor]
        return said or ["loanword", *dict.fromkeys(donors)] * bool(donors)

    def attach(self, forms: list[dict[str, str]]) -> None:
        """Write the links into the rows. A row with several origins or an uncertain one gets them in the sidecar."""
        rows = {row["Entry_Key"]: row for row in forms}
        for key, lines in self.lines.items():
            row = rows.get(key)
            if not row or row["Variant_Of_Key"] or any(line.form != row["Form"] for line in lines):
                raise ValueError(f"links.csv: {key} is {row and (row['Form'], row['Variant_Of_Key'])}, not {lines[0].form}")
            made = [KEY + line.origin for line in lines if line.origin.startswith("p")]
            entries = [line for line in lines if line.entry]
            if made and entries:
                raise ValueError(f"links.csv: {key} has an entry and is made from another word")
            if made or entries:
                row["Derivation_Parent_Keys"] = "|".join(made)
            if entries and not self.in_sidecar(lines):
                column, value = ("Parameter_ID", "{}") if lines[0].entry.startswith("d") else ("Borrowed_From_Key", "id:{}")
                row[column] = value.format(lines[0].entry)

    @staticmethod
    def in_sidecar(lines: list[Line]) -> bool:
        return any(line.entry for line in lines) and (len(lines) > 1 or bool(lines[0].status))

    def sidecar(self, forms: list[dict[str, str]], stem: str, repository: Path) -> list[dict[str, str]]:
        """The links that the table of words cannot express."""
        chosen = {key: [line for line in lines if line.entry] for key, lines in self.lines.items() if self.in_sidecar(lines)}
        ids = permanent_ids(forms, set(chosen), stem, repository)
        sets = {row["Legacy_ID"]: row["Form_ID"] for row in read(repository / "cldf/form-id-aliases.csv") if SET.match(row["Legacy_ID"])}
        pages = {row[1]: row[7] for row in csv.reader((repository / "data/dbia/forms.csv").open(encoding="utf-8", newline=""))}
        out = []
        for key, lines in chosen.items():
            for rank, line in enumerate(lines, 1):
                dravidian = line.entry.startswith("d")
                printed = pages[line.entry] if line.entry.startswith("dbia") else (
                    f"dedr[{'appendix ' * line.entry.startswith('da')}entry {line.entry.lstrip('da')}]" if dravidian else f"CDIAL[{line.entry}]")
                out.append(dict(zip(FIELDS, (
                    ids[key], sets[line.entry] if SET.match(line.entry) else line.entry, "reflex" if dravidian else "borrowed", str(rank),
                    line.status or "accepted", printed, line.compared(), ""))))
        return out


def read(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def permanent_ids(forms: list[dict[str, str]], wanted: set[str], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give.

    A build derives a new ID from the Entry_Key and the row's place in the file, if the row has no ``Parameter_ID``.
    """
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in read(repository / "data/form-identities.csv")
             if row["Source_Key"] in wanted and row["Status"] == "active"}
    for index, row in enumerate(forms):
        key = row["Entry_Key"]
        if key in wanted and key not in known:
            known[key] = mint_id(fingerprint({}, key), f"{stem}-{index}", set())
    return known
