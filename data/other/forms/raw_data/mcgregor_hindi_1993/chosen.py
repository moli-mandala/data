"""The origins that were decided word by word: ``bases.csv`` (Hindi) and ``etyma.csv`` (Turner's entries)."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

Spot = tuple[int, str]                                # page and number of an article


@dataclass
class Chosen:
    """What an article's word comes from, where a rule cannot tell."""
    bases: dict[Spot, list[str]] = field(default_factory=dict)             # the keys of the Hindi words that it is formed from; none if they are no headwords
    variants: dict[Spot, str] = field(default_factory=dict)                # the key of the word that it is another form of
    etyma: dict[Spot, str] = field(default_factory=dict)                   # the number of Turner's entry; "" where the headword only sounds alike


def read(bases: Path, etyma: Path) -> Chosen:
    out = Chosen()
    with bases.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            spot, named = (int(row["Page"]), row["Entry"]), row["Bases"]
            if named.startswith("="):
                out.variants[spot] = named[1:]
            else:
                out.bases[spot] = named.split("+") if named else []
    with etyma.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            out.etyma[int(row["Page"]), row["Entry"]] = row["Turner"]
    return out
