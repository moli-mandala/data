#!/usr/bin/env python3
"""Lead Persian and Arabic loanwords to the words of Steingass's Persian dictionary, and its Arabic words to Arabic.

``links.tsv`` has one line for each word whose origin was worked out; README.md says how that was done.

``File``, ``Word``     the source file, and the word's key in it, the name of a record of ``data/other/params/``, or
                       the permanent address of a word whose source gives no keys
``Form``               the word as its file writes it
``Kind``               ``borrowed``: taken from that word or formed from it in the borrowing language;
                       ``component``: a compound or phrase of several words, in order; ``variant``: the same Persian
                       or Arabic word in an older source; ``derived``: formed from it in Persian;
                       ``none``: the dictionary calls the word Persian or Arabic, but it is not
``From``, ``From_Form``  the word that it comes from, or several joined by `` + ``
``Source``             who says so; ``own`` stands for the word's own citation in its file
``Note``               what the sound or the dictionary does not say

    python3 data/other/forms/raw_data/persian_arabic_loans_2027/build_links.py [--install]

The script stops when a word is missing from its file or no longer has the form that the table gives; only a word
named by its permanent address can be respelled.  With ``--install`` it writes the links into
``data/other/forms/etymologies/``: a word with a link here has its origin from this table alone, and the rows of other
words stay.  Offline; nothing here touches ``cldf/``.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from functools import lru_cache
from itertools import takewhile
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import VERSION, read_assignments, sidecar_for_source, write_file  # noqa: E402
from source_files import legacy_prefix_files  # noqa: E402

FORMS, RECORDS = ROOT / "data/other/forms", ROOT / "data/other/params"


class Word(NamedTuple):
    address: str
    form: str
    citation: str


@lru_cache(maxsize=1)
def table() -> list[dict[str, str]]:
    with (HERE / "links.tsv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE))


@lru_cache(maxsize=1)
def prefixes() -> dict[str, str]:
    return {Path(file).stem: prefix for prefix, file in legacy_prefix_files(ROOT).items()}


def new_address(stem: str, number: int, key: str) -> str:
    """The address that the build will give to a word that no release has yet."""
    return mint_id(fingerprint({}, key), f"{prefixes().get(stem, stem)}-{number}", set())


@lru_cache(maxsize=1)
def words() -> dict[str, Word]:
    """The words that the table names."""
    files = {line["File"] for line in table()}
    names = {name for line in table() for name in (line["Word"], *line["From"].split(" + "))}
    known, result = {}, {}
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as stream:
        lines = csv.reader(stream)
        fields = itemgetter(*map(next(lines).index, ("Status", "Form_ID", "Source_Key", "Legacy_ID", "Original", "Source")))
        for status, address, key, older, form, citation in map(fields, lines):
            if status != "active":
                continue
            if address in names:
                result[address] = Word(address, form, citation)
            for name in (key, older):
                if name in names:
                    known[name] = address
    for stem in sorted(files):
        if (path := RECORDS / f"{stem}.csv").exists():
            with path.open(encoding="utf-8", newline="") as stream:
                result |= {row[0]: Word(known.get(row[0], row[0]), row[2], row[4]) for row in csv.reader(stream)
                           if row[0] in names}
            continue
        with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
            for number, row in enumerate(csv.reader(stream)):
                if row[10] in names:
                    result[row[10]] = Word(known.get(row[10]) or new_address(stem, number, row[10]), row[2], row[7])
    return result


def links() -> dict[str, list[dict[str, str]]]:
    """The rows for the etymology files, by source file."""
    known, result, seen = words(), {}, set()
    for line in table():
        name, targets = line["Word"], [known.get(key) for key in line["From"].split(" + ") if key]
        if name not in known or None in targets or name in seen:
            raise ValueError(f"links.tsv: {name} or a word that it comes from is missing, or it stands twice")
        seen.add(name)
        word, forms = known[name], " + ".join(target.form for target in targets)
        # A permanent address stays with its word. The registry has all spellings of such a word, which a build can change.
        if forms != line["From_Form"] or word.form != line["Form"] and name != word.address:
            raise ValueError(f"links.tsv: {name} is {word.form}, and {line['From']} is {forms}")
        if {"none": not targets, "component": len(targets) > 1}.get(line["Kind"], len(targets) == 1) is False:
            raise ValueError(f"links.tsv: {name}: {len(targets)} words do not fit {line['Kind']}")
        source = ";".join(word.citation if part == "own" else part for part in line["Source"].split(";"))
        result.setdefault(line["File"], []).extend(
            {"Form_ID": word.address, "Etymon_ID": target.address, "Kind": line["Kind"], "Rank": "1",
             "Status": "accepted", "Source": source, "Notes": line["Note"],
             "Pos": str(place) if line["Kind"] == "component" else ""}
            for place, target in enumerate(targets, 1)
        )
    return result


def new_addresses(stem: str) -> set[str]:
    """Every address of a source file, if its words still have the address that their place gives them."""
    if not (path := FORMS / f"{stem}.csv").exists():
        return set()
    with path.open(encoding="utf-8", newline="") as stream:
        new = {row[10]: new_address(stem, number, row[10]) for number, row in enumerate(csv.reader(stream))}
    fits = all(words()[line["Word"]].address == new.get(line["Word"]) for line in table() if line["File"] == stem)
    return set(new.values()) if fits else set()


def install(stem: str, own: list[dict[str, str]]) -> None:
    """Put the rows into the etymology file of a source, in place of those that the same words had."""
    path = sidecar_for_source(stem)
    mine, sources, new = {row["Form_ID"] for row in own}, {row["Source"] for row in own}, new_addresses(stem)

    def old(row: dict[str, str]) -> bool:
        # When rows of a file that no release has yet move, its words get other addresses.
        gone = new and row["Source"] in sources and row["Form_ID"] not in new
        return row["Form_ID"] in mine or bool(gone)

    present = read_assignments([path])
    others = [row for row in present if not old(row)]
    # An importer writes its own links first and keeps those that were added later below them. Two pull requests that add
    # rows at the end of the same file conflict, so these go above the last ten that name a version of Claude, and stay
    # where they are as long as all rows below them name one.
    later = len(list(takewhile(lambda row: VERSION.search(row["Source"]), reversed(others))))
    place = next((number for number, row in enumerate(present) if old(row)), 0)
    if place < len(others) - later:
        place = len(others) - min(later, 10)
    for row in present:
        if old(row) and dict(row) not in own:
            print("replaced:", dict(row))
    write_file(path, [*others[:place], *own, *others[place:]])


def main() -> None:
    for stem, own in links().items():
        print(stem, dict(Counter(row["Kind"] for row in own)))
        if own and "--install" in sys.argv[1:]:
            install(stem, own)


if __name__ == "__main__":
    main()
