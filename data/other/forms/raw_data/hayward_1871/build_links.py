#!/usr/bin/env python3
"""Lead Hayward's Shina, Khowar, Wakhi and Shughni words to their origins.

``links.tsv`` has one line for each word with an origin outside its own list and is the place to correct one.
``Word`` is the word's ``ID`` in ``words.tsv``.  ``Kind`` is ``reflex`` of an entry of Turner's or of an old Iranian
form, ``borrowed`` from a word of another language, ``variant`` for the same word in a newer dictionary of the
language, ``derived`` for a word formed from the target, or ``component`` for a compound, whose parts stand in their
order with " + " between them.  ``Target`` is an address in Jambu, or the key of a word that no release had when the
line was written: one of Steingass's Persian dictionary, of Biddulph's lists of 1880 or of this table.

The words of the two Burushaski columns are in ``../burushaski_links_2026/``, whose script writes into the same file.

    python3 data/other/forms/raw_data/hayward_1871/build_links.py [--install]

The script stops when a word no longer has the form and meaning that the table gives, and names the targets that have
changed.  With ``--install`` it writes ``data/other/forms/etymologies/20270102-hayward-dardistan.csv``, where links that
come from elsewhere stay.  Offline; nothing here touches ``cldf/``.
"""

from __future__ import annotations

import csv
import sys
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT)]

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import read_assignments, write_file  # noqa: E402
from import_source import BOOK, CLAUDE, STEM, key  # noqa: E402

SIDECAR = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
# The Source of the links that ../burushaski_links_2026/build_links.py writes begins with this.
BURUSHASKI = "jambu2026burushaski-words"
# The source files behind the keys, by the first part of a key.
FILES = {"steingass1892": "20270101-steingass-persian", "biddulph1880": "20270101-biddulph-hindukush", BOOK: STEM}
FIELDS = ["List", "Word", "Form", "Gloss", "Kind", "Target", "Target_Language", "Target_Form", "Target_Gloss", "Status",
          "Source", "Note"]
KINDS = {"reflex", "borrowed", "variant", "derived", "component"}


def read_table() -> list[dict[str, str]]:
    with (HERE / "links.tsv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"links.tsv: unexpected columns {reader.fieldnames}")
        return list(reader)


@lru_cache(maxsize=1)
def registry() -> dict[str, dict[str, str]]:
    """The permanent addresses of the words that a release has."""
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as stream:
        return {line["Form_ID"]: line for line in csv.DictReader(stream) if line["Status"] == "active"}


@lru_cache(maxsize=1)
def records() -> dict[str, tuple[str, str, str]]:
    """The records of foreign words that no source of their own brings: language, form, meaning."""
    found = {}
    for path in sorted((ROOT / "data/other/params").glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            found |= {line[0]: (line[1], line[2], line[3]) for line in csv.reader(stream)}
    return found


@lru_cache(maxsize=None)
def words(book: str) -> dict[str, tuple[str, str, str, str, bool]]:
    """The words of a book by their keys: address, language, form, meaning, and whether their own list explains them."""
    known = {line["Source_Key"]: line["Form_ID"] for line in registry().values() if line["Source"].startswith(book)}
    with (ROOT / f"data/other/forms/{FILES[book]}.csv").open(encoding="utf-8", newline="") as stream:
        # A word that no release has yet: the address that the build will give the row.
        return {line[10]: (known.get(line[10]) or mint_id(fingerprint({}, line[10]), f"{FILES[book]}-{number}", set()),
                           line[0], line[2], line[3], bool(line[11] or line[13]))
                for number, line in enumerate(csv.reader(stream))}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def target_of(name: str) -> tuple[str, tuple[str, str, str] | None]:
    """The address of a target, and its language, form and meaning.  Turner's entries are not compared."""
    book = name.split(":", 1)[0]
    if book in FILES:
        address, *word, _ = words(book)[name]
        return address, tuple(word)
    if found := registry().get(name):
        return name, (found["Language_ID"], nfc(found["Original"]), found["Gloss"])
    return name, records().get(name)  # etymology_assignments.py check reports an address that Jambu does not have


def changed(line: dict[str, str]) -> bool:
    """Whether a target has another form or meaning by now than the table says."""
    now = [target_of(name)[1] for name in line["Target"].split(" + ")]
    if None in now:
        return False
    return (" + ".join(nfc(one[1]) for one in now), " + ".join(one[2] for one in now)) != (line["Target_Form"], line["Target_Gloss"])


def assignments() -> list[dict[str, str]]:
    result, seen = [], set()
    for line in read_table():
        name = key(line["List"], line["Word"])
        address, language, form, gloss, explained = words(BOOK)[name]
        targets, sources = line["Target"].split(" + "), line["Source"].split(" + ")
        if (form, gloss) != (line["Form"], line["Gloss"]):
            raise ValueError(f"links.tsv: {name} is {form} ‘{gloss}’ in words.tsv")
        if name in seen or explained or language == "Bur":
            raise ValueError(f"links.tsv: {name} stands twice, belongs to another word of its list, or is Burushaski")
        if line["Kind"] not in KINDS or (line["Kind"] == "component") != (len(targets) > 1) or len(sources) != len(targets):
            raise ValueError(f"links.tsv: {name}: {line['Kind']} of {targets}")
        if line["Status"] != ("uncertain" if line["Note"] else "accepted"):
            raise ValueError(f"links.tsv: {name}: a doubt needs its reason, and only a doubt has one")
        seen.add(name)
        result.extend({"Form_ID": address, "Etymon_ID": target_of(target)[0], "Kind": line["Kind"], "Rank": "1",
                       "Status": line["Status"], "Source": source, "Notes": line["Note"],
                       "Pos": str(place) if len(targets) > 1 else ""}
                      for place, (target, source) in enumerate(zip(targets, sources, strict=True), 1))
    return result


def main() -> None:
    own = assignments()
    print(len({line["Form_ID"] for line in own}), "words", dict(Counter((line["Kind"], line["Status"]) for line in own)))
    for line in read_table():
        if changed(line):
            print(f"changed since: {line['List']} {line['Word']} leads to {line['Target']} {line['Target_Form']} ‘{line['Target_Gloss']}’")
    if "--install" in sys.argv[1:]:
        mine, ours = {line["Form_ID"] for line in own}, {address for address, *_ in words(BOOK).values()}
        others = [line for line in read_assignments([SIDECAR]) if line["Form_ID"] in ours - mine
                  and (line["Source"].startswith(BURUSHASKI) or not line["Source"].endswith(CLAUDE))]
        write_file(SIDECAR, [*own, *others])


if __name__ == "__main__":
    main()
