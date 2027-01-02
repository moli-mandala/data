#!/usr/bin/env python3
"""Lead the words of Biddulph's nine vocabularies to their origins.

``links.tsv`` has one line for each word with an origin outside its own list and is the place to correct one.
``Word`` is the word's ``ID`` in ``words.tsv``.  ``Kind`` is ``reflex`` of an entry of Turner's or of an old Iranian or
Nuristani form, ``borrowed`` from a word of another language, ``variant`` for the same word in a newer dictionary of
the language, ``derived`` for a word formed from the target, or ``component`` for a compound, whose parts stand in
their order with " + " between them.  ``Target`` is an address in Jambu, or a record of
``data/other/params/20270101-hindukush-loan-donors.csv``, the source words that no other work in Jambu has.

    python3 data/other/forms/raw_data/biddulph_hindukush_1880/build_links.py [--install]

The script stops when a word no longer has the form and meaning that the table gives, and names the targets that have
changed.  With ``--install`` it writes ``data/other/forms/etymologies/20270101-biddulph-hindukush.csv``, where links
that were added there by hand stay.  Offline; nothing here touches ``cldf/``.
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
from import_source import CLAUDE, STEM, key  # noqa: E402

SIDECAR = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
DONORS = ROOT / "data/other/params/20270101-hindukush-loan-donors.csv"
FIELDS = ["Language", "Word", "Form", "Gloss", "Kind", "Target", "Target_Language", "Target_Form", "Target_Gloss", "Status",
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
    for path in sorted(DONORS.parent.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            found |= {line[0]: (line[1], line[2], line[3]) for line in csv.reader(stream)}
    return found


@lru_cache(maxsize=1)
def words() -> dict[str, tuple[str, str, str, bool]]:
    """Each word of the nine lists by its key: address, form, meaning, and whether its own list explains it."""
    known = {line["Source_Key"]: line["Form_ID"] for line in registry().values() if line["Source"].startswith("biddulph1880")}
    with (ROOT / f"data/other/forms/{STEM}.csv").open(encoding="utf-8", newline="") as stream:
        # A word that no release has yet: the address that the build will give the row.
        return {line[10]: (known.get(line[10]) or mint_id(fingerprint({}, line[10]), f"{STEM}-{number}", set()),
                           line[2], line[3], bool(line[11] or line[13]))
                for number, line in enumerate(csv.reader(stream))}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def moved(line: dict[str, str]) -> bool:
    """Whether a target has another form or meaning by now than the table says.  Turner's entries are not compared."""
    targets = line["Target"].split(" + ")
    now = [registry().get(target) for target in targets]
    now = [(found["Language_ID"], found["Original"], found["Gloss"]) if found else records().get(target)
           for target, found in zip(targets, now, strict=True)]
    if None in now:
        return False  # etymology_assignments.py check reports an address that Jambu does not have
    return (nfc(" + ".join(one[1] for one in now)), " + ".join(one[2] for one in now)) != (line["Target_Form"], line["Target_Gloss"])


def assignments() -> list[dict[str, str]]:
    result, seen = [], set()
    for line in read_table():
        name = key(line["Language"], line["Word"])
        address, form, gloss, explained = words()[name]
        targets, sources = line["Target"].split(" + "), line["Source"].split(" + ")
        if (form, gloss) != (line["Form"], line["Gloss"]):
            raise ValueError(f"links.tsv: {name} is {form} ‘{gloss}’ in words.tsv")
        if name in seen or explained:
            raise ValueError(f"links.tsv: {name} stands twice, or belongs to another word of its list")
        if line["Kind"] not in KINDS or (line["Kind"] == "component") != (len(targets) > 1) or len(sources) != len(targets):
            raise ValueError(f"links.tsv: {name}: {line['Kind']} of {targets}")
        if line["Status"] not in ("accepted", "uncertain") or (line["Status"] == "uncertain" and not line["Note"]):
            raise ValueError(f"links.tsv: {name}: a doubt needs its reason")
        seen.add(name)
        result.extend({"Form_ID": address, "Etymon_ID": target, "Kind": line["Kind"], "Rank": "1", "Status": line["Status"],
                       "Source": source, "Notes": line["Note"], "Pos": str(place) if len(targets) > 1 else ""}
                      for place, (target, source) in enumerate(zip(targets, sources, strict=True), 1))
    with DONORS.open(encoding="utf-8", newline="") as stream:
        if idle := {line[0] for line in csv.reader(stream)} - {line["Etymon_ID"] for line in result}:
            raise ValueError(f"{DONORS.name}: no word leads to {sorted(idle)}")
    return result


def main() -> None:
    own = assignments()
    print(len({line["Form_ID"] for line in own}), "words", dict(Counter((line["Kind"], line["Status"]) for line in own)))
    for line in read_table():
        if moved(line):
            print(f"changed since: {line['Language']} {line['Word']} leads to {line['Target']} {line['Target_Form']} ‘{line['Target_Gloss']}’")
    if "--install" in sys.argv[1:]:
        ours = {address for address, *_ in words().values()}
        others = [line for line in read_assignments([SIDECAR]) if line["Form_ID"] not in {line["Form_ID"] for line in own}
                  and line["Form_ID"] in ours and not line["Source"].endswith(CLAUDE)]
        write_file(SIDECAR, [*own, *others])


if __name__ == "__main__":
    main()
