#!/usr/bin/env python3
"""Lead Burushaski words to the words they belong to or come from.

Two reviewed tables, one line for each word; README.md says how they were made:

``words.tsv``   words of the other Burushaski sources that Berger's dictionary has too (``variant``), what is
                formed from one of its words (``derived``) and compounds and phrases of several, in order
                (``component``).  ``Berger`` has keys of ``../berger_reading_2026/reading.csv``.  ``Word`` is
                the word's own key, or its address where its source gives none (the survey of 1992).
``loans.tsv``   Berger's loanwords and the foreign words they come from: a word that Jambu has (``f_…``) or a
                record of its own (``loan-bur-…``).  A line without one says in ``Note`` why.

    python3 data/other/forms/raw_data/burushaski_links_2026/build_links.py [--install]

The script stops when a word or its counterpart no longer has the form and meaning that the table gives.
With ``--install`` it writes the links into ``data/other/forms/etymologies/``, where links that come from
elsewhere stay, and the records of foreign words into ``data/other/params/``.  Offline; nothing here
touches ``cldf/``.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import read_assignments, write_file  # noqa: E402
from source_files import legacy_prefix_files  # noqa: E402

FORMS = ROOT / "data/other/forms"
BERGER = ("20260726-berger-auto", "20220930-berger")
DONORS = ROOT / "data/other/params/20270101-burushaski-loan-donors.csv"
SOURCE = "jambu2026burushaski-words"


def read(path: Path, **options) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, **options))


@lru_cache(maxsize=1)
def registry() -> dict[str, dict[str, str]]:
    return {line["Form_ID"]: line for line in read(ROOT / "data/form-identities.csv") if line["Status"] == "active"}


@lru_cache(maxsize=1)
def berger() -> dict[str, tuple[str, str, str, str, str]]:
    """Berger's words by key: address, form, meaning, the file that has the word, the page."""
    known = {line["Source_Key"]: line["Form_ID"] for line in registry().values() if line["Language_ID"] == "Bur"}
    files = {Path(file).stem: prefix for prefix, file in legacy_prefix_files().items()}
    result = {}
    for stem in BERGER:
        with (FORMS / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
            for number, row in enumerate(csv.reader(stream)):
                # A word that no release has yet: the address that the build will give the row.
                address = known.get(row[10]) or mint_id(fingerprint({}, row[10]), f"{files[stem]}-{number}", set())
                result[row[10]] = (address, row[2], row[3], stem, row[7])
    return result


@lru_cache(maxsize=1)
def words() -> dict[str, tuple[str, str, str]]:
    """Every Burushaski word of the database by its key: address, form, meaning."""
    result = {line["Source_Key"] or line["Form_ID"]: (line["Form_ID"], line["Original"], line["Gloss"])
              for line in registry().values() if line["Language_ID"] == "Bur"}
    return result | {key: word[:3] for key, word in berger().items()}


def check(table: str, line: dict[str, str], seen: set[str]) -> None:
    _, form, gloss = words()[line["Word"]]
    if (form, gloss) != (line["Form"], line["Gloss"]) or line["Word"] in seen:
        raise ValueError(f"{table}: {line['Word']} is {form} ‘{gloss}’ in its source, or stands twice")
    seen.add(line["Word"])


def assignment(address: str, target: str, kind: str, line: dict[str, str], source: str, place: str = "") -> dict:
    return {"Form_ID": address, "Etymon_ID": target, "Kind": kind, "Rank": "1", "Status": line["Status"],
            "Source": source, "Notes": line["Note"], "Pos": place}


def links() -> dict[str, list[dict]]:
    """The links of words.tsv, by source file."""
    known, result, seen = words(), {}, set()
    for line in read(HERE / "words.tsv", delimiter="\t"):
        check("words.tsv", line, seen)
        targets = [known[key] for key in line["Berger"].split(" + ")]
        if " + ".join(target[1] for target in targets) != line["Berger_Form"]:
            raise ValueError(f"words.tsv: {line['Berger']} is {[target[1] for target in targets]} in Berger")
        if (line["Kind"] == "component") != (len(targets) > 1) or (line["Status"] == "uncertain") != bool(line["Note"]):
            raise ValueError(f"words.tsv: {line['Word']}: only a compound has parts, only a doubt has a reason")
        # What a word of Berger's own is formed from, the dictionary says itself.
        source = f"{SOURCE};{berger()[line['Word']][4]}" if line["Source"] in BERGER else SOURCE
        result.setdefault(line["Source"], []).extend(
            assignment(known[line["Word"]][0], target[0], line["Kind"], line, source,
                       str(place) if line["Kind"] == "component" else "")
            for place, target in enumerate(targets, 1)
        )
    return result


def loans() -> tuple[dict[str, list[dict]], list[list[str]]]:
    """The links of loans.tsv, by source file, and the records of the foreign words that Jambu lacks."""
    result, donors, seen = {}, {}, set()
    for line in read(HERE / "loans.tsv", delimiter="\t"):
        check("loans.tsv", line, seen)
        address, _, _, stem, page = berger()[line["Word"]]
        donor = line["Donor"]
        record = (line["Donor_Language"], line["Donor_Form"], line["Donor_Gloss"])
        if not donor:
            if not line["Note"] or any(record):
                raise ValueError(f"loans.tsv: {line['Word']} has no foreign word and no reason")
            continue
        if donor.startswith("f_"):
            found = registry()[donor]
            if record != (found["Language_ID"], found["Original"], found["Gloss"]):
                raise ValueError(f"loans.tsv: {donor} is {found['Language_ID']} {found['Original']} ‘{found['Gloss']}’")
        elif donors.setdefault(donor, [donor, *record, page])[1:4] != list(record):
            raise ValueError(f"loans.tsv: two records are called {donor}")
        if line["Status"] == "uncertain" and not line["Note"]:
            raise ValueError(f"loans.tsv: {line['Word']}: a doubt needs its reason")
        result.setdefault(stem, []).append(assignment(address, donor, "borrowed", line, f"{SOURCE};{page}"))
    return result, sorted(donors.values())


def main() -> None:
    borrowed, donors = loans()
    result = links()
    for stem, own in borrowed.items():
        result.setdefault(stem, []).extend(own)
    install = "--install" in sys.argv[1:]
    for stem, own in result.items():
        print(stem, dict(Counter(line["Kind"] for line in own)))
        if install:
            path = FORMS / f"etymologies/{stem}.csv"
            others = [line for line in read_assignments([path]) if not line["Source"].startswith(SOURCE)]
            if twice := {line["Form_ID"] for line in own} & {line["Form_ID"] for line in others}:
                raise ValueError(f"{path.name} already links {sorted(twice)}")
            write_file(path, [*others, *own])
    print(len(donors), "records of foreign words")
    if install:
        with DONORS.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(donors)


if __name__ == "__main__":
    main()
