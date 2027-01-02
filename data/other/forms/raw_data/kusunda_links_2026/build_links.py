#!/usr/bin/env python3
"""Write the origins of the Kusunda words from the reviewed table ``links.csv``.

The table has one line per link.  ``Word`` and ``Origin`` are keys of the Kusunda sources
(``KusundaGM-…``, ``watters2006kusunda:…``, ``aaley2021kusundagipan:…``, ``kusunda-lists-2027:…``), entries of Proto-Kusunda
(``pkus-86``, in ``data/other/params/20260901-aaley-bodt-kusunda.csv``), or, for loans, the number of a
CDIAL entry or the address of a Nepali word.  ``Form``, ``Gloss`` and ``Origin_Form`` are there to read
and to check: the script stops when a source no longer has that form under that key.

    python3 data/other/forms/raw_data/kusunda_links_2026/build_links.py [--install]

The words of the two speakers whom Aaley & Bodt recorded are not in the table when they only belong to
the entry with the same number: their importer files them there.  Links that the sidecars already hold
for other words stay.  Offline; nothing here touches ``cldf/``.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from etymology_assignments import read_assignments, write_file  # noqa: E402

FORMS = ROOT / "data/other/forms"
STEMS = ["20260901-aaley-bodt-kusunda", "20260901-watters-kusunda", "20260901-aaley-kusunda-gipan",
         "20270101-kusunda-lists"]
ENTRIES = ROOT / "data/other/params/20260901-aaley-bodt-kusunda.csv"
SOURCE = "jambu2026kusunda"


def read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


@lru_cache(maxsize=1)
def words() -> dict[str, tuple[str, str, str, str]]:
    """Every key with its source file, its address in the database, its form and its meaning."""
    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as stream:
        registered = {line["Source_Key"] or line["Legacy_ID"]: line["Form_ID"] for line in csv.DictReader(stream)
                      if line["Status"] == "active" and line["Language_ID"] in ("Kusunda", "PKus")}
    result = {}
    for stem in STEMS:
        for number, row in enumerate(read(FORMS / f"{stem}.csv")):
            # A word that no release has yet: the address that the build will give the row.
            form_id = registered.get(row[10]) or mint_id(fingerprint({}, row[10]), f"{stem}-{number}", set())
            result[row[10]] = (stem, form_id, row[2], row[3])
    for name, _, form, gloss, _ in read(ENTRIES):
        result[name] = (STEMS[0], registered.get(name, name), form, gloss)
    return result


def links() -> dict[str, list[dict]]:
    known = words()
    table = [dict(zip(("Word", "Form", "Gloss", "Kind", "Status", "Origin", "Origin_Form", "Source", "Note"), line))
             for line in read(HERE / "links.csv")[1:]]
    places, result = Counter(), {stem: [] for stem in STEMS}
    for line in table:
        stem, form_id, form, gloss = known[line["Word"]]
        if (form, gloss) != (line["Form"], line["Gloss"]):
            raise ValueError(f"links.csv: {line['Word']} is {form} ‘{gloss}’ in its source")
        origin = line["Origin"]
        if origin in known:
            _, origin, form, _ = known[origin]
            if form != line["Origin_Form"]:
                raise ValueError(f"links.csv: {line['Origin']} is {form}, not {line['Origin_Form']}")
        elif not re.fullmatch(r"f_\w{13}|\d+(-\d+)?", origin):
            raise ValueError(f"links.csv: unknown origin {origin}")
        places[line["Word"]] += 1
        result[stem].append({
            "Form_ID": form_id, "Etymon_ID": origin, "Kind": line["Kind"], "Rank": "1", "Status": line["Status"],
            "Source": f"{SOURCE};{line['Source']}", "Notes": line["Note"],
            "Pos": str(places[line["Word"]]) if line["Kind"] == "component" else "",
        })
    several = {word for word, number in places.items() if number > 1}
    if wrong := [line for line in table if (line["Kind"] == "component") != (line["Word"] in several)]:
        raise ValueError(f"links.csv: only the parts of a compound take several lines: {wrong[0]}")
    return result


def main() -> None:
    result = links()
    kinds = Counter((line["Kind"], line["Status"]) for lines in result.values() for line in lines)
    print({" ".join(kind): number for kind, number in sorted(kinds.items())})
    if "--install" in sys.argv[1:]:
        for stem, own in result.items():
            path = FORMS / f"etymologies/{stem}.csv"
            others = [line for line in read_assignments([path]) if not line["Source"].startswith(SOURCE)]
            if twice := {line["Form_ID"] for line in own} & {line["Form_ID"] for line in others}:
                raise ValueError(f"{path.name} already links {sorted(twice)}")
            write_file(path, [*others, *own])


if __name__ == "__main__":
    main()
