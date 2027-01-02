#!/usr/bin/env python3
"""Install the Ho-English vocabulary of Burrows, *Ho Grammar (with Vocabulary)* (Calcutta, 1915).

``records.csv`` is the vocabulary as a table: one line to a printed entry, with its headwords ("anádu | anágu" where a
brace joins them), its part of speech and its meaning.  ``corrections.csv`` has the misprints.  ``readings.csv`` parts
the meaning from the remarks in the entries that have both, and has " || " between two words that the book gives in one
entry; ``formed.csv`` names the headwords from which another one is formed.  README.md says how the table was made and
what the audit records.

    python3 data/other/forms/raw_data/burrows_ho_1915/import_source.py --install
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, nfc, row, sha256  # noqa: E402

STEM = "20261231-burrows-ho"
SOURCE = "burrows1915ho"
LANGUAGE = "ho"
SEED = 1915
GRAMMAR = {
    "n. a.": "noun animate", "n. i.": "noun inanimate", "v. t.": "verb tr", "v. i.": "verb intr",
    "v. p.": "verb pass", "v. ref.": "verb refl", "v. rec.": "verb reciprocal", "v. imp.": "verb impersonal",
    "v. irreg.": "verb", "adj.": "adj", "adv.": "adv", "conj.": "conj", "inter.": "interj", "num.": "num",
    "part.": "part", "post.": "postp", "pron.": "pron", "i. p.": "multiword-expression",
    "pron. and adj.": "pron adj", "adj. & adv.": "adj adv", "": "",
}


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def correct(records: list[dict], corrections: list[dict]) -> None:
    by_number = {record["Record"]: record for record in records}
    for item in corrections:
        record = by_number[item["Record"]]
        if record[item["Field"]].count(item["Printed"]) != 1:
            raise ValueError(f"not the text that was corrected: {item}")
        record[item["Field"]] = record[item["Field"]].replace(item["Printed"], item["Corrected"])
        record.setdefault("_corrected", []).append(f"{item['Printed']} → {item['Corrected']}: {item['Reason']}")


def headwords(cell: str) -> list[str]:
    return list(dict.fromkeys(nfc(form) for form in re.split(r"[|,]", cell)))


def tidy(meaning: str) -> str:
    """The meaning as printed, but without the spaces inside "i. e." and "e. g." and without a closing point."""
    meaning = re.sub(r"\b(i|e)\. (e|g)\.", r"\1.\2.", meaning)
    return meaning if meaning.endswith("etc.") else meaning.rstrip(".")


def build(records: list[dict], readings: dict[str, dict], formed: dict[str, list[str]]) -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in records:
        number = record["Record"]
        reading = readings.get(number, {})
        key = f"{SOURCE}:{number}"
        tags = GRAMMAR[record["Grammar"]].split()
        notes = reading.get("Notes", "")
        if record["Grammar"] == "v. irreg.":
            notes = f"{notes} Irregular verb.".strip()
        variant_of = f"{SOURCE}:{reading['Same_As']}" if reading.get("Same_As") else ""
        parents = [] if variant_of else [f"{SOURCE}:{base}" for base in formed.get(number, [])]
        item = {"record": number, "page": int(record["Page"]), "status": "installed", "keys": [],
                "raw": f"{record['Headwords']} ({record['Grammar']}) = {record['Meaning']}"}
        if record.get("_corrected"):
            item["corrected"] = record["_corrected"]
        forms = headwords(reading.get("Forms") or record["Headwords"])
        glosses = (reading.get("Gloss") or tidy(record["Meaning"])).split(" || ")
        for part, gloss in enumerate(glosses):
            first = f"{key}:{'abc'[part]}" if part else key
            remark = f"In the book one entry with {forms[0]} ‘{glosses[0]}’." if part else ""
            for place, form in enumerate(forms):
                item["keys"].append(f"{first}:v{place + 1}" if place else first)
                rows.append(row(LANGUAGE, form, gloss, f"{SOURCE}[p. {record['Page']}]", item["keys"][-1],
                                notes=f"{notes} {remark}".strip(), variant_of=first if place else variant_of,
                                parents=[] if place else parents, tags=tags))
        audit.append(item)
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    records = read("records.csv")
    correct(records, read("corrections.csv"))
    rows, audit = build(records, {item["Record"]: item for item in read("readings.csv")},
                        {item["Record"]: item["Bases"].split() for item in read("formed.csv")})
    names = ("records.csv", "corrections.csv", "readings.csv", "formed.csv")
    summary = finish(STEM, HERE, "burrows", rows, audit, seed=SEED, install=options.install,
                     inputs={name: sha256(HERE / name) for name in names})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
