#!/usr/bin/env python3
"""Import A. Jukes, *Dictionary of the Jatki or Western Panjábi Language* (1900).

Run from the git root (``data/``):

    python data/other/forms/raw_data/jukes_jatki_1900/import_source.py            # dry run
    python data/other/forms/raw_data/jukes_jatki_1900/import_source.py --install  # write outputs

``records.csv`` has one line for every headword of the book, in the order of the print, with both of
its spellings, the printed text, the meanings, marks and relations taken from it, the number of the
entry in Turner's dictionary, and for a loan the sound or the remark that shows it.
``places.csv`` explains the codes of the places, ``corrections.csv`` lists the misprints corrected.
See README.md for the policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # the git root (data/)
STEM = "20261231-jukes-jatki"
KEY = "jukes1900jatki"
LANGUAGE = "srk"

#: the scan the text was read from; it is not stored in this repository
SCANS = [
    {"url": "https://archive.org/details/204912920SaraikiDictionary",
     "sha1": "02c1451d52ed3e413df1ad8a166aea0d51788a64"},
]
FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes",
               "Source", "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key",
               "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
AUDIT_FIELDS = ["Record", "PDF_Page", "Status", "Entry_Keys", "Headword", "Native", "Link_Status",
                "Link", "Link_Basis", "Loan_Sign", "Candidates", "Variant_Of", "Derived_From",
                "Reading"]
SAMPLE_SEED = "jukes-jatki-2026-12-31"
SAMPLE_SIZE = 20
#: earlier draws, each compared with the page images; every error class was fixed before the next
SAMPLE_HISTORY: list[dict] = []

#: the works and people from whom Jukes took a word or a meaning
AUTHORITIES = {
    "PD": "from Maya Singh's Punjabi Dictionary", "PP": "from Baden-Powell's Punjab Products",
    "OBR": "given by O'Brien", "BOM": "given by Bomford", "DAM": "given by Dames",
    "MIL": "given by Col. Millett"}
#: how a remark names the word class of a sense
CLASSES = {
    "noun": "n.", "noun m": "m.", "noun f": "f.", "noun mf": "m. and f.", "adj": "adj.",
    "adv": "adv.", "pron": "pron.", "prep": "prep.", "postp": "postp.", "conj": "conj.",
    "interj": "interj.", "verb tr": "v.t.", "verb intr": "v.n.", "verb pass": "passive",
    "verb tr impv": "v.t., imperative", "verb intr impv": "v.n., imperative",
    "postp suffix": "postp. or suffix", "part emph": "emphatic particle"}
NATIVE_ONLY = "printed in the native script only; the romanization is the editors'"
MARKS = "\u064b-\u0652\u0670"  # vowel signs and shadda


def table(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dialect_tags() -> dict[str, str]:
    """The registered dialect tag of each place code, in the order of places.csv."""
    with (ROOT / "cldf/dialects.csv").open(encoding="utf-8", newline="") as handle:
        registry = {row["ID"]: row["Tag"] for row in csv.DictReader(handle)}
    return {row["Code"]: registry[row["Dialect_ID"]] for row in table("places.csv")}


# ---- cells of records.csv

def split_senses(gloss: str) -> list[str]:
    """'1. a hill 2. anger' -> ['a hill', 'anger']"""
    if not gloss.startswith("1. "):
        return [gloss]
    senses, rest, number = [], gloss[3:], 2
    while (found := re.search(rf" {number}\. ", rest)):
        senses.append(rest[:found.start()])
        rest, number = rest[found.end():], number + 1
    return [*senses, rest]


def by_sense(cell: str, count: int) -> list[str]:
    """'1:Sh; 2:SR,DGK' -> one value for each sense; a value without a number holds for all"""
    if not re.match(r"\d+:", cell):
        return [cell] * count
    values = dict(part.split(":", 1) for part in cell.split("; "))
    assert set(values) <= {str(number) for number in range(1, count + 1)}, cell
    return [values.get(str(number), "") for number in range(1, count + 1)]


def link_groups(record: dict, records: dict[str, dict]) -> list[tuple[list[int], str]]:
    """The senses that make up each row and their Turner number: '1,3:13082; 2:-'

    Homonyms that the book counts as senses of one entry have different numbers in Turner and become
    rows of their own. A variant with the same senses is divided like its main word.
    """
    every = list(range(1, len(split_senses(record["Gloss"])) + 1))
    if ":" in record["CDIAL"]:
        groups = []
        for part in record["CDIAL"].split("; "):
            senses, number = part.split(":")
            groups.append(([int(sense) for sense in senses.split(",")], number.strip("-")))
        assert sorted(sense for senses, _ in groups for sense in senses) == every, record
        return groups
    main = records.get(record["Variant_Of"])
    if main and main["Gloss"] == record["Gloss"] and ":" in main["CDIAL"]:
        return [(senses, "") for senses, _ in link_groups(main, records)]
    return [(every, record["CDIAL"])]


# ---- rows

def native(word: str, headword: str) -> str:
    """The native spelling with final aspirates as they are written today.

    The print sets a final ھ as ھہ (بٹھہ baṭh), and once a final ہ after a vowel twice. Where the
    second ہ is heard (بانہہ báṇh) it stays.
    """
    parts, roman = word.split(" "), re.split("[ -]", headword)
    out = []
    for index, part in enumerate(parts):
        ending = (roman[index] if len(parts) == len(roman) else
                  next((sound for sound in reversed(roman) if sound.endswith("h")), roman[-1]))
        if ending.endswith("h"):
            part = re.sub(rf"(ھ[{MARKS}]*)ہ$", r"\1", part)
        else:
            part = re.sub(rf"(ہ[{MARKS}]*)ہ$", r"\1", part)
        out.append(part)
    return " ".join(out)


def merged_classes(classes: list[str]) -> list[str]:
    """The tags of the senses of one row; masculine and feminine senses together are mf."""
    tags = list(dict.fromkeys(tag for value in classes for tag in value.split()))
    if len(genders := [tag for tag in tags if tag in {"m", "f", "mf"}]) > 1:
        tags[tags.index(genders[0])] = "mf"
        tags = [tag for tag in dict.fromkeys(tags) if tag not in {"m", "f"}]
    return tags


def for_senses(remarks: list[str], senses: list[int]) -> list[str]:
    """The remarks that concern these senses of an entry, numbered as in their row."""
    out = []
    for remark in remarks:
        found = re.match(r"sense (\d+)( opposed)?:? ", remark)
        if not found:
            out.append(remark)
        elif int(found[1]) in senses:
            rest = remark[found.end():]
            if found[2]:
                rest = f"opposed {rest}"
            number = senses.index(int(found[1])) + 1
            out.append(rest if len(senses) == 1 else f"sense {number}: {rest}")
    return out


def numbered(values: list[str]) -> list[str]:
    """['Shahpur', '', 'Shahpur'] -> ['senses 1, 3: Shahpur']"""
    out = []
    for value in dict.fromkeys(filter(None, values)):
        places = [number for number, other in enumerate(values, 1) if other == value]
        if len(places) > 2 and places[-1] - places[0] == len(places) - 1:
            where = f"{places[0]}–{places[-1]}"
        else:
            where = ", ".join(map(str, places))
        out.append(f"sense{'s' * (len(places) > 1)} {where}: {value}")
    return out


def marks(values: list[str], names: dict[str, str]) -> list[str]:
    """What the marks of the senses say, as remarks: once if all senses have the same."""
    named = [", ".join(names[code] for code in value.split(",") if code) for value in values]
    return list(filter(None, named[:1])) if len(set(named)) == 1 else numbered(named)


def rows_of(record: dict, records: dict[str, dict], tags: dict[str, str],
            names: dict[str, str]) -> list[dict]:
    senses = split_senses(record["Gloss"])
    places = by_sense(record["Places"], len(senses))
    authorities = by_sense(record["Authorities"], len(senses))
    classes = by_sense(record["Tags"], len(senses))
    signs = by_sense(record["Loan_Sign"], len(senses))
    found = re.fullmatch(r"p(\d+):c([12]):e(\d+)(?::v2)?", record["Record"])
    main = records.get(record["Variant_Of"])
    groups = link_groups(record, records)
    parallel = main and [senses for senses, _ in link_groups(main, records)] == [
        senses for senses, _ in groups]
    rows = []
    for index, (group, number) in enumerate(groups):
        part = f":s{group[0]}" if index else ""
        own_places = [places[sense - 1] for sense in group]
        own_classes = [classes[sense - 1] for sense in group]
        remarks = [NATIVE_ONLY] if record["Reading"] == "native only" else []
        dialects = []
        if all(own_places):
            codes = {code for value in own_places for code in value.split(",")}
            dialects = [tag for code, tag in tags.items() if code in codes]
        if not all(own_places) or len(set(own_places)) > 1:
            remarks += marks(own_places, names)
        remarks += marks([authorities[sense - 1] for sense in group], AUTHORITIES)
        remarks += numbered([CLASSES[value] if value and value != own_classes[0] else ""
                             for value in own_classes])
        remarks += for_senses([part for part in record["Notes"].split(" | ") if part], group)
        etymology = for_senses([part for part in record["Etymology"].split(" | ") if part], group)
        assert not (number and (record["Variant_Of"] or record["Derived_From"])), record
        gloss = (senses[group[0] - 1] if len(group) == 1 else
                 " ".join(f"{place}. {senses[sense - 1]}" for place, sense in enumerate(group, 1)))
        loan = signs[group[0] - 1]
        rows.append(dict.fromkeys(FORM_FIELDS, "") | {
            "status": link_status(record, number, loan),
            "Language_ID": LANGUAGE, "Parameter_ID": "" if loan else number,
            "Form": record["Headword"].lower(), "Gloss": gloss,
            "Native": native(record["Native"], record["Headword"]),
            "Notes": "; ".join(dict.fromkeys(remarks)),
            "Source": f"{KEY}[p. {found[1]}, col. {found[2]}, entry {found[3]}]",
            "Etymology": "; ".join(etymology), "Entry_Key": f"{KEY}:{record['Record']}{part}",
            "Variant_Of_Key": (f"{KEY}:{record['Variant_Of']}{part if parallel else ''}"
                               if main else ""),
            "Borrowed_From_Key": f"id:{number}" if loan else "",
            "Derivation_Parent_Keys": f"{KEY}:{record['Derived_From']}" * bool(
                record["Derived_From"]),
            "Tags": " ".join([*merged_classes(own_classes), *dialects])})
    return rows


def link_status(record: dict, number: str, loan: str) -> str:
    """How one row of an entry is joined to Turner's dictionary."""
    if number:
        return "borrowed" if loan else "inherited"
    if record["Variant_Of"]:
        return "variant"
    if record["Derived_From"]:
        return "derived"
    if ";" in record["CDIAL_Candidates"]:
        return "ambiguous"
    return "candidates_not_accepted" if record["CDIAL_Candidates"] else "unmatched"


def build() -> tuple[list[dict], list[dict]]:
    tags = dialect_tags()
    names = {row["Code"]: row["Name"] for row in table("places.csv")}
    records = {row["Record"]: row for row in table("records.csv")}
    forms, audit = [], []
    for record in records.values():
        installed = record["Status"] == "installed"
        for field in ("Variant_Of", "Derived_From", "Repeats"):
            target = record[field]
            assert not target or records[target]["Status"] == "installed", record
        rows = rows_of(record, records, tags, names) if installed else []
        forms += rows
        keys = [row["Entry_Key"] for row in rows] or [f"{KEY}:{record['Repeats']}"] * bool(
            record["Repeats"])
        audit.append({
            "Record": record["Record"], "PDF_Page": record["PDF_Page"], "Status": record["Status"],
            "Entry_Keys": " ".join(keys), "Headword": record["Headword"],
            "Native": record["Native"], "Link_Status": " ".join(row["status"] for row in rows),
            "Link": record["CDIAL"],
            "Link_Basis": record["CDIAL_Basis"] if record["CDIAL"] else "",
            "Loan_Sign": record["Loan_Sign"], "Candidates": record["CDIAL_Candidates"],
            "Variant_Of": record["Variant_Of"], "Derived_From": record["Derived_From"],
            "Reading": record["Reading"]})
    return forms, audit


# ---- outputs

def seeded_sample(forms: list[dict]) -> list[dict]:
    return sorted(forms, key=lambda row: hashlib.sha256(
        f"{SAMPLE_SEED}:{row['Entry_Key']}".encode()).hexdigest())[:SAMPLE_SIZE]


def summary(forms: list[dict], audit: list[dict]) -> dict:
    installed = [row for row in audit if row["Status"] == "installed"]
    records = [row for row in table("records.csv") if row["Status"] == "installed"]
    bases = Counter(row["Link_Basis"].split(", through a variant")[0] for row in installed
                    if row["Link"])
    return {
        "records": len(audit),
        "audit_statuses": dict(Counter(row["Status"] for row in audit).most_common()),
        "form_count": len(forms),
        "entries_divided": sum(1 for row in installed if " " in row["Entry_Keys"]),
        "different_words": len({form["Form"] for form in forms}),
        "with_native_spelling": sum(1 for form in forms if form["Native"]),
        "without_meaning": sum(1 for form in forms if not form["Gloss"]),
        "meaning_from_another_entry": sum(1 for row in records if row["Gloss_From"]),
        "link_statuses": dict(Counter(form["status"] for form in forms).most_common()),
        "link_bases": dict(bases.most_common()),
        "cdial_entries": len({form["Parameter_ID"] or form["Borrowed_From_Key"].removeprefix("id:")
                              for form in forms if form["status"] in {"inherited", "borrowed"}}),
        "corrections": len(table("corrections.csv")),
        "rows_with_places": sum(1 for form in forms if "dialect:" in form["Tags"]),
        "rows_by_place": dict(Counter(tag.split(":")[2] for form in forms
                                      for tag in form["Tags"].split()
                                      if tag.startswith("dialect:")).most_common()),
        "readings": dict(Counter(row["Reading"] for row in audit).most_common()),
    }


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n",
                                extrasaction="ignore")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def reviews() -> dict[str, dict]:
    path = HERE / "sample-review.csv"
    return {row["Entry_Key"]: row for row in table(path.name)} if path.exists() else {}


def write_sample(sample: list[dict]) -> None:
    records = {row["Record"]: row for row in table("records.csv")}
    verdicts = reviews()
    rows = []
    for form in sample:
        record = records[re.sub(r":s\d+$", "", form["Entry_Key"].split(":", 1)[1])]
        verdict = verdicts.get(form["Entry_Key"], {})
        rows.append({
            "Entry_Key": form["Entry_Key"], "PDF_Page": record["PDF_Page"],
            "Headword": record["Headword"], "Label": record["Label"], "Text": record["Text"],
            **{field: form[field] for field in (
                "Native", "Form", "Gloss", "Notes", "Etymology", "Tags", "Parameter_ID",
                "Borrowed_From_Key", "Variant_Of_Key", "Derivation_Parent_Keys")},
            "Link_Status": form["status"], "Link_Basis": record["CDIAL_Basis"],
            "Material_Error": verdict.get("Material_Error", "unreviewed"),
            "Review_Note": verdict.get("Review_Note", "")})
    write_csv(HERE / "sample.csv", list(rows[0]), rows)


def write_manifest(stats: dict, sample: list[dict]) -> None:
    verdicts = reviews()
    manifest = {
        "source_id": KEY,
        "bibliography": ("Jukes, A. 1900. Dictionary of the Jatki or Western Panjábi Language. "
                         "Lahore: Religious Book and Tract Society; London: Kegan Paul, Trench, "
                         "Trübner & Co."),
        "edition": "only edition, read from page images of one copy",
        "scans": SCANS,
        "licence": "public domain (published 1900)",
        "redistributed": "the headwords, labels and definitions; no page images",
        "scope": {
            "included": "pp. 1–344, the whole dictionary",
            "excluded": ["the headings with the names of the letters",
                         "33 words of a list on the date palm (pp. 238–239) that repeat entries",
                         "the principal parts of the verbs, which stand unchecked in records.csv"],
        },
        "counts": stats,
        "seeded_sample": {
            "seed": SAMPLE_SEED, "size": len(sample),
            "material_errors": sum(1 for row in sample if verdicts.get(
                row["Entry_Key"], {}).get("Material_Error") == "yes"),
            "records": [row["Entry_Key"] for row in sample]},
        "seeded_sample_history": SAMPLE_HISTORY,
        "outputs": {"forms": str(FORM_OUTPUT.relative_to(ROOT)),
                    "audit": str((HERE / "audit.csv").relative_to(ROOT)),
                    "sample": str((HERE / "sample.csv").relative_to(ROOT))},
    }
    (HERE / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the outputs")
    args = parser.parse_args()
    forms, audit = build()
    stats = summary(forms, audit)
    if args.install:
        write_csv(FORM_OUTPUT, FORM_FIELDS, forms, header=False)
        write_csv(HERE / "audit.csv", AUDIT_FIELDS, audit)
        sample = seeded_sample(forms)
        write_sample(sample)
        write_manifest(stats, sample)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
