"""Build the source files of the Telugu dialect dictionary of agriculture (Māṇḍalika Vṛttipadakōśam 1).

    uv run python data/other/forms/raw_data/vpk_agriculture_1974/import_source.py --install

Offline.  ``entries.csv`` is the reviewed table of the printed entries: one line for a headword, a
sub-entry, or a sense with villages of its own.  Its columns hold the facts of the entry, still in
Telugu script; the English glosses are translations of the Telugu definitions made for Jambu.  The
definitions themselves are not here, because the book is in copyright: ``Scan`` names the page
image on archive.org that shows them.  The files beside it:

places.csv           the 121 survey villages by their printed numbers, and the three regions
links.csv            Dravidian etyma (DEDR, DBIA) whose Telugu or other words show the same word
link_candidates.csv  the etyma that were compared, with the decision
loans.csv            words that the editor or the entry itself calls loans, and their donors in Turner
errata.csv           the volume's own list of corrections, all of them carried out in entries.csv
missing_pages.csv    what the printed index has for the four pages that both scans lack

README.md explains the choices.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(ROOT)]

from dialects import dialect_tag  # noqa: E402
from telugu import transcribe  # noqa: E402

STEM = "20261231-krishnamurti-vpk-agriculture"
SOURCE = "VPK-Telugu"
LANGUAGE = "Telugu"
SEED = 1974
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags",
]
AUDIT = ["Entry_Key", "Status", "Reason", "Page", "Column", "Line", "Scan", "Printed", "Form", "Gloss", "Gloss_From",
         "Relation", "Villages", "Places", "Link", "Other_Candidates", "Reading", "Flags", "Remarks"]
INPUTS = ("entries.csv", "places.csv", "links.csv", "link_candidates.csv", "loans.csv", "errata.csv", "missing_pages.csv")

VARIANTS = {"p": "sound-variant", "v": "alternate", "a": "alternate"}  # printed ఉ., రూ., and in brackets
# An origin that begins with the name of another language, such as "< Hind. inām", makes the word a loan;
# "< iruku + kanta" is a compound.
FOREIGN = re.compile(r"(perhaps )?(?:< ?)?(Hind|Engl|Kannada|Tamil|Marathi|Oriya|Skt|Sanskrit|Persian|Portuguese|Urdu|Arabic|Malayalam)\b")
LENDERS = {"Hind": "Hindustani", "Engl": "English", "Skt": "Sanskrit"}  # as the source shortens them
QUESTION = "marked “?” in the source"
UNCERTAIN = {
    "meaning": "the source marks the meaning with a question mark",
    "edge": "part of the entry is cut off in both scans",
    "cut": "the entry breaks off",
    "margin": "two readings of the headword are nearly as good",
    "loose": "the printed index spells the headword differently",
}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def words(cell: str) -> list[str]:
    return [transcribe(word) for word in cell.split(", ") if word]


def points(cell: str) -> list[str]:
    """K1-4,12 T6 R  ->  K1 K2 K3 K4 K12 T6 R   (a bare letter is the whole region)"""
    found = []
    for part in cell.split():
        region, numbers = part[0], part[1:]
        if not numbers:
            found.append(region)
        for item in filter(None, numbers.split(",")):
            first, _, last = item.partition("-")
            found += [f"{region}{number}" for number in range(int(first), int(last or first) + 1)]
    return found


def cite(key: str) -> str:
    return f"{SOURCE}[p. {int(key[:3])}]"


def sense_of(key: str) -> str:
    return re.sub(r"-s\d+$", "", key)


def notes_of(entry: dict, by_key: dict[str, dict]) -> str:
    """What the entry prints besides its meaning, in transcription."""
    flags, parts = entry["Flags"].split(), []
    if entry["Note"]:
        parts.append(entry["Note"])
    if "meaning" in flags:
        parts.append(QUESTION)
    if "edge" in flags:
        parts.append("part of the entry is cut off in the scans")
    for column, wording in (("Plural", "pl. {}"), ("Singular", "sg. {}"), ("Attributive", "attributive {}"),
                            ("Used_As", "in use also {}"), ("Second", "or with {}"), ("Verbs", "used with {}")):
        if found := words(entry[column]):
            parts.append(wording.format(", ".join(found)))
    targets = [(key.rstrip("?"), key.endswith("?")) for key in entry["Synonyms"].split()]
    sure = [transcribe(by_key[key]["Headword"]) for key, doubt in targets if not doubt] + words(entry["Also"])
    if sure:
        parts.append("syn. " + ", ".join(dict.fromkeys(sure)))
    if doubtful := [transcribe(by_key[key]["Headword"]) for key, doubt in targets if doubt]:
        parts.append("syn. perhaps " + ", ".join(dict.fromkeys(doubtful)))
    for reference in entry["See"].split():
        key = reference.rstrip("?")
        target, page = by_key[key], f"p. {int(key[:3])}"
        see = "see perhaps" if reference.endswith("?") else "see"
        parts.append(f"{see} {page}" if target["Headword"] == entry["Headword"] else f"{see} {transcribe(target['Headword'])}, {page}")
    return "; ".join(dict.fromkeys(parts))


def build() -> tuple[list[list[str]], list[dict]]:
    entries = read("entries.csv")
    by_key = {item["Key"]: item for item in entries}
    if len(by_key) != len(entries):
        raise ValueError("repeated key in entries.csv")
    places = {item["Point"]: item for item in read("places.csv")}
    links = {item["Entry_Key"]: item for item in read("links.csv")}
    loans = {item["Entry_Key"]: item for item in read("loans.csv")}
    candidates: dict[str, list[dict]] = {}
    for item in read("link_candidates.csv"):
        candidates.setdefault(item["Entry_Key"], []).append(item)

    # A decision for a word with numbered senses holds for all its senses.
    def decided(table: dict[str, dict], key: str) -> dict:
        return table.get(key) or table.get(sense_of(key)) or {}

    known = set(by_key) | {sense_of(key) for key in by_key}
    for name, table in (("links.csv", links), ("loans.csv", loans), ("link_candidates.csv", candidates)):
        if unknown := set(table) - known:
            raise ValueError(f"{name}: no such entries: {sorted(unknown)}")

    rows, audit = [], []
    for entry in entries:
        key, native, gloss = entry["Key"], nfc(entry["Headword"]), entry["Gloss"]
        page, column, line = re.match(r"(\d{3})-(\d)-(\d{2})", key).groups()
        flags = entry["Flags"].split()
        if unknown := set(flags) - set(UNCERTAIN):
            raise ValueError(f"{key}: unknown flags {unknown}")
        for reference in [*f"{entry['Synonyms']} {entry['See']}".replace("?", "").split(), entry["Parent"], entry["Variant_Of"]]:
            if reference and reference not in by_key:
                raise ValueError(f"{key}: no entry {reference}")
        main = entry["Variant_Of"]
        link = {} if main or entry["Parent"] else decided(links, key)
        loan = decided(loans, key)
        tags = [entry["Class"]] if entry["Class"] else []
        if entry["Parent"]:
            tags.append("compound")
        origin = entry["Origin"] or loan.get("Statement", "")
        lender = FOREIGN.match(origin)
        if loan or lender:
            tags.append("loanword")
        if lender and not lender[1]:
            tags.append(f"loan:{LENDERS.get(lender[2], lender[2])}")
        if main:
            tags.append("alternate")
        if entry["Reading"] == "read":
            tags.append("ocr-review")
        if flags or gloss.startswith("perhaps "):
            tags.append("uncertain")
        villages = points(entry["Villages"])
        if unknown := set(villages) - set(places):
            raise ValueError(f"{key}: no survey points {sorted(unknown)}")
        sites = list(dict.fromkeys(places[point]["Dialect_ID"] for point in villages))
        names = {item["Dialect_ID"]: item["Name"] for item in places.values()}
        tags += [dialect_tag(LANGUAGE, site, names[site]) for site in sites]
        source_key = f"{SOURCE}:{key}"
        rows.append([
            LANGUAGE, link.get("Parameter_ID", ""), transcribe(native), gloss, native, "", notes_of(entry, by_key), cite(key),
            "", origin, source_key, f"{SOURCE}:{main}" if main else "",
            loan.get("Borrowed_From", "") if not main else "",
            # A variant reaches its base word through its main form; with both keys the build would add a rival link.
            f"{SOURCE}:{entry['Parent']}" if entry["Parent"] and not main else "", " ".join(dict.fromkeys(tags))])
        chosen = link.get("Parameter_ID", "")
        relation = (f"variant of {main}" if main else f"part of {entry['Parent']}" if entry["Parent"] else entry["Kind"])
        audit.append({
            "Entry_Key": source_key, "Status": "installed", "Reason": "", "Page": int(page), "Column": column, "Line": int(line),
            "Scan": entry["Scan"], "Printed": native, "Form": rows[-1][2], "Gloss": gloss, "Gloss_From": entry["Gloss_From"], "Relation": relation,
            "Villages": entry["Villages"], "Places": len(sites),
            "Link": f"{chosen}: {link['Same_Word']}" if chosen else loan.get("Borrowed_From", "") if not main else "",
            "Other_Candidates": " | ".join(f"{c['Parameter_ID']} {c['Same_Word']}" for c in candidates.get(key, []) if c["Parameter_ID"] != chosen),
            "Reading": entry["Reading"], "Flags": " ".join(flags), "Remarks": entry["Remarks"]})

        # Spellings that the entry only lists become rows of their own, without villages: the source
        # adds their numbers to those of the headword.
        root = main or key
        for number, item in enumerate(filter(None, entry["Variants"].split(" | ")), 1):
            # ? = marked so in the source, ~ = weakly printed, * = looked at in the page image
            kind, spelling, doubt, seen = re.fullmatch(r"([pva]):(.+?)([?~]?)(\*?)", item).groups()
            spelling = nfc(spelling)
            notes = [QUESTION] if doubt == "?" or "meaning" in flags else []
            if doubt == "~":
                notes.append("weakly printed, the reading is not certain")
            variant_key = f"{source_key}-v{number}"
            tags = [VARIANTS[kind]] + ([] if seen else ["ocr-review"]) + (["uncertain"] if notes or gloss.startswith("perhaps ") else [])
            rows.append([
                LANGUAGE, "", transcribe(spelling), gloss, spelling, "", "; ".join(notes), cite(key), "", "", variant_key,
                f"{SOURCE}:{root}", "", "", " ".join(tags)])
            audit.append({
                "Entry_Key": variant_key, "Status": "installed", "Reason": "listed as another form of the headword",
                "Page": int(page), "Column": column, "Line": int(line), "Scan": entry["Scan"], "Printed": spelling, "Form": rows[-1][2], "Gloss": gloss,
                "Gloss_From": "headword", "Relation": f"variant of {root}", "Villages": "", "Places": 0, "Link": "",
                "Other_Candidates": "", "Reading": "seen" if seen else "read", "Flags": {"?": "doubt", "~": "weak print"}.get(doubt, ""), "Remarks": ""})

    for item in read("missing_pages.csv"):
        audit.append(dict.fromkeys(AUDIT, "") | {
            "Status": "not installed", "Reason": item["Reason"], "Page": int(item["Page"]), "Printed": item["Word"], "Remarks": item["Remark"]})
    return rows, audit


def check(rows: list[list[str]], audit: list[dict]) -> None:
    keys = {row[10] for row in rows}
    if len(keys) != len(rows):
        raise ValueError("repeated Entry_Key")
    variants = {row[10] for row in rows if row[11]}
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 4, 7, 10)):
            raise ValueError(f"incomplete row {row}")
        if row[11] and (row[11] not in keys or row[11] in variants):
            raise ValueError(f"a variant must point to a main form: {row}")
        if any(parent not in keys for parent in filter(None, row[13].split("|"))):
            raise ValueError(f"dangling parent in {row}")
        if sum(map(bool, (row[1], row[11], row[12], row[13]))) > 1:
            raise ValueError(f"more than one kind of link: {row}")
        if any(value != nfc(value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
    if [row[10] for row in rows] != [item["Entry_Key"] for item in audit if item["Status"] == "installed"]:
        raise ValueError("audit and rows differ")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the Telugu dialect dictionary of agriculture")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit = build()
    check(rows, audit)
    entries = read("entries.csv")
    tags = Counter(tag for row in rows for tag in row[14].split() if not tag.startswith("dialect:"))
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "entries": len(entries), "entries_by_kind": dict(sorted(Counter(item["Kind"] for item in entries).items())),
        "listed_variants": len(rows) - len(entries), "installed_rows": len(rows),
        "audit_rows_by_status": dict(sorted(Counter(item["Status"] for item in audit).items())),
        "linked_rows": sum(bool(row[1]) for row in rows), "borrowed_rows": sum(bool(row[12]) for row in rows),
        "rows_with_parent": sum(bool(row[13]) for row in rows), "variant_rows": sum(bool(row[11]) for row in rows),
        "village_tags": sum(tag.startswith("dialect:") for row in rows for tag in row[14].split()),
        "tags": dict(sorted(tags.items())), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        picked = sorted(random.Random(SEED).sample(range(len(rows)), 40))
        write(HERE / "sample.csv", ["Entry_Key", "Scan", "Form", "Gloss", "Native", "Notes", "Etymology", "Tags"],
              ([rows[i][10], audit[i]["Scan"], *(rows[i][j] for j in (2, 3, 4, 6, 9, 14))] for i in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
