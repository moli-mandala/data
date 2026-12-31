#!/usr/bin/env python3
"""Import George A. Grierson, *Bihar Peasant Life* (1885).

Run from the git root (``data/``):

    python data/other/forms/raw_data/grierson_bihar_1885/import_source.py            # dry run
    python data/other/forms/raw_data/grierson_bihar_1885/import_source.py --install  # write outputs

``records.csv`` has one line for every mention of a Bihari word that the book gives a meaning to:
the word in Devanagari as printed, its meaning, the places named beside it, Turner's number, and
for a learned loan the sound that shows it.
``places.csv`` explains the codes of the places, ``corrections.csv`` lists the misprints corrected.
See README.md for the policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]  # the git root (data/)
STEM = "20261231-grierson-bihar"
KEY = "grierson1885bihar"
LANGUAGE = "Bi"

#: the scan the text was read from; it is not stored in this repository
SCANS = [
    {"url": "https://archive.org/details/cu31924072688025",
     "sha1": "13f983be2cd86c69fb1deada2fde051247c38363"},
]
FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes",
               "Source", "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key",
               "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
AUDIT_FIELDS = ["Record", "Page", "Status", "Entry_Key", "Native", "Form", "Localities",
                "Link_Status", "Link", "Link_Basis", "Loan_Sign", "Candidates", "Tags"]
SAMPLE_SEED = "grierson-bihar-2026-12-31"
SAMPLE_SIZE = 20
#: earlier draws, each compared with the page images; every error class was fixed before the next
SAMPLE_HISTORY: list[dict] = []

ROMAN_ONLY = "Printed in roman letters only."
#: the alphabetical lists of plants, crop diseases, weeds, fodder and food. A word stands there in
#: its own entry and again where another entry refers to it ("x,—see y")
LISTS = {"1073", "1074", "1075", "1183", "1272"}

# ---- transliteration

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ", "च": "c", "छ": "ch", "ज": "j", "झ": "jh",
    "ञ": "ñ", "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r",
    "ल": "l", "व": "w", "श": "ś", "ष": "ṣ", "स": "s", "ह": "h"}
FLAPS = {"ड": "ṛ", "ढ": "ṛh"}
VOWELS = {"अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ए": "e", "ऎ": "ĕ",
          "ऐ": "ai", "ओ": "o", "ऒ": "ŏ", "औ": "au"}
SIGNS = {"ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "े": "e", "ॆ": "ĕ", "ै": "ai",
         "ो": "o", "ॊ": "ŏ", "ौ": "au", "ृ": "r̥"}
NUKTA, VIRAMA, CANDRABINDU = "\u093c", "\u094d", "\u0901"
#: Grierson's small circle after a consonant: its vowel is hardly heard
WEAK = "॰"
#: his sign after the last consonant of a word: its vowel is heard
FULL = "ऽ"
#: written with an h after them these would read as aspirates
ASPIRABLE = {"k", "g", "c", "j", "ṭ", "ḍ", "ṛ", "t", "d", "n", "p", "b", "m", "l", "w"}


def transliterate(native: str) -> str:
    """The word in the letters of Turner's dictionary, which cites this book.

    A consonant has no vowel at the end of a word and before the small circle, which Turner writes
    as a raised a only before h (kakᵃhā).
    """
    text = unicodedata.normalize("NFD", native)
    out: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        index += 1
        following = text[index] if index < len(text) else ""
        if char in CONSONANTS:
            letter = CONSONANTS[char]
            if following == NUKTA:
                letter = FLAPS[char]
                index += 1
                following = text[index] if index < len(text) else ""
            out.append(letter)
            if following in SIGNS:
                out.append(SIGNS[following])
                index += 1
            elif following in (VIRAMA, WEAK) and following:
                index += 1
                if following == WEAK and letter in ASPIRABLE and text[index:index + 1] == "ह":
                    out.append("ᵃ")
            elif following not in ("", " "):
                out.append("a")
        elif char in VOWELS:
            out.append(VOWELS[char])
        elif char == CANDRABINDU:
            out[-1] += "\u0303"
        elif char in (WEAK, FULL):  # after a vowel sign the circle marks that vowel as weak
            continue
        elif char == " ":
            out.append(char)
        else:
            raise ValueError(f"{native}: no transliteration for {char!r}")
    return unicodedata.normalize("NFC", "".join(out))


# ---- tables

def table(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def dialect_tags() -> dict[str, str]:
    """The registered dialect tag of each place code, in the order of places.csv."""
    with (ROOT / "cldf/dialects.csv").open(encoding="utf-8", newline="") as handle:
        registry = {row["ID"]: row["Tag"] for row in csv.DictReader(handle)}
    return {row["Code"]: registry[row["Dialect_ID"]] for row in table("places.csv")}


# ---- rows

def locator(record: dict) -> str:
    section = record["Section"]
    if section.startswith("A"):
        return f"{KEY}[appendix, p. {record['Page']}, no. {section[1:]}]"
    addenda = ", addenda" * bool(record["Addenda"])
    return f"{KEY}[p. {record['Page']}, § {section}{addenda}]"


def statements(mentions: list[dict]) -> list[dict]:
    """The mentions that say where a word was noted.

    In an alphabetical list a mention without a place is a cross-reference when the same list also
    gives the word with its places.
    """
    placed = {record["Section"] for record in mentions if record["Localities"]} & LISTS
    return [record for record in mentions
            if record["Localities"] or record["Section"] not in placed]


def notes(mentions: list[dict], names: dict[str, str]) -> str:
    """What the print says of the word besides its meaning and the places where it was noted."""
    parts = [record["Remark"] for record in mentions if record["Remark"]]
    mentions = statements(mentions)
    general = any(not record["Localities"] for record in mentions)
    for record in mentions:
        codes = record["Localities"].split()
        absent = [names[code[1:]] for code in codes if code.startswith("!")]
        if absent:
            parts.append(f"Not in {' and '.join(absent)} (§ {record['Section']}).")
        if "X" in codes and not general:
            parts.append(f"General outside the places for which § {record['Section']} gives other "
                         "words.")
    return " ".join(dict.fromkeys(parts))


def places(mentions: list[dict], tags: dict[str, str]) -> list[str]:
    """The places of a word, or none when it is also mentioned as a general one."""
    codes: set[str] = set()
    for record in statements(mentions):
        own = {code for code in record["Localities"].split() if not code.startswith("!")}
        if not own or "X" in own:
            return []
        codes |= own
    return [tag for code, tag in tags.items() if code in codes]


def link_status(record: dict) -> str:
    if record["CDIAL"]:
        return "borrowed" if record["Loan_Sign"] else "inherited"
    if record["CDIAL_Basis"] == "ambiguous":
        return "ambiguous"
    return "candidates_not_accepted" if record["CDIAL_Candidates"] else "unmatched"


def build() -> tuple[list[dict], list[dict]]:
    tags = dialect_tags()
    names = {row["Code"]: row["Name"] for row in table("places.csv")}
    words: dict[tuple[str, str], list[dict]] = {}
    for record in table("records.csv"):
        words.setdefault((record["Native"], record["Gloss"]), []).append(record)

    forms, audit = [], []
    for (native, gloss), mentions in words.items():
        first = mentions[0]
        assert len({(row["CDIAL"], row["CDIAL_Basis"], row["Loan_Sign"])
                    for row in mentions}) == 1, first
        entry_key = f"{KEY}:{first['Record']}"
        roman_only = any(record["Remark"] == ROMAN_ONLY for record in mentions)
        form = dict.fromkeys(FORM_FIELDS, "") | {
            "Language_ID": LANGUAGE,
            "Parameter_ID": "" if first["Loan_Sign"] else first["CDIAL"],
            "Borrowed_From_Key": f"id:{first['CDIAL']}" if first["Loan_Sign"] else "",
            "Form": transliterate(native), "Gloss": gloss,
            "Native": "" if roman_only else native, "Notes": notes(mentions, names),
            "Source": ";".join(dict.fromkeys(map(locator, mentions))),
            "Entry_Key": entry_key, "Tags": " ".join(places(mentions, tags))}
        forms.append(form)
        for record in mentions:
            audit.append({
                "Record": record["Record"], "Page": record["Page"],
                "Status": "installed" if record is first else "merged_into_first_mention",
                "Entry_Key": entry_key, "Native": native, "Form": form["Form"],
                "Localities": record["Localities"], "Link_Status": link_status(record),
                "Link": record["CDIAL"], "Link_Basis": record["CDIAL_Basis"],
                "Loan_Sign": record["Loan_Sign"], "Candidates": record["CDIAL_Candidates"],
                "Tags": form["Tags"]})
    order = {record["Record"]: index for index, record in enumerate(table("records.csv"))}
    audit.sort(key=lambda row: order[row["Record"]])
    return forms, audit


# ---- outputs

def seeded_sample(audit: list[dict]) -> list[dict]:
    pool = [row for row in audit if row["Status"] == "installed"]
    return sorted(pool, key=lambda row: hashlib.sha256(
        f"{SAMPLE_SEED}:{row['Record']}".encode()).hexdigest())[:SAMPLE_SIZE]


def summary(forms: list[dict], audit: list[dict]) -> dict:
    installed = [row for row in audit if row["Status"] == "installed"]
    return {
        "records": len(audit),
        "audit_statuses": dict(Counter(row["Status"] for row in audit).most_common()),
        "form_count": len(forms),
        "different_words": len({form["Form"] for form in forms}),
        "rows_with_places": sum(1 for form in forms if form["Tags"]),
        "link_statuses": dict(Counter(row["Link_Status"] for row in installed).most_common()),
        "link_bases": dict(Counter(row["Link_Basis"] for row in installed
                                   if row["Link"]).most_common()),
        "cdial_entries": len({row["Link"] for row in installed if row["Link"]}),
        "corrections": len(table("corrections.csv")),
        "rows_by_place": dict(Counter(tag.split(":")[2] for form in forms
                                      for tag in form["Tags"].split()).most_common()),
    }


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n",
                                extrasaction="ignore")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def write_sample(sample: list[dict], forms: list[dict]) -> None:
    review = HERE / "sample-review.csv"
    verdicts = {row["Record"]: row for row in table(review.name)} if review.exists() else {}
    by_key = {form["Entry_Key"]: form for form in forms}
    rows = []
    for row in sample:
        form = by_key[row["Entry_Key"]]
        rows.append({
            "Record": row["Record"], "Source": form["Source"], "Native": form["Native"],
            "Form": form["Form"], "Gloss": form["Gloss"], "Notes": form["Notes"],
            "Tags": form["Tags"], "Link_Status": row["Link_Status"], "Link": row["Link"],
            "Link_Basis": row["Link_Basis"],
            "Material_Error": verdicts.get(row["Record"], {}).get("Material_Error", "unreviewed"),
            "Review_Note": verdicts.get(row["Record"], {}).get("Review_Note", "")})
    write_csv(HERE / "sample.csv", list(rows[0]), rows)


def write_manifest(stats: dict, sample: list[dict]) -> None:
    review = HERE / "sample-review.csv"
    verdicts = {row["Record"]: row for row in table(review.name)} if review.exists() else {}
    manifest = {
        "source_id": KEY,
        "bibliography": ("Grierson, George Abraham. 1885. Bihar Peasant Life: Being a Discursive "
                         "Catalogue of the Surroundings of the People of That Province. Calcutta: "
                         "Bengal Secretariat Press."),
        "edition": "first edition, read from page images of one copy (Cornell University Library)",
        "scans": SCANS,
        "licence": "public domain (published 1885, author died 1941)",
        "redistributed": "the words, their meanings and places; no running text and no page images",
        "scope": {
            "included": "pp. 1–431, the appendix (pp. i–xvii), and the addenda and corrections "
                        "printed before p. 1",
            "excluded": ["words inside proverbs, verses and oaths",
                         "repeated mentions of a word in the same passage",
                         "the index and the plates, which have no further words"],
        },
        "counts": stats,
        "seeded_sample": {
            "seed": SAMPLE_SEED, "size": len(sample),
            "material_errors": sum(1 for row in sample
                                   if verdicts.get(row["Record"], {}).get(
                                       "Material_Error") == "yes"),
            "records": [row["Record"] for row in sample]},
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
        sample = seeded_sample(audit)
        write_sample(sample, forms)
        write_manifest(stats, sample)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
