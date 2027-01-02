"""Build the source file of Caughley's Chepang dictionary of 2000.

    uv run python data/other/forms/raw_data/caughley_2000/import_source.py --install

Offline.  The text is that of the STEDT database in Berkeley, which has the whole dictionary; README.md
tells how it was fetched and read.  The tables beside this file:

stedt.csv         STEDT's list: its record number, the form, the meaning, the word class and STEDT's numbers
                  for the roots of Tibeto-Burman in the form (Roots, which are not installed)
corrections.csv   typing slips of that text.  From stands exactly once in the named column
origins.csv       what the dictionary says about a word's origin (Remark, as it stands in the meaning) and the
                  same in plain words, for the column Etymology
alternatives.csv  the forms of an entry that gives several with a stroke (na.gərʔ.pa/ma), written out; the
                  first is the main form.  Meaning only where the forms differ in it
meanings.csv      meanings written by hand, where the rules of glosses.py would go wrong
same.csv          entries that the dictionary gives again under another part of a compound.  They are joined with
                  the fuller entry; Also_Given_As is their meaning where it adds something
links.csv         the words' origins.  Kind: borrowed (Target is the source word, Lender the language, or the chain
                  of languages; without a Target the source word is nowhere in Jambu) or made of (Target names the
                  words that it is made of).  Word is the word of the Target with its meaning, Source who says so:
                  the dictionary, or Claude, or both where the dictionary names only the language

The Target of a link is a record number of this dictionary, the key of another source (turner1931:…,
platts1884:…, hale1973nepal:…) or id: with an entry of CDIAL.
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
sys.path[:0] = [str(ROOT), str(HERE)]

from dialects import dialect_tag  # noqa: E402
from glosses import DIALECTS, meaning  # noqa: E402

STEM = "20270102-caughley-chepang"
SOURCE = "caughley2000chepang"
LANGUAGE = "Chepang"
SEED = 2000
INPUTS = ("stedt.csv", "corrections.csv", "origins.csv", "alternatives.csv", "meanings.csv", "same.csv", "links.csv")
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags", "Link_Source",
]
AUDIT = ["Record", "Form", "Gloss", "Class", "Status", "Link"]
LEFT_OUT = {"479536": "its vowel cannot be read in STEDT's text (krən-.j?k-)"}
# The dictionary's word classes; a digit after one tells homonyms apart.
CLASSES = {
    "n": "noun", "nb": "noun", "nn": "noun proper-noun", "nk": "noun kinship", "nkb": "noun kinship", "nt": "noun temporal",
    "ntb": "noun temporal", "nbt": "noun temporal", "nl": "noun spatial", "nbl": "noun spatial", "nm": "num", "nmb": "num",
    "nct": "num", "nmcl": "classifier", "nms": "noun", "adjn": "noun", "advn": "noun", "an": "noun", "m": "noun", "": "noun",
    "a": "adj", "adj": "adj", "adv": "adv", "advb": "adv", "ao": "adv", "onom": "onomatopoeia adv", "excl": "interj", "pn": "pron",
    "vt": "verb tr", "vi": "verb intr", "vit": "verb tr intr", "v": "verb", "va": "verb", "vab": "verb", "vr": "verb", "vrb": "verb",
    "vai": "verb intr", "vri": "verb intr", "vir": "verb intr", "vat": "verb tr", "vrt": "verb tr",
}
SHAPE = re.compile(r"-?[a-zəŋʔ]+(?:[-. ][a-zəŋʔ]+)*-?")  # a form, once the brackets around its optional parts are gone


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def table(name: str, column: str) -> dict[str, str]:
    lines = read(name)
    found = {item["Record"]: item[column] for item in lines}
    if len(found) != len(lines):
        raise ValueError(f"{name} names a record twice")
    return found


def address(record: str) -> str:
    return f"{SOURCE}:{record}"


def cite(record: str) -> str:
    return f"{SOURCE}[STEDT record {record}]"


def correct(entries: dict[str, dict]) -> None:
    for item in read("corrections.csv"):
        text = entries[item["Record"]][item["Column"]]
        if text.count(item["From"]) != 1:
            raise ValueError(f"{item['From']!r} does not stand once in {text!r}")
        entries[item["Record"]][item["Column"]] = text.replace(item["From"], item["To"])


def classes(entry: dict) -> list[str]:
    """The tags of an entry's word class."""
    kind = re.sub(r"[\d. ]", "", entry["Class"])
    if kind == "fn":  # a grammatical morpheme
        return ["suffix" if entry["Form"].startswith("-") else "prefix" if entry["Form"].endswith("-") else "part"]
    return CLASSES[kind].split()


def describe(link: dict) -> str:
    """The audit's line for a link."""
    what = [link["Target"], f"({link['Word']})" * bool(link["Word"])]
    text = {"borrowed": f"borrowed from {link['Lender'].replace(' ', ' from ')}", "made of": "made of"}[link["Kind"]]
    return " ".join(filter(None, ["perhaps" * bool(link["Uncertain"]), text + ":" * (link["Kind"] == "borrowed" and any(what)), *what]))


def target(name: str) -> str:
    return address(name) if name.isdigit() else name


def build() -> tuple[list[list[str]], list[dict]]:
    entries = {item["Record"]: item for item in read("stedt.csv")}
    raw = {record: dict(item) for record, item in entries.items()}
    correct(entries)
    origins = {item["Record"]: item for item in read("origins.csv")}
    by_hand, same = table("meanings.csv", "Meaning"), table("same.csv", "Same_As")
    also, links = table("same.csv", "Also_Given_As"), {item["Record"]: item for item in read("links.csv")}
    forms: dict[str, list[tuple[str, str]]] = {}
    for item in read("alternatives.csv"):
        forms.setdefault(item["Record"], []).append((item["Form"], item["Meaning"]))
    again: dict[str, list[str]] = {}
    for record, other in same.items():
        again.setdefault(other, []).append(record)
    rows, audit = [], []
    for record, entry in entries.items():
        link = links.get(record)
        status = f"left out: {LEFT_OUT[record]}" if record in LEFT_OUT else f"given again: {same[record]}" if record in same else "installed"
        audit.append({**{name: raw[record][name] for name in ("Record", "Form", "Gloss", "Class")},
                      "Status": status, "Link": describe(link) if link else ""})
        if status != "installed":
            continue
        gloss, notes = entry["Gloss"], []
        if origin := origins.get(record) or next((origins[other] for other in again.get(record, []) if other in origins), None):
            if record in origins and gloss.count(origin["Remark"]) != 1:
                raise ValueError(f"no {origin['Remark']!r} in {gloss!r}")
            gloss = re.sub(r"^ | $|(?<= ) |(?<=\() | (?=[,;)])", "", gloss.replace(origin["Remark"], "") if record in origins else gloss)
        text, dialects, remarks = meaning(gloss.strip(" ,;"), re.sub(r"[\d ]", "", entry["Class"]))
        text = by_hand.get(record, text)
        for other in again.get(record, []):  # a dialect mark that only the other entry has
            dialects += [mark for mark in DIALECTS if f"({mark})" in entries[other]["Gloss"] and mark not in dialects]
        form = entry["Form"].strip()
        if form.startswith("(-)"):
            form, notes = form[3:], ["can be joined to the word before it"]
        elif form.endswith("(-)"):
            form, notes = form[:-3], ["can be joined to the word after it"]
        notes += remarks + [f"also given as “{also[other]}”" for other in again.get(record, []) if also[other]]
        tags = list(dict.fromkeys(tag for one in [record, *again.get(record, [])] for tag in classes(entries[one])))
        if "verb" in tags and not text.startswith("to "):
            tags.append("adj")  # 'hot', 'free, at ease': what English says with an adjective
        tags += ["archaic"] * ("(archaic" in text and ";" not in text) + ["vulgar"] * ("(obscene)" in text)
        donor = made_of = source = ""
        if link:
            source = link["Source"]
            if link["Kind"] == "made of":
                made_of = "|".join(map(target, link["Target"].split()))
            elif link["Target"]:
                donor = target(link["Target"])
            tags += ["loanword", *(f"loan:{name}" for name in link["Lender"].split())] * bool(link["Lender"])
            tags += ["uncertain"] * bool(link["Uncertain"])
        if "dialect)" not in text:  # where only one of the meanings belongs to a dialect, the meaning says so
            tags += [dialect_tag(LANGUAGE, *DIALECTS[mark]) for mark in dialects]
        cited = ";".join(map(cite, [record, *again.get(record, [])]))
        for number, (spelled, own) in enumerate(forms.get(record, [(form, "")]), 1):
            first = number == 1
            rows.append([
                LANGUAGE, "", spelled, own or text, "", "", "; ".join(notes), cited, "", origin["Etymology"] if origin else "",
                address(record) + f":{number}" * (not first), address(record) * (not first), donor * first, made_of * first,
                " ".join(tags), source * first])
    installed = {item["Record"] for item in audit if item["Status"] == "installed"}
    for name, records in {"links": links, "same": again, "alternatives": forms, "origins": {same.get(key, key) for key in origins}}.items():
        if unknown := set(records) - installed:
            raise ValueError(f"{name}.csv names records that are not installed: {sorted(unknown)}")
    return rows, audit


def check(rows: list[list[str]], audit: list[dict]) -> None:
    keys = [row[10] for row in rows]
    known = set(keys)
    if len(known) != len(keys):
        raise ValueError(f"repeated Entry_Key {[key for key, n in Counter(keys).items() if n > 1]}")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 7, 10, 14)):
            raise ValueError(f"incomplete row {row}")
        if bool(row[15]) != any((row[12], row[13])):
            raise ValueError(f"a link without its source, or a source without a link: {row}")
        if sum(map(bool, (row[11], row[12], row[13]))) > 1:
            raise ValueError(f"a word is borrowed, made of others or another form (which takes the link of its main form): {row}")
        others = [other for other in [row[11], row[12], *row[13].split("|")] if other.startswith(SOURCE)]
        if row[10] in others or set(others) - known:
            raise ValueError(f"leads to itself or to a missing word: {row}")
        if not SHAPE.fullmatch(re.sub(r"\(([^()]+)\)", r"\1", row[2])):
            raise ValueError(f"odd letters in {row}")
        if any(value != unicodedata.normalize("NFC", value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
        if row[3].count("(") != row[3].count(")") or re.search(r"[<>{}|]|\bsp\.|\b(?:esp|usu|lit|ch|ext|gen|met|arch|myth)\.", row[3]):
            raise ValueError(f"an abbreviation or a loose bracket in the meaning: {row}")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Caughley's Chepang dictionary of 2000")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit = build()
    check(rows, audit)
    tags = Counter(tag for row in rows for tag in row[14].split())
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "records": len(audit), "records_by_status": dict(Counter(item["Status"].split(":")[0] for item in audit)),
        "corrections": len(read("corrections.csv")), "meanings_by_hand": len(read("meanings.csv")),
        "installed_rows": len(rows), "other_forms_of_a_word": sum(bool(row[11]) for row in rows),
        "remarks_on_origins": len(read("origins.csv")), "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": tags["loanword"], "linked_loans": sum(bool(row[12]) for row in rows), "uncertain_rows": tags["uncertain"],
        "dialect_words": {name: tags[dialect_tag(LANGUAGE, code, name)] for code, name in DIALECTS.values()}, "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        picked = sorted(random.Random(SEED).sample(rows, 50), key=rows.index)
        write(HERE / "sample.csv", ["Entry_Key", "Form", "Gloss", "Notes", "Etymology", "Tags"],
              ([row[i] for i in (10, 2, 3, 6, 9, 14)] for row in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
