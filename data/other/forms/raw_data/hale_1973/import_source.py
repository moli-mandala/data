"""Build the source file of SIL's word lists of thirteen languages of Nepal (Hale 1973, Part IV).

    uv run python data/other/forms/raw_data/hale_1973/import_source.py --install

Offline.  The book was read from the scan at archive.org; README.md tells how.  Its lists stand in
tables beside this file:

cells.csv     the lists as printed: a line for each heading, a column for each language
notes.csv     the footnotes, each with the words that carry its number
words.csv     a line for each word of the lists: the page, the word as printed, its spelling, meaning,
              tags and remarks; whether it is the stem of another word, or was given already elsewhere
              in the book with the same meaning
left_out.csv  words of the book that are not taken over, with the reason
links.csv     the words' origins: an entry of CDIAL with a word that shows it; for a loan the source
              word and the language; or the words that a word is made of

A word's key is ``section:number:language:place in the cell``, such as ``XII.B:6:Kham:1``.  A place
with an n is a word that only a footnote has, one with an s the stem of a Newari word.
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
sys.path[:0] = [str(ROOT)]

from dialects import dialect_tag  # noqa: E402

STEM = "20270101-hale-1973"
SOURCE = "hale1973nepal"
SEED = 1973
INPUTS = ("cells.csv", "notes.csv", "words.csv", "left_out.csv", "links.csv")
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags",
]
AUDIT = ["Entry_Key", "Page", "Printed", "Status", "Link"]
# The book's name of each language: Jambu's language, and the village of the list (pp. 12-32).  The
# book does not say whose Nepali it gives, nor which village of Dolpa the Kaike list comes from.
LANGUAGES = {
    "Nepali": ("N", None), "Gurung": ("Gurung", ("gurung_ghachok", "Ghachok")),
    "Tamang": ("WesternTamang", ("western_tamang_sahugaun", "Sahugaun")),
    "Thakali": ("Ths", ("thakali_tukuche", "Tukuche")),
    "Magar": ("EasternMagar", ("eastern_magar_yanchok", "Yanchok")),
    "Kham": ("Kjl", ("kham_taka", "Taka")), "Kaike": ("Kaike", None),
    "Jirel": ("Jirel", ("jirel_jiri", "Jiri")),
    "Sherpa": ("SoluKhumbuSherpa", ("sherpa_phaphlu", "Phaphlu")),
    "Sunwar": ("Sunwar", ("sunwar_sabra", "Sabra")),
    "Khaling": ("Khaling", ("khaling_khastap", "Khastap")),
    "Newari": ("New", ("newari_kathmandu", "Kathmandu")),
    "Chepang": ("Chepang", ("chepang_maiserang", "Maiserang")),
}
# The signs of the lists: letters, length, the tick below a nasal vowel, the plus sign below a vowel
# of Kaike, glottal stop and tone.
LETTERS = re.compile(r"[a-zA-Zāēīōūčǰšž̩̟:'?.+()-]+(?: [a-zA-Zāēīōūčǰšž̩̟:'?.+()-]+)*")


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def address(key: str) -> str:
    return f"{SOURCE}:{key}"


def cite(item: dict) -> str:
    section, number = item["Key"].split(":")[:2]
    return f"{SOURCE}[p. {item['Page']}, {section.replace('App', 'App. A')}.{number}]"


def describe(link: dict) -> str:
    """The audit's line for a link."""
    doubt = "perhaps " * bool(link["Uncertain"])
    if link["Derived_From"]:
        return f"{doubt}made of {link['Derived_From'].replace(' ', ' and ')}"
    if link["Lender"]:
        source = f": {link['Borrowed_From']}, {link['Same_Word']}" if link["Borrowed_From"] else ""
        return f"{doubt}borrowed from {link['Lender']}{source}"
    return f"{doubt}{link['Parameter_ID']}: {link['Same_Word']}"


def parents(link: dict) -> str:
    """The words that a word is made of: keys of this book, or addresses such as id:13917."""
    return "|".join(part if part.startswith("id:") else address(part) for part in link["Derived_From"].split())


def build() -> tuple[list[list[str]], list[dict]]:
    words, links = read("words.csv"), {item["Key"]: item for item in read("links.csv")}
    again: dict[str, list[dict]] = {}  # the further places of a word
    for item in words:
        if item["Same_As"]:
            again.setdefault(item["Same_As"], []).append(item)
    rows, audit = [], []
    for item in words:
        link = links.get(item["Key"])
        audit.append({
            "Entry_Key": address(item["Key"]), "Page": item["Page"], "Printed": item["Printed"],
            "Status": f"installed with {address(item['Same_As'])}" if item["Same_As"] else "installed",
            "Link": describe(link) if link else ""})
        if item["Same_As"]:
            continue
        language, village = LANGUAGES[item["Key"].split(":")[2]]
        tags = item["Tags"].split()
        etymon = donor = made_of = ""
        if link:
            etymon, donor, made_of = link["Parameter_ID"], link["Borrowed_From"], parents(link)
            tags += ["loanword", f"loan:{link['Lender']}"] * bool(link["Lender"]) + ["uncertain"] * bool(link["Uncertain"])
        if village:
            tags.append(dialect_tag(language, *village))
        rows.append([
            language, etymon, item["Form"], item["Meaning"], "", "", item["Remarks"],
            ";".join(cite(place) for place in [item, *again.get(item["Key"], [])]), "", "", address(item["Key"]),
            address(item["Stem_Of"]) if item["Stem_Of"] else "", donor, made_of, " ".join(tags)])
    audit += [{"Entry_Key": address(item["Key"]), "Page": item["Page"], "Printed": item["Printed"],
               "Status": f"left out: {item['Reason']}", "Link": ""} for item in read("left_out.csv")]
    if unknown := set(links) - {item["Key"] for item in words if not item["Same_As"]}:
        raise ValueError(f"links to missing rows: {sorted(unknown)}")
    return rows, audit


def check(rows: list[list[str]], audit: list[dict]) -> None:
    keys = [row[10] for row in rows]
    if len(set(keys)) != len(keys) or len({item["Entry_Key"] for item in audit}) != len(audit):
        raise ValueError(f"repeated Entry_Key {[key for key, n in Counter(keys).items() if n > 1]}")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 7, 10)):
            raise ValueError(f"incomplete row {row}")
        if sum(map(bool, (row[1], row[11], row[12], row[13]))) > 1:
            raise ValueError(f"a word is inherited, borrowed, made of others or a stem (which takes the link of its main form): {row}")
        others = [other for other in [row[11], *row[13].split("|")] if other.startswith(SOURCE)]
        if row[10] in others or set(others) - set(keys):
            raise ValueError(f"leads to itself or to a missing word: {row}")
        if not LETTERS.fullmatch(row[2]):
            raise ValueError(f"odd letters in {row}")
        if any(value != unicodedata.normalize("NFC", value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
    if sorted(keys) != sorted(item["Entry_Key"] for item in audit if item["Status"] == "installed"):
        raise ValueError("audit and rows differ")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Hale 1973, Part IV")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit = build()
    check(rows, audit)
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "headings": len(read("cells.csv")), "footnotes": len(read("notes.csv")),
        "words_by_status": dict(Counter(re.sub(r" with .*|: .*", "", item["Status"]) for item in audit)),
        "installed_rows": len(rows), "rows_by_language": dict(Counter(row[0] for row in rows)),
        "stem_rows": sum(bool(row[11]) for row in rows), "inherited_rows": sum(bool(row[1]) for row in rows),
        "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": sum("loanword" in row[14].split() for row in rows), "linked_loans": sum(bool(row[12]) for row in rows),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        chance, picked = random.Random(SEED), []
        for language, _ in LANGUAGES.values():  # five words of every language
            picked += sorted(chance.sample([row for row in rows if row[0] == language], 5), key=rows.index)
        write(HERE / "sample.csv", ["Entry_Key", "Form", "Gloss", "Notes", "Source", "Tags"],
              ([row[i] for i in (10, 2, 3, 6, 7, 14)] for row in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
