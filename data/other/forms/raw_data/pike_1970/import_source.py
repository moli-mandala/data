"""Build the source file of the word lists in SIL's report on tones of 1970 (Hale and Pike, Part II).

    uv run python data/other/forms/raw_data/pike_1970/import_source.py --install

Offline.  The report was read from the scan at archive.org; README.md tells how.  Its lists stand in
tables beside this file:

cells.csv      the lists as printed: a line for each heading, a column for each language with its page.
               // is the end of a line inside a cell.  Three lines without a heading hold the last words of
               lists that run past the last heading
words.csv      a line for each word of the lists: the page, the word as printed, its spelling, meaning,
               tags and remarks; whether it is another form of a word beside it, or the same word as in
               SIL's book of 1973 (or as elsewhere in this report)
left_out.csv   words of the report that are not taken over, with the reason
links.csv      the words' origins.  Kind: borrowed (Target is the source word, Lender the language, or
               the chain of languages) or made of (Target names the words that it is made of).  Word is
               the word of a dictionary that shows the origin, Source the version of Claude that found it
old-forms.csv  the 140 old forms of Pittman and Glover (pp. 14-22).  They are not installed

A word's key is ``section:number:language:place in the cell``, such as ``SW:24:Sunwar:1``.  The Target
of a link is such a key, the key of another source (hale1973nepal:…, turner1931:…, platts1884:…) or id:
with an entry of CDIAL or a record of data/other/params.

A word that the book of 1973 has too gets no row here: its row there cites both books, and its links
stand there.  So the importer of hale_1973 reads words.csv as well.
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

STEM = "20270102-pike-1970"
SOURCE = "pike1970tone"
BOOK_OF_1973 = "hale1973nepal"
SEED = 1970
INPUTS = ("cells.csv", "words.csv", "left_out.csv", "links.csv", "old-forms.csv")
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags", "Link_Source",
]
ELSEWHERE = ("id:", "turner1931:", "platts1884:", f"{BOOK_OF_1973}:")  # targets that are no words of this report
AUDIT = ["Entry_Key", "Page", "Printed", "Status", "Link"]
# The report names no villages.  The linguists at the head of its lists made those of 1973 too, and the two
# speakers that it names (Gurung and Tamang) are the same, so the villages are those of that book (pp. 12-32).
LANGUAGES = {
    "Gurung": ("Gurung", ("gurung_ghachok", "Ghachok")),
    "Tamang": ("WesternTamang", ("western_tamang_sahugaun", "Sahugaun")),
    "Thakali": ("Ths", ("thakali_tukuche", "Tukuche")),
    "Chepang": ("Chepang", ("chepang_maiserang", "Maiserang")),
    "Newari": ("New", ("newari_kathmandu", "Kathmandu")),
    "Sunwar": ("Sunwar", ("sunwar_sabra", "Sabra")),
    "Sherpa": ("SoluKhumbuSherpa", ("sherpa_phaphlu", "Phaphlu")),
}
SECTIONS = {
    "SW": "Swadesh list", "BODY": "Body", "ANIM": "Animals", "PLANT": "Plants", "TIME": "Time", "HOUSE": "House",
    "FOOD": "Food", "TOOL": "Tools", "NUM": "Numbers", "EMO": "Emotions", "ROLE": "Role", "HUM": "Human",
    "MAT": "Matter", "SPACE": "Space",
}
# The signs of the lists: letters, and the marks of length, tone, stress, nasal vowels and glottal stop.
LETTERS = re.compile(r"[a-zA-Z:;,.'\"=?()-]+(?: [a-zA-Z:;,.'\"=?()-]+)*")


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
    return f"{SOURCE}[p. {item['Page']}, {SECTIONS[section]} {number}]"


def describe(link: dict) -> str:
    """The audit's line for a link."""
    what = [link["Target"], f"({link['Word']})" * bool(link["Word"])]
    text = {"borrowed": f"borrowed from {link['Lender'].replace(' ', ' from ')}", "made of": "made of"}[link["Kind"]]
    return " ".join(filter(None, ["perhaps" * bool(link["Uncertain"]), text + ":" * (link["Kind"] == "borrowed" and any(what)), *what]))


def target(name: str) -> str:
    return name if name.startswith(ELSEWHERE) else address(name)


def build() -> tuple[list[list[str]], list[dict]]:
    words, links = read("words.csv"), {item["Key"]: item for item in read("links.csv")}
    again: dict[str, list[dict]] = {}  # the further places of a word in this report
    for item in words:
        if item["Same_As"] and not item["Same_As"].startswith(f"{BOOK_OF_1973}:"):
            again.setdefault(item["Same_As"], []).append(item)
    rows, audit = [], []
    for item in words:
        link, same = links.get(item["Key"]), item["Same_As"]
        status = "installed"
        if same:
            status = f"in the book of 1973: {same}" if same.startswith(f"{BOOK_OF_1973}:") else f"given already: {address(same)}"
        audit.append({"Entry_Key": address(item["Key"]), "Page": item["Page"], "Printed": item["Printed"],
                      "Status": status, "Link": describe(link) if link else ""})
        if same:
            continue
        language, village = LANGUAGES[item["Key"].split(":")[2]]
        tags, notes, donor, made_of, source = item["Tags"].split(), item["Remarks"], "", "", ""
        if link:
            source = link["Source"]
            if link["Kind"] == "made of":
                made_of = "|".join(map(target, link["Target"].split()))
            elif link["Target"]:
                donor = target(link["Target"])
            else:  # the word that it comes from is nowhere in Jambu: a tag and a remark, and no link
                source = ""
                notes = "; ".join(filter(None, [notes, f"from {link['Word']}" * bool(link["Word"])]))
            tags += ["loanword", *(f"loan:{name}" for name in link["Lender"].split())] * bool(link["Lender"])
            tags += ["uncertain"] * bool(link["Uncertain"])
        tags.append(dialect_tag(language, *village))
        rows.append([
            language, "", item["Form"], item["Meaning"], "", "", notes,
            ";".join(cite(place) for place in [item, *again.get(item["Key"], [])]), "", "", address(item["Key"]),
            address(item["Form_Of"]) if item["Form_Of"] else "", donor, made_of, " ".join(tags), source])
    audit += [{"Entry_Key": address(item["Key"]), "Page": item["Page"], "Printed": item["Printed"],
               "Status": f"left out: {item['Reason']}", "Link": ""} for item in read("left_out.csv")]
    if unknown := set(links) - {item["Key"] for item in words if not item["Same_As"]}:
        raise ValueError(f"links of missing rows: {sorted(unknown)}")
    return rows, audit


def check(rows: list[list[str]], audit: list[dict]) -> None:
    keys = [row[10] for row in rows]
    known = set(keys)
    with (HERE.parent / "hale_1973/words.csv").open(encoding="utf-8", newline="") as stream:
        other = {f"{BOOK_OF_1973}:{item['Key']}" for item in csv.DictReader(stream) if not item["Same_As"]}
    if len(known) != len(keys) or len({item["Entry_Key"] for item in audit}) != len(audit):
        raise ValueError(f"repeated Entry_Key {[key for key, n in Counter(keys).items() if n > 1]}")
    if lost := {item["Status"] for item in audit if item["Status"].startswith("in the book") and item["Status"].split(": ", 1)[1] not in other}:
        raise ValueError(f"the book of 1973 has no row for {sorted(lost)}")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 7, 10)):
            raise ValueError(f"incomplete row {row}")
        if bool(row[15]) != any((row[12], row[13])):
            raise ValueError(f"a link without its source, or a source without a link: {row}")
        if sum(map(bool, (row[11], row[12], row[13]))) > 1:
            raise ValueError(f"a word is borrowed, made of others or another form (which takes the link of its main form): {row}")
        others = [other_word for other_word in [row[11], row[12], *row[13].split("|")] if other_word.startswith((SOURCE, BOOK_OF_1973))]
        if row[10] in others or set(others) - known - other:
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
    parser = argparse.ArgumentParser(description="Import Hale and Pike 1970, Part II")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit = build()
    check(rows, audit)
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "lines": len(read("cells.csv")), "headings": sum(bool(item["Heading"]) for item in read("cells.csv")),
        "old_forms": len(read("old-forms.csv")),
        "words_by_status": dict(Counter(item["Status"].split(":")[0] for item in audit)),
        "installed_rows": len(rows), "rows_by_language": dict(Counter(row[0] for row in rows)),
        "other_forms_of_a_word": sum(bool(row[11]) for row in rows),
        "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": sum("loanword" in row[14].split() for row in rows), "linked_loans": sum(bool(row[12]) for row in rows),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        chance, picked = random.Random(SEED), []
        for language, _ in LANGUAGES.values():  # seven words of every language
            picked += sorted(chance.sample([row for row in rows if row[0] == language], 7), key=rows.index)
        write(HERE / "sample.csv", ["Entry_Key", "Form", "Gloss", "Notes", "Source", "Tags"],
              ([row[i] for i in (10, 2, 3, 6, 7, 14)] for row in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
