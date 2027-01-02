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
links.csv     the words' origins.  Kind: inherited (Target is an entry of CDIAL or one of Jambu's own
              cognate sets, such as j5), borrowed (Target is
              the source word, Lender the language, or the chain of languages) or made of (Target
              names the words that it is made of).  Word is the word of a dictionary that shows the
              origin, Source who says so: a dictionary's page, and the version of Claude that found
              the link

A word's key is ``section:number:language:place in the cell``, such as ``XII.B:6:Kham:1``.  A place
with an n is a word that only a footnote has, one with an s the stem of a Newari word.

The Target of a link is such a key, the key of another source (turner1931:…, platts1884:…), id: with
an entry of CDIAL or a record of data/other/params, or the address (f_…) of a word that CDIAL cites.
Those last ones and the sets have no place in the source file, so they stand in the etymology sidecar.

Seven of the lists had been printed before, in SIL's report on tones of 1970.  Its package, pike_1970,
names in its words.csv the words that are the same there; their rows here cite both works.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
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

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-hale-1973"
SOURCE = "hale1973nepal"
SEED = 1973
INPUTS = ("cells.csv", "notes.csv", "words.csv", "left_out.csv", "links.csv")
REPORT_OF_1970 = HERE.parent / "pike_1970"
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags", "Link_Source",
]
SIDECAR = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
ELSEWHERE = ("id:", "f_", "turner1931:", "platts1884:")  # targets that are no words of this book
ASIDE = re.compile(r"f_|j\d+$")  # targets whose links stand in the sidecar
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


def places_of_1970() -> dict[str, list[str]]:
    """The citations of SIL's report of 1970 for the words that it has too."""
    spec = importlib.util.spec_from_file_location("pike_import", REPORT_OF_1970 / "import_source.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    places: dict[str, list[str]] = {}
    for item in report.read("words.csv"):
        if item["Same_As"].startswith(f"{SOURCE}:"):
            places.setdefault(item["Same_As"].removeprefix(f"{SOURCE}:"), []).append(report.cite(item))
    return places


def describe(link: dict) -> str:
    """The audit's line for a link."""
    text = {"inherited": "", "borrowed": f"borrowed from {link['Lender'].replace(' ', ' from ')}: ", "made of": "made of "}[link["Kind"]]
    return "perhaps " * bool(link["Uncertain"]) + text + link["Target"] + f" ({link['Word']})" * bool(link["Word"])


def target(name: str) -> str:
    return name if name.startswith(ELSEWHERE) else address(name)


def build() -> tuple[list[list[str]], list[dict], list[dict]]:
    words, links = read("words.csv"), {item["Key"]: item for item in read("links.csv")}
    again: dict[str, list[dict]] = {}  # the further places of a word
    for item in words:
        if item["Same_As"]:
            again.setdefault(item["Same_As"], []).append(item)
    rows, audit, sidecar = [], [], []
    earlier = places_of_1970()
    for item in words:
        link = links.get(item["Key"])
        audit.append({
            "Entry_Key": address(item["Key"]), "Page": item["Page"], "Printed": item["Printed"],
            "Status": f"given already: {address(item['Same_As'])}" if item["Same_As"] else "installed",
            "Link": describe(link) if link else ""})
        if item["Same_As"]:
            continue
        language, village = LANGUAGES[item["Key"].split(":")[2]]
        tags = item["Tags"].split()
        etymon = donor = made_of = source = ""
        if link:
            source = link["Source"]
            if ASIDE.match(link["Target"]):
                place = f"{STEM}-{len(rows)}"  # the address that a build gives to a new word in this line
                sidecar.append({
                    "Form_ID": mint_id(fingerprint({}, address(item["Key"])), place, set()), "Etymon_ID": link["Target"],
                    "Kind": "reflex" if link["Kind"] == "inherited" else "borrowed", "Rank": "1", "Status": "uncertain" if link["Uncertain"] else "accepted",
                    "Source": source, "Notes": f"the same word as {link['Word']}" if link["Word"] else "", "Pos": ""})
                source = ""
            elif link["Kind"] == "inherited":
                etymon = link["Target"]
            elif link["Kind"] == "borrowed":
                donor = target(link["Target"]) if link["Target"] else ""
                source = source if donor else ""  # the word that it comes from is nowhere in Jambu: a tag, and no link
            else:
                made_of = "|".join(map(target, link["Target"].split()))
            tags += ["loanword", *(f"loan:{name}" for name in link["Lender"].split())] * bool(link["Lender"])
            tags += ["uncertain"] * bool(link["Uncertain"])
        if village:
            tags.append(dialect_tag(language, *village))
        rows.append([
            language, etymon, item["Form"], item["Meaning"], "", "", item["Remarks"],
            ";".join([*(cite(place) for place in [item, *again.get(item["Key"], [])]), *earlier.pop(item["Key"], [])]), "", "", address(item["Key"]),
            address(item["Stem_Of"]) if item["Stem_Of"] else "", donor, made_of, " ".join(tags), source])
    audit += [{"Entry_Key": address(item["Key"]), "Page": item["Page"], "Printed": item["Printed"],
               "Status": f"left out: {item['Reason']}", "Link": ""} for item in read("left_out.csv")]
    if unknown := set(links) - {item["Key"] for item in words if not item["Same_As"]}:
        raise ValueError(f"links of missing rows: {sorted(unknown)}")
    if earlier:
        raise ValueError(f"the report of 1970 names missing rows: {sorted(earlier)}")
    return rows, audit, sidecar


def check(rows: list[list[str]], audit: list[dict], sidecar: list[dict]) -> None:
    keys = [row[10] for row in rows]
    known, named = set(keys), {link["Form_ID"] for link in sidecar}
    if len(known) != len(keys) or len({item["Entry_Key"] for item in audit}) != len(audit):
        raise ValueError(f"repeated Entry_Key {[key for key, n in Counter(keys).items() if n > 1]}")
    aside = {row[10] for line, row in enumerate(rows)
             if mint_id(fingerprint({}, row[10]), f"{STEM}-{line}", set()) in named}
    if len(aside) != len(sidecar):
        raise ValueError("a line of the sidecar names no row")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 7, 10)):
            raise ValueError(f"incomplete row {row}")
        if bool(row[15]) != any((row[1], row[12], row[13])) or row[10] in aside and row[15]:
            raise ValueError(f"a link without its source, or a source without a link: {row}")
        if sum(map(bool, (row[1], row[11], row[12], row[13]))) > 1:
            raise ValueError(f"a word is inherited, borrowed, made of others or a stem (which takes the link of its main form): {row}")
        others = [other for other in [row[11], row[12], *row[13].split("|")] if other.startswith(SOURCE)]
        if row[10] in others or set(others) - known:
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
    rows, audit, sidecar = build()
    check(rows, audit, sidecar)
    aside = Counter(link["Kind"] for link in sidecar)
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in (*INPUTS, "../pike_1970/words.csv")},
        "headings": len(read("cells.csv")), "footnotes": len(read("notes.csv")),
        "words_by_status": dict(Counter(item["Status"].split(":")[0] for item in audit)),
        "installed_rows": len(rows), "rows_by_language": dict(Counter(row[0] for row in rows)),
        "also_in_the_report_of_1970": sum("pike1970tone[" in row[7] for row in rows),
        "stem_rows": sum(bool(row[11]) for row in rows),
        "inherited_rows": sum(bool(row[1]) for row in rows) + aside["reflex"], "in_own_sets": aside["reflex"],
        "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": sum("loanword" in row[14].split() for row in rows),
        "linked_loans": sum(bool(row[12]) for row in rows) + aside["borrowed"], "links_in_the_sidecar": len(sidecar),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(ROOT / f"data/other/forms/etymologies/{STEM}.csv", SIDECAR, ([item[name] for name in SIDECAR] for item in sidecar))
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
