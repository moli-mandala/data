"""Build the source file of Gustafsson's Adiwasi Oriya–Telugu–English dictionary (1989).

    uv run python data/other/forms/raw_data/gustafsson_1989/import_source.py --install

Offline.  The book was read from the scan at archive.org; README.md tells how.  Its entries stand
in tables beside this file:

entries.csv  one line for each entry, in the order of the book: page, number of the entry on the
             page, leaf of the scan, headword, word class, meaning and references, and what the
             machine had read for the meaning before it was corrected
errata.csv   what the book's own list of errata (pp. 1036-1048) changes in them: entries.csv has
             the corrected reading, this table the printed one too
links.csv    the words' origins: an entry of CDIAL, or one of Jambu's own cognate sets (j20), with a
             word that shows it; for a loan the source word and the language; or the words that a
             word or phrase is made of

The book names no origins.  So every link names the version of Claude that found it, after the
article of Turner (CDIAL) or of Burrow and Emeneau (dedr) where it leads to one.  A link to one of
Jambu's own sets has no place in the source file and stands in the etymology sidecar.

In entries.csv a number with ``i`` is a word of the book's English index whose page the scan lacks,
``a`` a word of the appendices, ``s`` a phrase printed inside an entry, and ``b`` the second part of
an entry that holds two words.  ``¦`` stands between two meanings.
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

from assign_form_ids import fingerprint, mint_id  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-gustafsson-adiwasi"
SOURCE = "gustafsson1989adiwasi"
CLAUDE = "claude-opus-5-6"  # the version that worked out the origins
LANGUAGE = "AdivasiOriya"
DIALECT = dialect_tag(LANGUAGE, "beine_oar", "Araku Valley (OAR)")
SEED = 1990
INPUTS = ("entries.csv", "errata.csv", "links.csv")
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags", "Link_Source",
]
SIDECAR = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
OWN_SET = re.compile(r"j\d+")
AUDIT = ["Entry_Key", "Leaf", "Status", "Headword", "Errata", "Link"]
CLASSES = {
    "n": "noun", "vt": "verb tr", "vi": "verb intr", "adj": "adj", "adv": "adv", "pron": "pron",
    "interj": "interj", "conj": "conj", "postp": "postp", "": "",
}
STATUS = {
    "page": "installed", "phrase": "installed: a phrase inside an entry", "appendix": "installed: from the appendices",
    "index": "installed: from the English index, the page is missing from the scan",
    "deleted": "left out: deleted by the book’s errata",
}


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def address(page: str, number: str) -> str:
    return f"{SOURCE}:p{page}:{'' if number[0] in 'ia' else 'e'}{number}"


def addressed(entry: str) -> str:
    """The key of an entry that a column names as ``page:number``."""
    return address(*entry.split(":"))


def meaning(text: str) -> str:
    """``a ¦ [idiom] b`` as the meanings of Jambu: (1) a; (2) (idiom) b."""
    senses = [re.sub(r"^\[(\w+)\] ", r"(\1) ", sense) for sense in text.split(" ¦ ")]
    return senses[0] if len(senses) == 1 else "; ".join(f"({i}) {sense}" for i, sense in enumerate(senses, 1))


def remarks(item: dict, headwords: dict[str, str]) -> str:
    """The book's label and references, and where a word comes from that has no entry in the scan."""
    notes = ["rarely used"] * bool(item["Rare"])
    if item["Variant_Of"].startswith("“"):
        notes.append(f"variant of <i>{item['Variant_Of'].strip('“”')}</i>")
    seen: dict[str, list[str]] = {}  # a reference may belong to one meaning: "2>134:5"
    for reference in filter(None, item["See"].split(" | ")):
        sense, _, target = reference.rpartition(">")
        word = target.strip("“”") if target.startswith("“") else headwords[target]
        if word not in seen.setdefault(sense, []):
            seen[sense].append(word)
    for sense, words in seen.items():
        notes.append(f"({sense}) " * bool(sense) + "see " + ", ".join(f"<i>{word}</i>" for word in words))
    if item["Read_From"] == "index":
        notes.append("only in the book’s English index here, its page is missing from the scan")
    return "; ".join(notes)


def made_by(link: dict) -> str:
    """Who stands behind a link: the article that it leads to, if it leads to one, and Claude."""
    article = re.fullmatch(r"(?:id:)?(d?)(\d+[A-Za-z]?)(?:-\d+)?", link["Parameter_ID"] or link["Borrowed_From"])
    return (f"{'dedr' if article[1] else 'CDIAL'}[{article[2]}];" if article else "") + CLAUDE


def describe(link: dict) -> str:
    """The audit's line for a link."""
    doubt = "perhaps " * bool(link["Uncertain"])
    if link["Derived_From"]:
        return f"{doubt}made of {link['Derived_From'].replace(SOURCE + ':', '').replace(' ', ' and ')}"
    if link["Lender"]:
        source = f": {link['Borrowed_From']}, {link['Same_Word']}" if link["Borrowed_From"] else ""
        return f"{doubt}borrowed from {link['Lender']}{source}"
    return f"{doubt}{link['Parameter_ID']}: {link['Same_Word']}"


def build() -> tuple[list[list[str]], list[dict], list[dict]]:
    entries, links = read("entries.csv"), {item["Entry_Key"]: item for item in read("links.csv")}
    headwords = {f"{item['Page']}:{item['Number']}": item["Headword"] for item in entries}
    errata: dict[str, list[str]] = {}
    for item in read("errata.csv"):
        errata.setdefault(f"{item['Page']}:{item['Number']}", []).append(
            f"{item['What']}: {item['Printed'] or '(blank)'} → {item['Corrected'] or '(deleted)'}")
    if unknown := set(errata) - set(headwords):
        raise ValueError(f"errata of missing entries: {sorted(unknown)}")
    rows, audit, sidecar = [], [], []
    for item in entries:
        place = f"{item['Page']}:{item['Number']}"
        key, link = addressed(place), links.get(addressed(place))
        audit.append({
            "Entry_Key": key, "Leaf": item["Leaf"], "Status": STATUS[item["Read_From"]], "Headword": item["Headword"],
            "Errata": "; ".join(errata.get(place, [])), "Link": describe(link) if link else ""})
        if item["Read_From"] == "deleted":
            continue
        tags = CLASSES[item["Class"]].split()
        if " " in item["Headword"]:
            tags.append("conjunct-verb" if "verb" in tags else "multiword-expression")
        etymon = donor = made_of = source = ""
        if link and OWN_SET.fullmatch(link["Parameter_ID"]):
            new = f"{STEM}-{len(rows)}"  # the address that a build gives to a new word in this line
            sidecar.append({
                "Form_ID": mint_id(fingerprint({}, key), new, set()), "Etymon_ID": link["Parameter_ID"], "Kind": "reflex", "Rank": "1",
                "Status": "accepted", "Source": made_by(link), "Notes": f"the same word as {link['Same_Word']}", "Pos": ""})
        elif link:
            etymon, donor = link["Parameter_ID"], link["Borrowed_From"]
            made_of = "|".join(link["Derived_From"].split())
            tags += ["loanword", f"loan:{link['Lender']}"] * bool(link["Lender"]) + ["uncertain"] * bool(link["Uncertain"])
            # a loan whose source word is nowhere in Jambu has a tag, and no link
            source = made_by(link) if etymon or donor or made_of else ""
        variant = addressed(item["Variant_Of"]) if re.match(r"\d", item["Variant_Of"]) else ""
        # A phrase stands inside the entry of another word.
        under = re.sub(r"^(?:under |the entry reads )", "", item["Remark"]) or item["Headword"]
        rows.append([
            LANGUAGE, etymon, item["Headword"], meaning(item["Meaning"]), "", "", remarks(item, headwords),
            f"{SOURCE}[p. {item['Page']}, s.v. {under}]", "", "", key, variant, donor, made_of,
            " ".join([*tags, DIALECT]), source])
    if unknown := set(links) - {row[10] for row in rows}:
        raise ValueError(f"links to missing rows: {sorted(unknown)}")
    return rows, audit, sidecar


def check(rows: list[list[str]], audit: list[dict], sidecar: list[dict]) -> None:
    keys = [row[10] for row in rows]
    named = {link["Form_ID"] for link in sidecar}
    aside = {row[10] for line, row in enumerate(rows) if mint_id(fingerprint({}, row[10]), f"{STEM}-{line}", set()) in named}
    if len(aside) != len(sidecar):
        raise ValueError("a line of the sidecar names no row")
    if len(set(keys)) != len(keys):
        raise ValueError(f"repeated Entry_Key {[key for key, n in Counter(keys).items() if n > 1]}")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 7, 10, 14)):
            raise ValueError(f"incomplete row {row}")
        if sum(map(bool, (row[1], row[11], row[12], row[13], row[10] in aside))) > 1:
            raise ValueError(f"a word is inherited, borrowed, made of others or a variant (which takes the link of its main form): {row}")
        if bool(row[15]) != any((row[1], row[12], row[13])):
            raise ValueError(f"a link without its source, or a source without a link: {row}")
        parents = [parent for parent in [row[11], *row[13].split("|")] if parent.startswith(SOURCE)]
        if row[10] in parents or set(parents) - set(keys):
            raise ValueError(f"leads to itself or to a missing word: {row}")
        if not re.fullmatch(r"[a-zāēīōūãẽĩõũḍṇŋṛṭ]+(?: [a-zāēīōūãẽĩõũḍṇŋṛṭ]+)*", row[2]):
            raise ValueError(f"odd letters in {row}")
        if any(value != unicodedata.normalize("NFC", value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
    if sorted(keys) != sorted(item["Entry_Key"] for item in audit if item["Status"].startswith("installed")):
        raise ValueError("audit and rows differ")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Gustafsson 1989")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit, sidecar = build()
    check(rows, audit, sidecar)
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "entries_by_status": dict(sorted(Counter(item["Status"] for item in audit).items())),
        "errata": len(read("errata.csv")), "installed_rows": len(rows),
        "phrases": sum(" " in row[2] for row in rows), "variant_rows": sum(bool(row[11]) for row in rows),
        "inherited_rows": sum(bool(row[1]) for row in rows), "in_own_sets": len(sidecar),
        "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": sum("loanword" in row[14].split() for row in rows), "linked_loans": sum(bool(row[12]) for row in rows),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(ROOT / f"data/other/forms/etymologies/{STEM}.csv", SIDECAR, ([item[name] for name in SIDECAR] for item in sidecar))
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        leaf = {item["Entry_Key"]: item["Leaf"] for item in audit}
        picked = sorted(random.Random(SEED).sample(range(len(rows)), 40))
        write(HERE / "sample.csv", ["Entry_Key", "Leaf", "Form", "Gloss", "Notes", "Source", "Tags"],
              ([rows[i][10], leaf[rows[i][10]], *(rows[i][j] for j in (2, 3, 6, 7, 14))] for i in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
