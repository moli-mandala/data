"""Build the source file of the word lists in Keller's survey report on Ladakh (1986).

    uv run python data/other/forms/raw_data/keller_1986/import_source.py --install

Offline.  The handwritten lists were read from the scan at archive.org; README.md tells how.  They
stand in tables beside this file:

cells.csv   the lists as written: a line for each English word, a column for each variety.  A hyphen is
            a place without an answer, / divides two answers, and braces hold the reader's remarks or
            the mark that stands there instead of an answer.  Meaning is the English word as Jambu
            gives it
notes.csv   the words that need more than their line says: another Meaning where the answer belongs to
            another line, a Remark, the word's Tags, or Same_As, the place where the same word stands
            with the same meaning
links.csv   the words' origins.  Kind: borrowed (Target is the source word, Lender the language, or the
            chain of languages) or made of (Target names the words that it is made of).  Word is the
            word of a dictionary that shows the origin, Source who says so: a dictionary's page, and the
            version of Claude that found the link

A word's key is ``number:variety:place in the cell``, such as ``25:Leh:1``.  The Target of a link is such
a key, the key of another source (platts1884:…), or id: with an entry of CDIAL.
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

STEM = "20270102-keller-1986"
SOURCE = "keller1986ladakh"
SEED = 1986
INPUTS = ("cells.csv", "notes.csv", "links.csv")
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags", "Link_Source",
]
AUDIT = ["Entry_Key", "Page", "Written", "Status", "Link"]
# The heads of the columns: Jambu's language, and the dialect.  The report names no villages.
VARIETIES = {
    "Purik": ("Prk", None), "Balti": ("Balti", None),
    "Shamskat": ("Lad", ("keller_shamskat", "Shamskat")), "Amdo": ("Amdo", None), "Zanskari": ("Zanskari", None),
    "Tibetan": ("Tib", ("keller_lhasa", "Lhasa")), "Leh": ("Lad", ("HKAT-lbj", "Leh")),
    "Nubra": ("Lad", ("keller_nubra", "Nubra")),
}
# The word class of each line's answers, by its number
CLASSES = [(1, 121, "noun"), (122, 124, "adv"), (125, 127, "noun"), (128, 145, "adj"), (146, 147, "adv"), (148, 150, "adj"),
           (151, 164, "num"), (165, 170, "interr"), (171, 174, "demonstrative"), (175, 178, "adj"), (179, 181, "quantifier"),
           (182, 201, "verb"), (202, 210, "pron")]
PERSONS = {203: "informal", 204: "formal", 207: "inclusive", 208: "exclusive"}
# What stands behind an answer: (H) honorific, (f) probably familiar
LABELS = {"(H)": "honorific", "(f)": ""}
# What stands in a place instead of an answer
MARKS = {"U": "only U, probably for an Urdu word", "U?": "only U?, probably for an Urdu word", "?": "only a question mark",
         '"Chinese"': "only the word Chinese", '"(Chinese)"': "only the word Chinese"}


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def address(key: str) -> str:
    return f"{SOURCE}:{key}"


def target(name: str) -> str:
    """The key of a link's target: a word of these lists, or what another source or CDIAL has."""
    return address(name) if name[0].isdigit() else name


def word_class(number: int) -> str:
    found = [name for first, last, name in CLASSES if first <= number <= last]
    return " ".join([*found, *([PERSONS[number]] if number in PERSONS else [])])


def answers(cell: str) -> tuple[list[tuple[str, str]], str]:
    """The answers in a cell, each with its label, and the reason where there are none."""
    text, remark = re.fullmatch(r"([^{}]*)(?:\{([^{}]*)\})?", cell).groups()
    if text == "-":
        return [], "" if remark in (None, "dash") else MARKS.get(remark, remark)
    found = []
    for answer in re.split(r" ?/ ?", text):
        label = next((label for label in LABELS if answer.endswith(" " + label)), "")
        found.append((answer.removesuffix(" " + label) if label else answer, label))
    return found, ""


def describe(link: dict) -> str:
    """The audit's line for a link."""
    lender = link["Lender"].replace(" ", " from ")
    text = f"borrowed from {lender}: " if link["Kind"] == "borrowed" else "made of "
    return "perhaps " * bool(link["Uncertain"]) + text + (link["Target"] or "no source word in Jambu") + f" ({link['Word']})" * bool(link["Word"])


def build() -> tuple[list[list[str]], list[dict]]:
    notes, links = ({item["Key"]: item for item in read(name)} for name in ("notes.csv", "links.csv"))
    lines = read("cells.csv")
    page = {line["Number"]: line["Page"] for line in lines}
    again: dict[str, list[str]] = {}  # the further places of a word
    for key, note in notes.items():
        if note["Same_As"]:
            again.setdefault(note["Same_As"], []).append(key)

    def cite(key: str) -> str:
        number = key.split(":")[0]
        return f"{SOURCE}[p. {page[number]}, no. {number}]"

    rows, audit, seen = [], [], set()
    for line in lines:
        for variety, (language, dialect) in VARIETIES.items():
            found, reason = answers(line[variety])
            if reason:
                audit.append({"Entry_Key": address(f"{line['Number']}:{variety}:0"), "Page": line["Page"], "Written": "",
                              "Status": f"left out: {reason}", "Link": ""})
            for place, (word, label) in enumerate(found, 1):
                key = f"{line['Number']}:{variety}:{place}"
                seen.add(key)
                note = notes.get(key, {"Meaning": "", "Tags": "", "Remark": "", "Same_As": ""})
                link = links.get(key)
                audit.append({"Entry_Key": address(key), "Page": line["Page"], "Written": word,
                              "Status": f"given already: {address(note['Same_As'])}" if note["Same_As"] else "installed",
                              "Link": describe(link) if link else ""})
                if note["Same_As"]:
                    continue
                tags = (note["Tags"] or word_class(int(line["Number"]))).split() + LABELS.get(label, "").split()
                donor = made_of = source = ""
                if link:
                    if link["Kind"] == "borrowed":
                        donor = target(link["Target"]) if link["Target"] else ""
                    else:
                        made_of = "|".join(map(target, link["Target"].split()))
                    source = link["Source"]
                    tags += ["loanword", *(f"loan:{name}" for name in link["Lender"].split())] * bool(link["Lender"])
                    tags += ["uncertain"] * bool(link["Uncertain"])
                if dialect:
                    tags.append(dialect_tag(language, *dialect))
                rows.append([
                    language, "", word, note["Meaning"] or line["Meaning"], "", "", note["Remark"],
                    ";".join(map(cite, [key, *again.get(key, [])])), "", "", address(key),
                    "", donor, made_of, " ".join(tags), source])
    if missing := (set(notes) | set(links) | set(again)) - seen:
        raise ValueError(f"notes or links of missing words: {sorted(missing)}")
    if astray := set(links) & {key for keys in again.values() for key in keys}:
        raise ValueError(f"links of words that stand in another row: {sorted(astray)}")
    return rows, audit


def check(rows: list[list[str]], audit: list[dict]) -> None:
    keys = [row[10] for row in rows]
    known = set(keys)
    if len(known) != len(keys) or len({item["Entry_Key"] for item in audit}) != len(audit):
        raise ValueError(f"repeated Entry_Key {[key for key, n in Counter(keys).items() if n > 1]}")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 7, 10)):
            raise ValueError(f"incomplete row {row}")
        if bool(row[15]) != bool(row[12] or row[13]) or row[12] and row[13]:
            raise ValueError(f"two links, a link without its source, or a source without a link: {row}")
        others = [other for other in (row[12], *row[13].split("|")) if other.startswith(SOURCE)]
        if row[10] in others or set(others) - known:
            raise ValueError(f"leads to itself or to a missing word: {row}")
        if any(value != unicodedata.normalize("NFC", value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
    if keys != [item["Entry_Key"] for item in audit if item["Status"] == "installed"]:
        raise ValueError("audit and rows differ")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the word lists of Keller 1986")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit = build()
    check(rows, audit)
    varieties = [row[10].split(":")[2] for row in rows]
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "english_words": len(read("cells.csv")),
        "words_by_status": dict(Counter(item["Status"].split(":")[0] for item in audit)),
        "installed_rows": len(rows), "rows_by_variety": dict(Counter(varieties)),
        "under_another_english_word": sum(bool(item["Meaning"]) and "given under" in item["Remark"] for item in read("notes.csv")),
        "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": sum("loanword" in row[14].split() for row in rows), "linked_loans": sum(bool(row[12]) for row in rows),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        chance, picked = random.Random(SEED), []
        for variety in VARIETIES:  # five words of every variety
            picked += sorted(chance.sample([row for row, name in zip(rows, varieties) if name == variety], 5), key=rows.index)
        write(HERE / "sample.csv", ["Entry_Key", "Form", "Gloss", "Notes", "Source", "Tags"],
              ([row[i] for i in (10, 2, 3, 6, 7, 14)] for row in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
