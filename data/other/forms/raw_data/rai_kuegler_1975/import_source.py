"""Build the source file of Rai and Kuegler's vocabulary of the Danuwar Rai language (1975).

    uv run python data/other/forms/raw_data/rai_kuegler_1975/import_source.py --install

Offline.  The book is a list by subject, in Devanagari, with a number for each entry on its page,
and an English index that gives the same words in Roman letters.  ``index.tsv`` is that index as
printed.  The files beside it were written by hand while every entry was compared with the
Devanagari part:

references.csv  misprinted page and entry numbers of the index
spellings.csv   where the index and the Devanagari part spell a word differently, and which is taken
readings.csv    meanings worded by hand, and entries whose words no rule divides safely
extras.csv      words that stand only in the notes on orthography and grammar
links.csv       the words' origins: an entry of CDIAL with a word that shows it; for a loan the
                source word, the lender and the reason; or the words that a word or phrase is made
                of, words of this vocabulary or, where it lacks one, of Turner's Nepali dictionary

The book names no origins.  So every link names the version of Claude that found it, after the
dictionary whose remark is the reason, or the article of Turner (CDIAL) that it leads to.  A link to
one of Jambu's own sets (j1, j2 …) has no place in the source file and stands in the etymology sidecar.

In readings.csv ``;`` stands between two words of an entry, ``~`` before another form of the same
word, and braces hold a remark.  README.md explains the choices.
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

STEM = "20270101-rai-kuegler"
SOURCE = "rai-kuegler1975danuwar"
CLAUDE = "claude-opus-5-6"  # the version that worked out the origins
LANGUAGE = "DewasDoneDanuwar"
DIALECT = dialect_tag(LANGUAGE, "danuwar_rai_phaparbari", "Phaparbari")
SEED = 1975
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags", "Link_Source",
]
SIDECAR = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
OWN_SET = re.compile(r"j\d+")
BOOKS = {"Turner 1931,": "turner1931", "Platts": "platts1884", "McGregor": "mcgregor", "Sen 1971,": "sen1971bengali"}  # as the reasons of links.csv name them
AUDIT = ["Entry", "Status", "Index", "Index_Forms", "Corrections", "Words", "Meaning", "Tags",
         "Entry_Keys", "Link"]
MARKS = {"n.": "noun", "v.": "verb", "aj.": "adj", "av.": "adv", "intr.": "intr", "tr.": "tr", "caus.": "caus"}
# Entries that end like an infinitive (-baa, or -paa after a p) and are none.
NOUNS = {"27:24", "71:15", "72:48", "80:21", "81:27"}
# The entry numbers that the book leaves without a Danuwar word.
BLANK = ["45:34", "70:7", "107:25", "128:13", "128:14", "128:15", "128:16"]
SHORT = {"s.o.'s": "someone’s", "s.o.": "someone", "s.b.": "someone", "s.th.": "something", "o.s.": "oneself"}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read(name: str, delimiter: str = ",") -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream, delimiter=delimiter))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def place(entry: str) -> tuple[int, int, str]:
    page, number, letter = re.fullmatch(r"(\d+):(\d+)([a-e]?)", entry).groups()
    return int(page), int(number), letter


def grouped(name: str, column: str = "Entry") -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    for item in read(name):
        found.setdefault(item[column], []).append(item)
    return found


def meaning(text: str) -> tuple[str, list[str]]:
    """A meaning of the index without its grammar, and the grammar as tags."""
    tags = [MARKS[mark] for mark in re.findall(r"\(([a-z]+\.)\)", text) if mark in MARKS]
    text = re.sub(r"\((?:n|v|aj|av|intr|tr|caus)\.\)", "", text)
    text = re.sub(r"^\(([^()]*)\) ?", r"\1 ", text)
    for short, full in SHORT.items():
        text = text.replace(short, full)
    return re.sub(r"\s+", " ", text).strip(" ;"), tags


def words_of(text: str) -> list[dict]:
    """``a ~ b; c {remark}`` as words with their other forms and remarks."""
    words = []
    for part in text.split(";"):
        remark = " ".join(re.findall(r"\{(.*?)\}", part))
        forms = [form.strip() for form in re.sub(r"\{.*?\}", "", part).split("~")]
        if not all(forms):
            raise ValueError(f"empty word in {text!r}")
        words.append({"forms": forms, "remark": remark})
    return words


def spelled(text: str, decisions: list[dict]) -> str:
    for item in decisions:
        if item["Taken"] == "Devanagari":  # whole words only
            text = re.sub(rf"(?<![A-Za-z]){re.escape(item['Index'])}(?![A-Za-z])", item["Devanagari"], text)
    return text


def entries() -> list[dict]:
    """The entries of the vocabulary, put together from the lines of the index that name them."""
    references = {(item["Index_Page"], item["Meaning"], item["Printed"]): item["Entry"].split() for item in read("references.csv")}
    spellings, readings = grouped("spellings.csv"), {item["Entry"]: item for item in read("readings.csv")}
    found: dict[str, list[dict]] = {}
    used = set()
    for line in read("index.tsv", "\t"):
        key = (line["Page"], line["Meaning"], line["Reference"])
        used.add(key)
        for entry in references.get(key) or [ref.strip() for ref in line["Reference"].split(";")]:
            found.setdefault(entry, []).append(line)
    if unknown := (set(references) - used) or ((set(spellings) | set(readings)) - set(found)):
        raise ValueError(f"decisions about unknown lines: {sorted(unknown)}")
    result = []
    for entry in sorted(found, key=place):
        lines, decisions, reading = found[entry], spellings.get(entry, []), readings.get(entry, {})
        glosses, tags = [], []
        for line in lines:
            gloss, marks = meaning(line["Meaning"])
            glosses += [gloss] * (gloss not in glosses)
            tags += marks
        printed = list(dict.fromkeys(line["Forms"] for line in lines))
        forms = reading.get("Forms") or spelled(printed[0], decisions)
        if not reading.get("Forms") and len({spelled(other, decisions) for other in printed}) > 1 and entry not in {"8:33"}:
            raise ValueError(f"{entry}: the index spells it in two ways: {printed}")
        words = words_of(forms)
        verb = entry not in NOUNS and all(re.search(r"(?:baa|bhaa|paa)$", word["forms"][0]) for word in words)
        gloss = reading.get("Meaning")
        if not gloss:
            if len(glosses) > 1 or re.search(r"[;()]", glosses[0]):
                raise ValueError(f"{entry}: needs a meaning in readings.csv: {glosses}")
            gloss = glosses[0]
            if verb:
                gloss = ("to cause to " if "caus" in tags else "to ") + gloss
        if verb != gloss.startswith("to ") and entry not in {"126:6", "127:20a"}:
            raise ValueError(f"{entry}: {gloss!r} does not suit {forms!r}")
        tags = (["verb"] if verb else []) + [tag for tag in dict.fromkeys(tags) if tag != "verb" or not verb]
        result.append({"entry": entry, "lines": lines, "printed": printed, "words": words, "gloss": gloss,
                       "tags": tags, "decisions": decisions})
    return result


def key_of(entry: str, word: int, form: int = 0) -> str:
    page, number, letter = place(entry)
    return f"{SOURCE}:p{page}:e{number}{letter}:{word}" + ("bcd"[form - 1] if form else "")


def remarks(item: dict, word: dict, form: str) -> str:
    """What the other part of the book has, and the book's own remark."""
    notes = []
    for decision in item["decisions"]:
        taken, other = ("Devanagari", "Index") if decision["Taken"] == "Devanagari" else ("Index", "Devanagari")
        if decision[other] != form and (decision[taken] in form or form in re.split(r"; ?", decision[taken])):
            where = "index" if other == "Index" else "Devanagari part"
            notes.append(f"The {where} has “{decision[other]}”.")
    if word["remark"]:
        notes.append(word["remark"][0].upper() + word["remark"][1:] + ".")
    return " ".join(notes)


def made_by(link: dict) -> str:
    """Who stands behind a link: the page that its reason names, or else the article of Turner that it leads to, and Claude."""
    if page := re.search(rf"({'|'.join(BOOKS)}) p\. (\d+)", link["Reason"]):
        return f"{BOOKS[page[1]]}[p. {page[2]}];{CLAUDE}"
    article = re.fullmatch(r"(\d+[a-z]?)(?:-\d+)?", link["Parameter_ID"])
    return f"CDIAL[{article[1]}];{CLAUDE}" if article else CLAUDE


def build() -> tuple[list[list[str]], list[dict], list[dict]]:
    links = {item["Entry_Key"]: item for item in read("links.csv")}
    rows, audit, sidecar = [], [], []

    def add(key: str, form: str, gloss: str, notes: str, locator: str, variant: str, tags: list[str]) -> None:
        link = links.get(key, {})
        if OWN_SET.fullmatch(link.get("Parameter_ID", "")):
            new = f"{STEM}-{len(rows)}"  # the address that a build gives to a new word in this line
            sidecar.append({
                "Form_ID": mint_id(fingerprint({}, key), new, set()), "Etymon_ID": link["Parameter_ID"], "Kind": "reflex", "Rank": "1",
                "Status": "accepted", "Source": made_by(link), "Notes": ", ".join(filter(None, [f"the same word as {link['Same_Word']}", link["Reason"]])), "Pos": ""})
            link = {}
        etymon, donor, extra = link.get("Parameter_ID", ""), "", []
        if lender := link.get("Borrowed_From", ""):  # a loan is no reflex: its source word moves to another column
            etymon, donor = "", f"id:{etymon}" if etymon and ":" not in etymon else etymon
            extra = ["loanword", f"loan:{lender}"]
        made_of = "|".join(link.get("Derived_From", "").split())
        extra += ["uncertain"] * bool(link.get("Uncertain"))
        rows.append([LANGUAGE, etymon, form, gloss, "", "", notes, f"{SOURCE}[{locator}]", "", "", key, variant,
                     donor, made_of, " ".join(dict.fromkeys([*tags, *extra, DIALECT])),
                     # a loan whose source word is nowhere in Jambu has a tag, and no link
                     made_by(link) if etymon or donor or made_of else ""])

    for item in entries():
        page, number, letter = place(item["entry"])
        keys = []
        for position, word in enumerate(item["words"], 1):
            for index, form in enumerate(word["forms"]):
                key = key_of(item["entry"], position, index)
                tags = list(item["tags"])
                if " " in form:
                    tags.append("conjunct-verb" if "verb" in tags else "multiword-expression")
                add(key, form, item["gloss"], remarks(item, word, form), f"p. {page}, entry {number}{letter}",
                    key_of(item["entry"], position) if index else "", tags)
                keys.append(key)
        audit.append({
            "Entry": item["entry"], "Status": "installed",
            "Index": " | ".join(f"p. {line['Page']}: {line['Meaning']}" for line in item["lines"]),
            "Index_Forms": " | ".join(item["printed"]),
            "Corrections": "; ".join(f"index {d['Index']}, Devanagari {d['Devanagari']}: {d['Taken']} taken" for d in item["decisions"]),
            "Words": "; ".join(" ~ ".join(word["forms"]) for word in item["words"]),
            "Meaning": item["gloss"], "Tags": " ".join(item["tags"]), "Entry_Keys": " ".join(keys),
            "Link": " | ".join(describe(links[key]) for key in keys if key in links)})
    for entry in BLANK:
        audit.append({name: "" for name in AUDIT} | {"Entry": entry, "Status": "blank in the book"})
    audit.sort(key=lambda item: place(item["Entry"]))
    for item in read("extras.csv"):
        key, tags = f"{SOURCE}:{item['Key']}", item["Tags"].split()
        variant = f"{SOURCE}:{item['Variant_Of']}" if item["Variant_Of"] else ""
        add(key, item["Form"], item["Meaning"], item["Notes"], f"p. {item['Page']}", variant, tags)
        audit.append({name: "" for name in AUDIT} | {
            "Entry": item["Key"], "Status": "installed", "Index": f"p. {item['Page']}: {item['Meaning']}",
            "Index_Forms": item["Form"], "Words": item["Form"], "Meaning": item["Meaning"], "Tags": item["Tags"],
            "Entry_Keys": key, "Link": describe(links[key]) if key in links else ""})
    if unknown := set(links) - {row[10] for row in rows}:
        raise ValueError(f"links to missing rows: {sorted(unknown)}")
    return rows, audit, sidecar


def describe(link: dict) -> str:
    """The audit's line for a link: the entry, the word that shows it, and why a loan is one."""
    doubt = bool(link["Uncertain"])
    if link["Derived_From"]:
        return "perhaps " * doubt + f"made of {link['Derived_From'].replace(SOURCE + ':', '').replace(' ', ' and ')}"
    text = f"{link['Parameter_ID'] or 'no entry'}: {link['Same_Word']}"
    if lender := link["Borrowed_From"]:
        return text + f" ({'probably a ' * doubt}loan from {lender}: {link['Reason']})"
    return "perhaps " * doubt + text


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
        if row[11] and row[11] not in keys:
            raise ValueError(f"dangling relation in {row}")
        if sum(map(bool, (row[1], row[11], row[12], row[13], row[10] in aside))) > 1:
            raise ValueError(f"a word is inherited, borrowed, made of others or a variant (which takes the link of its main form): {row}")
        if bool(row[15]) != any((row[1], row[12], row[13])):
            raise ValueError(f"a link without its source, or a source without a link: {row}")
        if row[13] and (row[10] in row[13].split("|") or {part for part in row[13].split("|") if part.startswith(SOURCE)} - set(keys)):
            raise ValueError(f"made of itself or of a missing word: {row}")
        if not re.fullmatch(r"-?[A-Za-z]+(?:[- .][A-Za-z]+)*", row[2]):
            raise ValueError(f"odd letters in {row}")
        if any(value != nfc(value) or value != value.strip() for value in row):
            raise ValueError(f"not normalised: {row}")
    if sorted(keys) != sorted(key for item in audit for key in item["Entry_Keys"].split()):
        raise ValueError("audit and rows differ")


def write(path: Path, header: list[str] | None, lines) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(header)
        writer.writerows(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Rai and Kuegler 1975")
    parser.add_argument("--install", action="store_true", help="write the source file, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, audit, sidecar = build()
    check(rows, audit, sidecar)
    names = ("index.tsv", "references.csv", "spellings.csv", "readings.csv", "extras.csv", "links.csv")
    summary = {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names},
        "index_lines": len(read("index.tsv", "\t")),
        "entries_by_status": dict(sorted(Counter(item["Status"] for item in audit if ":" in item["Entry"] and item["Entry"][0].isdigit()).items())),
        "extra_words": len(read("extras.csv")), "installed_rows": len(rows),
        "spelling_decisions": len(read("spellings.csv")), "corrected_references": len(read("references.csv")),
        "variant_rows": sum(bool(row[11]) for row in rows),
        "inherited_rows": sum(bool(row[1]) for row in rows), "in_own_sets": len(sidecar), "made_of_others": sum(bool(row[13]) for row in rows),
        "loans": sum("loanword" in row[14].split() for row in rows), "linked_loans": sum(bool(row[12]) for row in rows),
        "uncertain_rows": sum("uncertain" in row[14].split() for row in rows), "sample_seed": SEED,
    }
    if arguments.install:
        write(ROOT / f"data/other/forms/{STEM}.csv", None, rows)
        write(ROOT / f"data/other/forms/etymologies/{STEM}.csv", SIDECAR, ([item[name] for name in SIDECAR] for item in sidecar))
        write(HERE / "audit.csv", AUDIT, ([item[name] for name in AUDIT] for item in audit))
        text_of = {key: item for item in audit for key in item["Entry_Keys"].split()}
        picked = sorted(random.Random(SEED).sample(range(len(rows)), 40))
        write(HERE / "sample.csv", ["Entry_Key", "Index", "Index_Forms", "Form", "Gloss", "Notes", "Source", "Tags"],
              ([rows[i][10], text_of[rows[i][10]]["Index"], text_of[rows[i][10]]["Index_Forms"],
                *(rows[i][j] for j in (2, 3, 6, 7, 14))] for i in picked))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
