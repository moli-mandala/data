#!/usr/bin/env python3
"""Install the Ho words of S. R. Tickell's two papers in the *Journal of the Asiatic Society of Bengal* 9 (1840).

``records.csv`` is what he printed, as a table: one line to an entry, with its English meaning and its Ho words.  In the
column Words " / " stands between two words and " ~ " between two spellings of one.  ``readings.csv`` has today's English
for some of his meanings, the word class where no heading gives it, and remarks.  ``repeats.csv`` names the words that he
gives under several English ones, and ``formed.csv`` the words of which a compound or a derived word is made.

    python3 data/other/forms/raw_data/tickell_ho_1840/import_source.py --install
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402

STEM = "20270101-tickell-ho"
SOURCE = "tickell1840ho"
LANGUAGE = "ho"
SEED = 1840
CLASSES = {"Numeration.": "num", "Adjectives.": "adj", "Verbs.": "verb"}  # the other headings have nouns
NAMES = {"A few names of Places.", "Names of Rivers, Hills, &c.", "Names of Persons."}
REMARKS = {
    "Ooria": "Tickell marks the word as Oriya.",
    "(?)": "With a question mark in the book.",
    "defective verb": "A defective verb.",
    "an affix": "An affix.",
}


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def root(form: str, meaning: str) -> str:
    """A word without "&c." and the marks of a call or question; a verb without the -teá of its infinitive."""
    form = re.sub(r"\s*&c\.|[?!]", "", form).strip()
    return re.sub(r"\s*t[eé][aáà]$", "", form) if meaning.startswith("to ") else form


def plain(meaning: str) -> tuple[str, str]:
    """The meaning without its article, and what Tickell says of the verb: neuter or active."""
    found = re.search(r"\s*\(?\b(?:v\. ?|verb )(n|a|neuter|active)\b\.?\)?", meaning)
    meaning = re.sub(r"^(?:a|an|the) (?!little$|sea )", "", meaning.replace(found[0], "") if found else meaning)
    return meaning.strip(), {"n": " intr", "a": " tr"}[found[1][0]] if found else ""


def build(records, readings, repeats, formed) -> tuple[list[list[str]], list[dict]]:
    main = {item["Record"]: item["Same_As"] for item in repeats}
    merged = {item["Record"] for item in repeats if item["Kind"] == "repeat"}
    words, audit = [], []
    senses, pages = defaultdict(list), defaultdict(list)
    for record in records:
        number, meaning = record["Record"], record["Meaning"]
        item = {"record": number, "page": int(record["Page"]), "status": "installed", "keys": [],
                "raw": f"{meaning} = {record['Words']}" + (f" ({record['Remark']})" if record["Remark"] else "")}
        audit.append(item)
        if record["Words"].startswith("="):
            item["status"] = "cross-reference"
            continue
        if record["Heading"] in NAMES:
            item["status"] = "proper name"
            continue
        gloss, voice = plain(meaning)
        for place, spellings in enumerate(record["Words"].split(" / ")):
            word = f"{number}:{'abc'[place]}" if place else number
            reading = {**readings.get(number, {}), **{k: v for k, v in readings.get(word, {}).items() if v}}
            first = main[word] if word in merged else word
            sense = reading.get("Gloss") or gloss
            senses[first] += [part for part in sense.split("; ") if part not in senses[first]]
            pages[first] += [item["page"]] * (item["page"] not in pages[first])
            if word in merged:
                item["repeats"] = {**item.get("repeats", {}), f"{SOURCE}:{word}": f"{SOURCE}:{first}"}
                continue
            notes = [REMARKS.get(record["Remark"], ""), f"Printed “{record['Printed']}”." if record["Printed"] else "", reading.get("Notes", "")]
            tags = (reading.get("Tags") or CLASSES.get(record["Heading"], "noun") + voice).split()
            tags += ["loanword"] * (record["Remark"] == "Ooria")
            words.append((word, [root(form, meaning) for form in spellings.split(" ~ ")], tags, " ".join(filter(None, notes)), item))
    rows = []
    for word, forms, tags, notes, item in words:
        key = f"{SOURCE}:{word}"
        where = f"{SOURCE}[p{'p' * (len(pages[word]) > 1)}. {', '.join(map(str, pages[word]))}]"
        bases = [f"{SOURCE}:{main.get(base, base)}" for base in formed.get(word, [])]
        for place, form in enumerate(dict.fromkeys(forms)):
            item["keys"].append(f"{key}:v{place + 1}" if place else key)
            variant_of = f"{SOURCE}:{main.get(word, word)}" if place or word in main else ""
            rows.append(row(LANGUAGE, form, "; ".join(senses[word]), where, item["keys"][-1], notes=notes,
                            variant_of=variant_of, parents=[] if place else bases, tags=tags))
    for item in audit:
        if item["status"] == "installed" and not item["keys"]:
            item["status"] = "repeat"
    return rows, audit


def main() -> None:
    options = arguments(__doc__)
    rows, audit = build(read("records.csv"), {item["Record"]: item for item in read("readings.csv")}, read("repeats.csv"),
                        {item["Record"]: item["Bases"].split() for item in read("formed.csv")})
    names = ("records.csv", "readings.csv", "repeats.csv", "formed.csv")
    summary = finish(STEM, HERE, "tickell", rows, audit, seed=SEED, install=options.install,
                     inputs={name: sha256(HERE / name) for name in names})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
