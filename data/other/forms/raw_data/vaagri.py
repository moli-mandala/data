#!/usr/bin/env python3
"""Make the Vaagri Boli source file from the reading of Srinivasa Varma's dictionary.

The dictionary is chapter 5 of *Vaagri boli, an Indo-Aryan language* (1970): 2,441 entries on PDF pages 186–283 of the
scan, printed pages 172–269. An OCR of 2022 had read almost no dot below a letter and lost many length marks, so Claude
Opus 5.6 read the image of every page again. Two tables hold the result and are corrected by hand:

- ``vaagri_dictionary.csv``: one line for each entry, in the letters of the book. ``head`` has both words where the book
  prints two ("ghe:r/ghar"); ``meaning`` and ``comparison`` are as printed, without the brackets; ``note`` says where the
  print is wrong.
- ``vaagri_links.csv``: one line for each entry with an origin. ``kind`` is that of the link: ``reflex``, ``borrowed``,
  ``derived`` (from one other word), ``component`` (several), or ``loanword`` where no word of the lending language is in
  Jambu. ``target`` names entries by their number (``id:`` before it if it is no ancestor) and words by their key.
  ``link_source`` is the Turner or DEDR number that the book prints, or else ends in ``claude-opus-5-6``.

    python data/other/forms/raw_data/vaagri.py            # writes data/other/forms/20220913-vaagri.csv
    python data/other/forms/raw_data/vaagri.py --check    # only says whether that file is up to date
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DICTIONARY = HERE / "vaagri_dictionary.csv"
LINKS = HERE / "vaagri_links.csv"
FORMS = HERE.parent / "20220913-vaagri.csv"
LETTERS = ROOT / "conversion/vaagri.txt"
SOURCE = "srinivasa"
LANGUAGE = "VB"
VERSION = "Claude Opus 5.6"

# "nc" and "c" are the non-causative and the causative stem of a verb, "dv" is a defective verb.
TAGS = {
    "n": "noun", "v": "verb", "dv": "verb", "adj": "adj", "adv": "adv", "pro": "pron", "part": "part", "conj": "conj",
    "onom": "onomatopoeia", "mas": "m", "fem": "f", "neut": "n", "sg": "sg", "pl": "pl", "intr": "intr", "tr": "tr",
    "c": "caus", "nc": "",
}
# Entries that print two different words. Everywhere else the second word is another form of the first.
TWO_WORDS = {"836", "2116"}


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def house_letters() -> list[tuple[str, str]]:
    """The letter table of the source, longest sign first."""
    with LETTERS.open(encoding="utf-8") as stream:
        pairs = [tuple(line.rstrip("\n").split("\t")) for line in stream][1:]
    return sorted(pairs, key=lambda pair: -len(pair[0]))


def in_house_letters(word: str, letters: list[tuple[str, str]]) -> str:
    """A word as Jambu spells it, for the plurals that stand in the notes."""
    spelled, rest = "", unicodedata.normalize("NFC", word)
    while rest:
        sign, letter = next(((sign, letter) for sign, letter in letters if rest.startswith(sign)), (rest[0], rest[0]))
        spelled, rest = spelled + letter, rest[len(sign):]
    return unicodedata.normalize("NFC", spelled)


def grammatical_tags(word_class: str) -> list[str]:
    tags = [TAGS[label] for label in word_class.split()]
    return [tag for tag in dict.fromkeys(tags) if tag]


def notes(entry: dict[str, str], letters: list[tuple[str, str]]) -> str:
    plural = f"plural {in_house_letters(entry['plural'], letters)}" if entry["plural"] else ""
    return "; ".join(filter(None, (plural, entry["note"])))


def etymology(entry: dict[str, str], link: dict[str, str] | None) -> str:
    """The comparison as printed, with "▸" as what it stands for, and what the editor adds to it."""
    compared = re.sub(r"\s*▸\s*(?=\d)", " CDIAL ", entry["comparison"]).replace("▸", "").strip()
    added = ""
    if link and link["kind"] == "loanword":
        added = f"a loan from {link['note']} ({VERSION})"
    elif link and link["note"]:
        added = f"{link['note']} ({VERSION})"
    return "; ".join(filter(None, (compared, added)))


def rows() -> list[list[str]]:
    letters = house_letters()
    links = {link["item"]: link for link in read(LINKS)}
    made = []
    for entry in read(DICTIONARY):
        item, link = entry["item"], links.get(entry["item"])
        key = f"{SOURCE}:{item}"
        citation = f"{SOURCE}[p. {entry['pdf_page']} (printed p. {entry['printed_page']}), item {item}]"
        for number, head in enumerate(entry["head"].split("/"), 1):
            row = dict.fromkeys(("param", "borrowed", "parents", "variant", "link_source"), "")
            tags = grammatical_tags(entry["word_class"])
            if number > 1 and item not in TWO_WORDS:
                row["variant"] = key
            elif link and number == 1:
                column = {"reflex": "param", "borrowed": "borrowed", "derived": "parents", "component": "parents"}
                if link["kind"] in column:
                    row[column[link["kind"]]] = link["target"]
                    row["link_source"] = link["link_source"]
                if link["kind"] in ("borrowed", "loanword"):
                    tags.append("loanword")
                if link["kind"] == "loanword":
                    tags.append(f"loan:{link['note'].split()[0]}")
                if link["status"] == "uncertain":
                    tags.append("uncertain")
            made.append([
                LANGUAGE, row["param"], head, entry["meaning"], "", "", notes(entry, letters), citation, "",
                etymology(entry, link), key if number == 1 else f"{key}:v{number}", row["variant"], row["borrowed"],
                row["parents"], " ".join(tags), row["link_source"],
            ])
    return made


def text() -> str:
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows(rows())
    return stream.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="write nothing, and fail if the source file is out of date")
    args = parser.parse_args()
    made = text()
    if args.check:
        if FORMS.read_text(encoding="utf-8") != made:
            raise SystemExit(f"{FORMS} is out of date: run this program without --check")
    else:
        FORMS.write_text(made, encoding="utf-8")
    print(f"{made.count(chr(10))} rows")


if __name__ == "__main__":
    main()
