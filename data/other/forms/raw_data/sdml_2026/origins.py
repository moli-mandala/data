"""Say which dictionary word each word of the survey is, and give it that word's origin.

The survey asks for 70 things in 269 villages, so its 47,317 words are a few hundred words in 7,777
spellings. Two tables hold what was decided:

origin_words.csv  one line for every link of every dictionary word (Lexeme is only a name for it here): the
                  word with its place in the dictionary, and where it comes from. A word without an origin of
                  its own stays the main form, and the survey's words are its variants.
origin_forms.csv  for each meaning and each form that was heard, the lexeme it belongs to; several, joined by
                  +, are the parts of a compound or phrase. Forms that nobody could place are not listed.

A word that one of Jambu's own cognate sets has (data/cognate-sets) gets its link there and none here.

Run from the data repository: compares data/other/forms/etymologies/20260911-sdml.csv with the two tables;
with --install it writes the file. The words are read from cldf/forms.csv, which needs the Git LFS files.
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from unicodedata import normalize

from segments.tokenizer import Tokenizer

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[4]
SIDECAR = DATA / "data/other/forms/etymologies/20260911-sdml.csv"
CORRECTIONS = DATA / "data/other/form-corrections.csv"
# The survey says nothing about origins. Which word each one is was worked out by this model, which is a source of its own
# in cldf/sources.bib and stands after the dictionary.
CLAUDE = "claude-opus-5-6"
FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
BOOKS = {
    "molesworth1857": "Molesworth’s dictionary", "CDIAL": "Turner’s dictionary", "mcgregor": "McGregor’s Hindi dictionary",
    "platts1884": "Platts’s dictionary", "callewaert2009": "the Dictionary of Bhakti", "tulpule1999": "the dictionary of Old Marathi",
    "ghatage-kudali1965": "Ghatage’s book on Kudali",
}


def read(path):
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def lexemes():
    """Lexeme -> its lines of origin_words.csv."""
    found = defaultdict(list)
    for row in read(HERE / "origin_words.csv"):
        found[row["Lexeme"]].append(row)
    return found


def placed():
    """(meaning, form) -> the lexemes of that form."""
    return {(row["Meaning"], row["Form"]): row["Lexemes"].split("+") for row in read(HERE / "origin_forms.csv")}


def note(row):
    """Which dictionary word it is; where the word was borrowed from just that one, the link says so already."""
    book = BOOKS.get(row["Source"].split("[")[0])
    same = f"the same word as {row['Word']} ‘{row['Meaning']}’ in {book}" if row["Word_ID"] and book else ""
    return "; ".join(filter(None, ["" if row["Word_ID"] == row["Etymon_ID"] and row["Kind"] == "borrowed" else same, row["Notes"]]))


def links(form_id, names, words):
    """The rows of the sidecar for one word of the survey."""
    def link(row, **more):
        return {"Form_ID": form_id, "Etymon_ID": row["Etymon_ID"], "Kind": row["Kind"], "Rank": "1", "Status": row["Status"],
                "Source": ";".join(filter(None, [row["Source"], CLAUDE])), "Notes": note(row), "Pos": row["Pos"], **more}

    if len(names) == 1:
        return [link(row) for row in words[names[0]]]
    parts = [words[name][0] for name in names]
    if len(set(names)) == 1:      # a word said twice
        return [link(parts[0], Etymon_ID=parts[0]["Word_ID"] or parts[0]["Etymon_ID"], Kind="derived", Notes="", Pos="")]
    return [link(part, Etymon_ID=part["Word_ID"] or part["Etymon_ID"], Kind="component", Notes=part["Notes"], Pos=str(pos))
            for pos, part in enumerate(parts, 1)]


def surveyed():
    """(ID, meaning, form) of the survey's words in the compiled tables.

    The form is what the letter table makes of the survey's own spelling, also where the tables were built with an
    older one or before a slip of the survey was put right. Where a village gave the same answer twice, only the
    first counts, because the build joins the two.
    """
    csv.field_size_limit(10 ** 9)
    meant = {row["Form"]: row["New_Form"] for row in read(CORRECTIONS) if row["Entry_Key"].startswith("sdml2026:")}
    letters, heard = Tokenizer(str(DATA / "conversion/sdml.txt")), set()
    with open(DATA / "cldf/forms.csv", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if not row["Source"].startswith("sdml2026[") or row["Status"] == "entry":
                continue
            printed = row["Original"].split("; ")[0]
            printed = meant.get(printed, printed)
            form = normalize("NFC", letters(printed, column="IPA").replace(" ", "").replace("#", " "))
            village = next(tag for tag in row["Tags"].split(";") if tag.startswith("dialect:")).split()[0]
            if (village, row["Gloss"], form) not in heard:
                heard.add((village, row["Gloss"], form))
                yield row["ID"], row["Gloss"], form


def in_a_set():
    """The words that one of Jambu's own cognate sets has."""
    return {row["Form_ID"] for path in (DATA / "data/cognate-sets").glob("*-words.csv") for row in read(path)}


def sidecar(forms):
    words, where, elsewhere = lexemes(), placed(), in_a_set()
    return [row for form_id, meaning, form in sorted(forms) if (meaning, form) in where and form_id not in elsewhere
            for row in links(form_id, where[meaning, form], words)]


def same(one, other):
    """Whether two lists of links agree. A rebuild writes permanent IDs for the names of the loans' source words."""
    def plain(rows):
        return [{**row, "Etymon_ID": ""} if row["Source"] == CLAUDE else row for row in rows]
    return plain(one) == plain(other)


if __name__ == "__main__":
    rows = sidecar(surveyed())
    linked = len({row["Form_ID"] for row in rows})
    if "--install" in sys.argv[1:]:
        with open(SIDECAR, "w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {len(rows):,} links of {linked:,} words")
    else:
        agree = SIDECAR.exists() and same(read(SIDECAR), rows)
        print(f"{len(rows):,} links of {linked:,} words; the etymology file {'agrees' if agree else 'says something else'}")
        sys.exit(not agree)
