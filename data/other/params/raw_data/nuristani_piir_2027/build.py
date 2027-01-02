#!/usr/bin/env python3
"""Proto-Indo-Iranian forms for the inherited words of the Nuristani languages.

The hand-made tables beside this script:

* ``etyma.csv``  one row per new form: key, form in Jambu's notation, meaning, the form as the source
                 prints it, the source with its place, and a remark for the entry text;
* ``pages.csv``  every cited English Wiktionary page with its revision and the line that prints the form.

Usage, from the root of the data repository::

    uv run python data/other/params/raw_data/nuristani_piir_2027/build.py            # check only
    uv run python data/other/params/raw_data/nuristani_piir_2027/build.py --install  # write the files

``--install`` writes the forms and their entry texts. A second run changes nothing. Which word goes under
which form stands in ``data/nuristani_origins.csv``, which ``nuristani_origins.py`` applies in every build.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]

STEM = "20270101-nuristani-piir"
PARAMS = ROOT / "data/other/params"
TEXTS = ROOT / "data/other/entry_texts"

#: Strand's forms that ``house`` cannot respell alone: one without its final hyphen, one where a prefix
#: is joined by a hyphen that is no syllable boundary, and two where the vowel i or u is a consonant.
BY_HAND = {
    "*aika˜-dača": "aykandaća-", "*čup": "ćup-", "*tri-an-a-": "triana-", "*daru-i-": "darwi-",
}


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def house(printed: str) -> str:
    """Strand's spelling of a Proto-Aryan form, rewritten in the notation of Jambu's forms.

    Strand writes č ǰ for the sounds that Jambu writes ć ȷ́, and k̂ ĝ for č ǰ; a circumflex or a colon for
    a long vowel, a stroke before the vowel that has the accent, ɦ for H, a tilde for a nasal without a
    place of its own, and hyphens between the parts of a word.
    """
    text = unicodedata.normalize("NFD", re.sub("['ʹ`]", "′", re.sub(r"[ *]", "", printed)))
    text = re.sub("r[\u0325\u0329]", "R", text)
    text = text.replace("k\u0302", "1").replace("g\u0302", "2")
    text = unicodedata.normalize("NFC", text)
    text = text.replace("č", "ć").replace("ǰ", "ȷ\u0301").replace("1", "č").replace("2", "ǰ")
    text = text.replace("ʱ", "ʰ").replace("ɦ", "H").replace("ŋ", "n")
    first, last = text.startswith("-"), text.endswith("-")
    text = text.replace("-", "").replace("R:", "RH")
    text = re.sub("([tkp])h", "\\1ʰ", text)
    text = text.replace("â", "ā").replace("a:", "ā").replace("i:", "ī").replace("u:", "ū").replace("ḥ", "s")
    text = re.sub("′([aāiīuūeR])", "\\1\u0301", text).replace("v", "w")
    # i and u are consonants beside another vowel
    text = re.sub("([aā]\u0301?)i(?=[^aāiu]|$)", "\\1y", text)
    text = re.sub("([aā]\u0301?)u(?=[^aāiu]|$)", "\\1w", text)
    text = re.sub("(?<=[aāuū\u0301])i(?=[aāuū])", "y", text)
    text = re.sub("(?<=[aāiī\u0301])u(?=[aāiī])", "w", text)
    text = re.sub("(?<=[^aāiuyw\u0301])i(?=[aā])", "iy", text)
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).replace("e\u0301", "a\u0301y"))
    text = text.replace("e:", "e").replace("e", "ay").replace("\u0154", "R\u0301")
    text = re.sub("˜(?=[pbm])", "m", text).replace("˜", "n")
    for two, one in (("aā", "ā"), ("aá", "ā\u0301"), ("aa", "ā"), ("āá", "ā\u0301"), ("āā", "ā")):
        text = text.replace(two, one)
    text = re.sub("(?<=[Rrš])(\u0301?)ṇ", "\\1n", text)
    text = text.replace("R\u0301", "r\u0325\u0301").replace("R", "r\u0325")
    return unicodedata.normalize("NFC", ("-" if first else "") + text + ("-" if last else ""))


def page_of(citation: str) -> tuple[str, str]:
    """``wiktionary-20261201[अङ्ग, revision 93636501]`` → page and revision."""
    return re.fullmatch(r"wiktionary-20261201\[(.+), revision (\d+)\]", citation).groups()


class Tables:
    def __init__(self) -> None:
        self.etyma = table(HERE / "etyma.csv")
        self.pages = {(page["Title"], page["Key"]): page for page in table(HERE / "pages.csv")}

    def problems(self) -> list[str]:
        found = []
        for number, row in enumerate(self.etyma, 1):
            key, form, work = row["Key"], row["Form"], row["Source"].split("[")[0]
            if key != f"npiir-{number:03d}":
                found.append(f"{key}: the keys are not in order")
            if unicodedata.normalize("NFC", form) != form or re.search(r"[*,\s:′ʱɦâ]", form):
                found.append(f"{key}: {form} is not in the notation of the table")
            if not row["Gloss"] or not row["Printed"].startswith("*"):
                found.append(f"{key}: no meaning, or no printed form")
            if work == "strand":
                if row["Source"] != f"strand[s.v. {row['Printed']}]":
                    found.append(f"{key}: cited under another form than the printed one")
                if BY_HAND.get(row["Printed"], house(row["Printed"])) != form:
                    found.append(f"{key}: {row['Printed']} gives {house(row['Printed'])}, not {form}")
            elif work == "wiktionary-20261201":
                title, revision = page_of(row["Source"])
                page = self.pages.get((title, key))
                if page is None or page["Revision"] != revision:
                    found.append(f"{key}: no record of the page {title}, revision {revision}")
                elif row["Printed"].rstrip("-") not in unicodedata.normalize("NFC", page["Excerpt"]):
                    found.append(f"{key}: the recorded line of {title} does not print {row['Printed']}")
            elif not re.fullmatch(r"halfmann2025\[p\. \d+(, \d+)*\]|nured\[page \d+, revision \d+, [\d-]+\]", row["Source"]):
                found.append(f"{key}: no place in {row['Source']}")
        forms = Counter(row["Form"] for row in self.etyma)
        found += [f"{form} has {n} keys" for form, n in forms.items() if n > 1]
        cited = {(page_of(r["Source"])[0], r["Key"]) for r in self.etyma if r["Source"].startswith("wiktionary")}
        found += [f"{key}: {title} is recorded but not cited" for title, key in self.pages if (title, key) not in cited]
        return found


def star(form: str) -> str:
    return "\\*" + re.sub(r"([_*\[\]])", r"\\\1", form.lstrip("*"))


def entry_text(row: dict[str, str]) -> str:
    work, place = re.fullmatch(r"([^\[]+)\[(.*)\]", row["Source"]).groups()
    printed = star(row["Printed"])
    if work == "strand":
        said = f"Strand prints {printed}, rewritten here in Jambu's notation."
    elif work == "halfmann2025":
        pages = place.removeprefix("p. ")
        said = f"Reconstructed by Halfmann (2025, p. {pages}) as {printed}."
    elif work == "nured":
        said = f"Reconstructed in the Nuristani Etymological Dictionary ({place.split(',')[0]}) as {printed}."
    else:
        said = f"Printed as {printed} in English Wiktionary (s.v. {page_of(row['Source'])[0]})."
    meaning = row["Gloss"] if row["Gloss"].startswith("(") else f"‘{row['Gloss']}’"
    text = f"**Proto-Indo-Iranian {star(row['Form'])}** {meaning}. {said}"
    return f"{text} {row['Remark']}".rstrip()


def node_rows(t: Tables) -> list[list[str]]:
    return [[row["Key"], "Indo-ir", row["Form"], row["Gloss"], row["Source"]] for row in t.etyma]


def text_rows(t: Tables) -> list[dict[str, str]]:
    return [dict(Form_ID=row["Key"], Position="1", Kind="etymology", Format="markdown",
                 Content=entry_text(row), Source=row["Source"]) for row in t.etyma]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help="write the forms and their entry texts")
    args = parser.parse_args()
    t = Tables()
    for problem in (problems := t.problems()):
        print(problem)
    if problems:
        return 1
    print(f"{len(t.etyma)} forms:", dict(Counter(row["Source"].split("[")[0] for row in t.etyma)))
    if args.install:
        with (PARAMS / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(node_rows(t))
        with (TEXTS / f"{STEM}.csv").open("w", encoding="utf-8", newline="") as stream:
            texts = text_rows(t)
            writer = csv.DictWriter(stream, list(texts[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(texts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
