#!/usr/bin/env python3
"""Install Lasa Majhi's Santali-Odia dictionary (1995, in the printing of 2018).

``entries.csv`` has every entry of the book: the printed page, the number of the entry on it, the headword
as printed, its single spellings where the headword holds more than one, which of its letters ଳ are the l
of a loan, the part of speech from the book's label, the Odia explanation, an English meaning made for
Jambu from it, and a remark.  ``examples.csv`` has the sentences and phrases that the book adds to some
entries; they give no rows.  Both were read once from the page images (see README.md) and are now edited by
hand; everything else follows from them.

    uv run python data/other/forms/raw_data/majhi_santali_2018/import_source.py --install
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026"), str(HERE.parent)]

from common import arguments, finish, row, sha256  # noqa: E402
from odia_tribal_2018.import_source import CONSONANTS, DOTTED, SIGNS, VOWELS  # noqa: E402

STEM = "20270102-majhi-santali"
SOURCE = "majhi2018santali"
SEED = 20181104
ENTRY = ["page", "item", "word", "forms", "lateral", "pos", "odia", "gloss", "remark"]
EXAMPLE = ["page", "item", "santali", "odia", "english"]
PDF = "649e8034f7b64a8574d9385d4212c813a6f859e599b704bc35e996abd9d5ee21"

HALANT, NUKTA, CANDRABINDU, ANUSVARA, VISARGA = "\u0b4d", "\u0b3c", "\u0b01", "\u0b02", "\u0b03"
TILDE, DOT_BELOW, NO_JOINER = "\u0303", "\u0323", "\u200c"
CHECKED = {"ଦ": "t’", "ଜ": "c’", "ବ": "p’"}
GLIDES = {"ୟ": "y", "ୱ": "w"}
# ୱ keeps its vowel in these words, which are Persian and Sanskrit
FULL = {"ବେୱଜିବ୍", "ବେୱରିସ୍", "ନେୱଧରମ୍"}
# exclamations in which ଃ is the breath of Odia ଆଃ and not the checked k’
BREATH = {"ଅଃ", "ଅହଃ", "ଆଃ", "ଇଃ", "ଇଃ ଇଃ", "ଉଁହୁଁଃ", "ବାବାଃ", "ହିର୍ହାଃ"}
# ଇଂ or ଇ in the Odia text marks an English word
ENGLISH = re.compile(r"(?<![\u0b00-\u0b7f])ଇଂ?(?![\u0b00-\u0b7f])")
# label in front of the Odia text; the column ``pos`` has it
LABEL = re.compile(
    r"^(?:(?:କ୍ରିଂ|କ୍ରି|କି|ବିଂ|ବି|ସଂ|ସର୍ବ|ସ|ଅ|ପ୍ର|ଇଂ|ନି)\s*\.\s*,?\s*)+|^(?:କ୍ରି|ବିଂ|ବି)\s+(?=\S)")


def letters(word: str, lateral: list[bool]) -> str:
    """The Odia spelling letter by letter, with the values that the book's own signs have in Santali.

    ∞ is the checked k’; a point behind ା makes it ạ and says nothing behind other vowels; ଳ is ṛ, but ḷ in
    the loans for which ``lateral`` has True; a hyphen or a point before a last ଦ୍ ଜ୍ ବ୍ makes them the checked
    t’ c’ p’; ୱ, which never has a halant in this type, and ୟ are glides behind a vowel where :func:`glide` says
    so, but ୟ not behind i.
    """
    word = unicodedata.normalize("NFC", word).replace(NO_JOINER, "").replace("’", "")
    full, visarga = word in FULL, "h" if word in BREATH else "ḥ"
    out: list[str] = []
    vowel = None  # place of the last vowel in ``out``
    index = 0

    def bare(at: int) -> bool:
        """A consonant without a vowel stands at this place."""
        return word[at:at + 1] in CONSONANTS and word[at + 1 + (word[at + 1:at + 2] == NUKTA):][:1] == HALANT

    def glide(at: int) -> bool:
        """What stands here leaves ୟ or ୱ before it without a vowel: the end of the word, a vowel, or a consonant
        that has a vowel sign of its own or is not the last letter."""
        behind = word[at:at + 1]
        if behind in CONSONANTS:
            after = word[at + 1 + (word[at + 1:at + 2] == NUKTA):][:1]
            return after != HALANT and after not in ("", " ", "-")
        return behind in ("", " ", "-") or behind in VOWELS

    while index < len(word):
        char, behind = word[index], word[index + 1:index + 2]
        index += 1
        if char in CONSONANTS:
            letter = CONSONANTS[char]
            if behind == NUKTA:
                letter = DOTTED[char]
                index += 1
            elif char == "ଳ":
                letter = "ḷ" if lateral.pop(0) else "ṛ"
            follows = word[index:index + 1]
            if follows == HALANT:
                index += 1
                out.append(letter)
            elif follows and follows in SIGNS:
                index += 1
                out += [letter, SIGNS[follows]]
                vowel = len(out) - 1
            elif (char in GLIDES and not full and out and vowel == len(out) - 1 and (char == "ୱ" or out[vowel][0] not in "iī")
                  and glide(index + (follows == CANDRABINDU))):
                out.append(GLIDES[char])  # its ଁ goes to the vowel before it
            else:
                out += [letter, "a"]
                vowel = len(out) - 1
        elif char in VOWELS:
            out.append(VOWELS[char])
            vowel = len(out) - 1
        elif char == CANDRABINDU:
            out[vowel] += "" if TILDE in out[vowel] else TILDE
        elif char == ANUSVARA:
            out.append("ṁ")
        elif char == VISARGA:
            out.append(visarga)
        elif char == "∞":
            out.append("k’")
        elif char in "-.":
            last = bare(index) and word[index + 2:index + 3] in ("", " ", "-") or char == "-" and bare(index)
            if last and word[index] in CHECKED and (char == "-" or out[vowel][0] != "ā"):
                out.append(CHECKED[word[index]])
                index += 2
            elif char == ".":
                if out[vowel][0] == "ā":
                    out[vowel] = "a" + DOT_BELOW + out[vowel][1:]
            elif not last and index < len(word):
                out.append("-")
        elif char == " ":
            out.append(" ")
        else:
            raise ValueError(f"no rule for {char!r} in {word!r}")
    return unicodedata.normalize("NFC", "".join(out))


def table(path: Path, columns: list[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"{path.name}: expected the columns {columns}")
        return list(reader)


def words(record: dict[str, str]) -> list[list[tuple[str, str]]]:
    """The words of an entry, each a list of its spellings: printed and letter by letter.

    In ``forms`` a single bar parts the spellings of one word; behind a double bar stands another word that the
    entry gives with the same meaning.
    """
    spellings = record["forms"] or record["word"]
    loan = {int(number) for number in record["lateral"].split()}
    lateral = [number in loan for number in range(1, spellings.count("ଳ") + 1)]
    found = []
    for group in spellings.split(" || "):
        found.append([])
        for native in group.split(" | "):
            count = native.count("ଳ")
            own, lateral = lateral[:count], lateral[count:]
            found[-1].append((native, letters(native, own)))
    return found


def meaning(gloss: str) -> tuple[str, list[str], list[str]]:
    """The meaning without its marks, the tags that these stand for, and a note."""
    tags, notes = [], []
    if "(English word)" in gloss:
        gloss = re.sub(r"\s*\(English word\)", "", gloss)
        tags.append("loanword")
    doubtful = [sense.strip().lstrip("?") for sense in re.split(r";|^", gloss) if sense.strip().startswith("?")]
    if doubtful:
        whole = gloss.startswith("?") and len(doubtful) == len([sense for sense in gloss.split(";") if sense.strip()])
        notes.append("The meaning is uncertain" if whole else f"Uncertain: “{'; '.join(doubtful)}”")
        gloss = re.sub(r"(^|;\s*)\?", r"\1", gloss)
        tags.append("uncertain")
    return gloss, tags, notes


def prepare() -> tuple[list[list[str]], list[dict]]:
    records = table(HERE / "entries.csv", ENTRY)
    places = [(int(record["page"]), int(record["item"])) for record in records]
    if places != sorted(set(places)):
        raise ValueError("entries out of order or there twice")
    examples: dict[tuple[str, str], list[dict[str, str]]] = {}
    for example in table(HERE / "examples.csv", EXAMPLE):
        examples.setdefault((example["page"], example["item"]), []).append(example)
    if missing := set(examples) - {(record["page"], record["item"]) for record in records}:
        raise ValueError(f"examples of missing entries: {sorted(missing)[:5]}")
    rows, audit = [], []
    for record in records:
        place = f"{SOURCE}:p{record['page']}:{record['item']}"
        gloss, marks, remarks = meaning(record["gloss"])
        if ENGLISH.search(record["odia"]) and "loanword" not in marks:
            marks.insert(0, "loanword")
        raw = {key: record[key] for key in ("word", "forms", "odia", "gloss", "remark") if record[key]}
        entry = {"record": place, "status": "ingested", "keys": [], "raw": raw}
        if found := examples.get((record["page"], record["item"])):
            entry["examples"] = len(found)
        odia = LABEL.sub("", record["odia"]).strip()
        notes = "; ".join(filter(None, [f"Odia {odia}" if odia else "", *remarks, record["remark"]]))
        number = 0
        for spellings in words(record):
            first = None
            seen = set()
            for native, form in spellings:
                if (native, form) in seen:
                    raise ValueError(f"{place}: {native} is there twice")
                seen.add((native, form))
                number += 1
                key = place + (f":v{number}" if number > 1 else "")
                rows.append(row("sa", form, gloss, f"{SOURCE}[p. {record['page']}]", key, native=native, notes=notes,
                                variant_of=first or "", tags=[*record["pos"].split(), *marks]))
                entry["keys"].append(key)
                first = first or key
        audit.append(entry)
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"in.gov.tribals.74230": {"pdf_sha256": PDF, "entries": sha256(HERE / "entries.csv"),
                                       "examples": sha256(HERE / "examples.csv")}}
    summary = finish(STEM, HERE, "majhi-santali", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
