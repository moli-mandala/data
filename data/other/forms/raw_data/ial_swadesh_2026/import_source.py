#!/usr/bin/env python3
"""Install the "Swadesh Word List" of the IAL Trust, Karachi: 207 meanings in twelve languages of Pakistan.

``words.tsv`` is the table as the web page has it, and ``readings.tsv`` corrects or completes single
cells.  README.md explains both.

    python3 data/other/forms/raw_data/ial_swadesh_2026/import_source.py --install
"""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20270101-ial-swadesh"
SOURCE = "ial2026swadesh"
PAGE = "https://www.ialtrust.org/swadeshlanguagelist/"
SEED = 207
LANGUAGES = {  # column: language, name in the keys, dialect
    "Balochi Southern": ("Bal", "balochi", ("ial-bal-southern", "Southern Balochi")),
    "Punjabi": ("P", "punjabi", None),
    "Saraiki": ("srk", "saraiki", None),
    "Marwari Northern": ("Marw", "marwari-n", ("ial-marw-northern", "Northern Marwari (Pakistan)")),
    "Sindhi": ("S", "sindhi", None),
    "Dhatki": ("thar", "dhatki", None),
    "Kachhi Koli": ("kachi_koli", "kachi-koli", None),
    "Marwari Southern": ("Marw", "marwari-s", ("ial-marw-southern", "Southern Marwari (Pakistan)")),
    "Oadki": ("od", "odki", None),
    "Parkari": ("parkari_koli", "parkari-koli", None),
    "Thradri Koli": ("WK", "tharadari-koli", ("grainger-wk-tharadari", "Tharadari Koli")),
    "Aer": ("aer", "aer", None),
}
# Cells whose answers are forms of one word.
ONE_WORD = {
    "Punjabi": "4 5 204", "Saraiki": "61", "Marwari Northern": "202", "Dhatki": "69 202", "Kachhi Koli": "173",
    "Marwari Southern": "39 44 59 140 202 204", "Thradri Koli": "60", "Aer": "39 42 59 63 204",
}
CLASSES = {  # by number, the last one wins
    "noun": (36, 207), "verb": (92, 146), "adj": (17, 21), "num": (22, 26), " adj": (27, 35), "  adj": (172, 176),
    "   adj": (180, 200), "adv": (197, 198), "postp": (201, 203), "conj": (204, 206), " noun": (207, 207),
}
WORDS = {
    1: ("I", "pron 1sg"), 2: ("you (singular)", "pron 2sg"), 3: ("he", "pron 3sg"), 4: ("we", "pron 1pl"),
    5: ("you (plural)", "pron 2pl"), 6: ("they", "pron 3pl"), 7: ("this", "pron demonstrative prox"),
    8: ("that", "pron demonstrative dist"), 9: ("here", "adv"), 10: ("there", "adv"), 11: ("who", "pron interr"),
    12: ("what", "pron interr"), 13: ("where", "adv interr"), 14: ("when", "adv interr"), 15: ("how", "adv interr"),
    16: ("not", "adv neg"), 38: ("human being, person", "noun"), 58: ("bark (of a tree)", "noun"), 66: ("fat, grease", "noun"),
    123: ("to lie (down)", "verb"), 169: ("to burn", "verb"), 192: ("dull, blunt", "adj"), 199: ("right (side)", "adj"),
    200: ("left (side)", "adj"),
}
OTHER_GLOSSES = {("Parkari", 123): "to tell a lie"}
SENTENCE = re.compile(r"^u (.+) (?:hoɛ|t̪ʰjo)$")  # Aer: "he is …ing", "he has …"


def sounds(printed: str) -> str:
    """One letter for each sound: no marks of stress, dental place or hiatus, ʰ for every breath after a stop."""
    text = unicodedata.normalize("NFD", printed)
    text = re.sub(r"[ˈ.ʔ\u032a\u031d\u031e\u030a]", "", text)
    text = text.replace("α", "ɑ").replace("ǝ", "ə").replace("ɩ", "i").replace(":", "ː").replace("hː", "h")
    text = re.sub(r"(ə\u0303?)ː", r"\1", text)  # "forest", "tooth": the letters have a short vowel
    text = re.sub(r"(?<=[bdɖgɡptʈkʧʤ])h", "ʰ", text).replace("ʱ", "ʰ")
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def cells() -> dict[tuple[str, int], tuple[str, str]]:
    found = {}
    for line in tabbed(HERE / "words.tsv"):
        for language in LANGUAGES:
            found[language, int(line["No"])] = (line.get(language, ""), line.get(f"{language} (IPA)", ""))
    return found


def parts(cell: str) -> list[str]:
    return [part.strip(" *") for part in re.split(r"[,،/]|\. ", cell) if part.strip(" *")]


def readings() -> dict[tuple[str, int], tuple[list[list[tuple[str, str]]], str]]:
    """Corrected cells: the words of a cell, each with its forms as (letters, phonetic spelling), and a remark."""
    found = {}
    for line in tabbed(HERE / "readings.tsv"):
        words = [] if line["Answers"] == "-" else [
            [tuple(side.strip() for side in form.partition("=")[::2]) for form in re.split(r"(?:^| )~ ", word)]
            for word in line["Answers"].split(" ; ")]
        found[line["Language"], int(line["No"])] = (words, line["Remark"])
    return found


def answers(language: str, number: int, letters: str, phonetic: str) -> list[list[tuple[str, str]]]:
    """The words of a cell that needs no correction."""
    written, spoken = parts(letters), parts(phonetic)
    if written and len(written) != len(spoken):
        raise ValueError(f"{language} {number}: {len(written)} words in letters, {len(spoken)} in phonetic spelling")
    forms = list(zip(written or [""] * len(spoken), spoken))
    return [forms] if str(number) in ONE_WORD.get(language, "").split() else [[form] for form in forms]


def meaning(number: int, asked: str) -> tuple[str, str]:
    if number in WORDS:
        return WORDS[number]
    kind = [name.strip() for name, (low, high) in CLASSES.items() if low <= number <= high][-1]
    text = re.sub(r" \((noun|verb|adj)\)$", "", asked)
    return (f"to {text}" if kind == "verb" else text), kind


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    asked = {int(line["No"]): line["English"] for line in tabbed(HERE / "words.tsv")}
    table, corrected = cells(), readings()
    for language, (jambu, name, dialect) in LANGUAGES.items():
        place = dialect_tag(jambu, *dialect) if dialect else ""
        for number, english in asked.items():
            letters, phonetic = table[language, number]
            words, remark = corrected.get((language, number)) or (answers(language, number, letters, phonetic), "")
            printed = {sounds(part): part for part in parts(phonetic)}
            gloss, kind = meaning(number, english)
            gloss = OTHER_GLOSSES.get((language, number), gloss)
            keys: list[str] = []
            for word in words:
                first = ""
                for written, spoken in word:
                    note, tags = remark, kind.split()
                    if sentence := SENTENCE.match(spoken):
                        note, tags = f"The list has a sentence, “{spoken}”.", [*tags, "participle"]
                        spoken = sentence[1]
                    form = sounds(spoken)
                    key = f"{SOURCE}:{name}:{number:03}" + (f":{len(keys) + 1}" if keys else "")
                    tags += ["multiword-expression"] if " " in form else []
                    rows.append(row(jambu, form, gloss, f"{SOURCE}[no. {number}]", key, native=written,
                                    phonemic=printed.get(form, spoken if not written else ""), notes=note,
                                    variant_of=first, tags=[*tags, place]))
                    first = first or key
                    keys.append(key)
            audit.append({"record": f"{SOURCE}:{name}:{number:03}", "raw": " | ".join([english, letters, phonetic]),
                          "status": "ingested" if keys else "no word given", **({"keys": keys} if keys else {})})
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"page": PAGE, **{name: sha256(HERE / name) for name in ("words.tsv", "readings.tsv")}}
    summary = finish(STEM, HERE, "ial-swadesh", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
