#!/usr/bin/env python3
"""Install the vocabulary of Nagaraja 1999, *Korku Language* (ILCAA, Tokyo), pp. 288-354.

``sealang.tsv`` is SEAlang's digital copy of the vocabulary, extracted with
``../munda_batch_2026/sealang.py``.  Pages 347-354 repeat 64 words with the Mundari words Nagaraja
compares; where such an entry repeats one of pp. 288-346, one row carries both pages.

    python3 data/other/forms/raw_data/korku_nagaraja_1999/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, optional, row, sha256  # noqa: E402
from sealang import read  # noqa: E402

STEM = "20261231-nagaraja-korku"
SOURCE = "nagaraja1999korku"
SNAPSHOT_SHA256 = "8bfd4edbfd6b340bdc7c06f9edb1106b94907167e314863a245d26c0600a6bfe"
SEED = 19990288

# Slips of the digital copy: a full stop read as a comma, doubled brackets, stray letters.
GLOSS_FIXES = [
    (r"\be,g[,„]+ ?", "e.g., "), (r"\beg,, ?", "e.g., "), (r"\bacc, ", "acc. "),
    (r"\betc,(?=$|\))", "etc."), (r"\binan,, ", "inan., "), (r"\bFa, ", "Fa. "),
    (r"^neighbours\); ", "neighbour(s); "), (r"\(j\)\)'$", "(j)'"), (r"wifeE$", "wife"),
    (r"^wakeup; getup$", "wake up; get up"), (r"^c pounding platform", "a pounding platform"),
    (r"\bof hoRa\b", "of hoɽa"), (r"\bof khaD\b", "of khaɖ"), (r"'oT'", "'oʈ'"), (r"on the day of$", "on the day of …"),
]
NOTE_FIXES = [(r"\bpos, suffix, pres, ", "pos. suffix, pres. "), (r"kindle; bum\b", "kindle; burn"),
              (r"moiaː d/", "moiaːd/"), (r"\.\"$", '"')]
# "a/b" inside one word of a phrase is spelled out; these cells need more than that.
CELLS = {
    "kaɖab~kaɖba": ["kaɖab", "kaɖba"],
    "ʈeɲj - ʈeɲj": ["ʈeɲj-ʈeɲj"],
    "kekerkeʈ -kakaːnɖo": ["kekerkeʈ-kakaːnɖo"],
    "aʈir/aʈr e": ["aʈir", "aʈre"],
    "kapaʈiy~u": ["kapaʈiyu~"],
    "silij [meɖa]": ["silij meɖa", "silij"],
}
# Headwords joined by "/" that are different words, not two shapes of one word.
SYNONYMS = {"kawdi/cikhor", "khaɖa/ɖega", "khaːʈ/koɖu", "khaːʈmola/kimaʈon", "coːja/coːban",
            "dama-dukɽa/dama-hindor", "haːl/haːlpata", "phuʈ/phulaʈiɲe", "jaːm/jambo",
            "tara/dora", "dukaːn iʈhaːc / dukaːndaːr", "thanaːɖ/thaːɖ", "thaːɖ/thanaːɖ",
            "baːriːkameʈ/baːriːbimeʈ", "ghanta-khanto/ghanta-"}


def headwords(printed: str) -> list[str]:
    if printed in CELLS:
        return CELLS[printed]
    bare = re.sub(r"(?<=\D)\d$", "", printed)  # homonym number
    if " ~ " in bare or " / " in bare:
        return re.split(r" [~/] ", bare)
    words = bare.split(" ")
    slashed = [index for index, word in enumerate(words) if "/" in word]
    if not slashed:
        return [bare]
    if len(slashed) > 1:
        raise ValueError(f"unreviewed headword: {printed}")
    index = slashed[0]
    return [" ".join([*words[:index], choice, *words[index + 1:]])
            for choice in words[index].split("/")]


def fix(text: str, rules) -> str:
    for pattern, new in rules:
        text = re.sub(pattern, new, text)
    return text


def comparison(note: str) -> str:
    if not note:
        return ""
    compared = fix(note.removeprefix("Has Mundari correspondence:").strip(), NOTE_FIXES)
    if not compared:
        return "Marked as having a Mundari correspondence; the digital copy does not give it."
    compared = re.sub(r"/([^\"“]+)/", lambda m: " / ".join(m[1].split("/")), compared, count=1)
    compared = re.sub(r"\"([^\"]*)\"", r"“\1”", compared)
    return f"Nagaraja compares Mundari {compared.rstrip('.')}."


def prepare() -> tuple[list[list[str]], list[dict]]:
    # The vocabulary lists "ha/hu/ho", "ho/ha/hu" and "hu/ha/ho" separately; one row per form is
    # kept, so an alternate that is already there is only given the new page.
    rows, audit, seen = [], [], {}
    for record in read(HERE / "sealang.tsv"):
        page, number = re.fullmatch(r"c1\.p(\d+)\.r\d+\.i(\d+)", record["item"]).groups()
        entry = {"record": f"nagaraja-korku-1999:{number}", "raw": record, "keys": []}
        audit.append(entry)
        printed, gloss = record["form"], fix(record["gloss"], GLOSS_FIXES)
        etymology = comparison(record["note"])
        base = ""
        readings = [form for word in headwords(printed) for form in optional(word)]
        for index, form in enumerate(dict.fromkeys(readings), 1):
            kept = seen.get((form, gloss))
            if kept:
                if f"p. {page}]" not in kept[7]:
                    kept[7] += f";{SOURCE}[p. {page}]"
                if etymology and not kept[9].startswith("Nagaraja compares"):
                    kept[9] = etymology
                entry.setdefault("merged_into", []).append(kept[10])
            else:
                key = entry["record"] + (f":v{index}" if index > 1 else "")
                kept = row("ko", form, gloss, f"{SOURCE}[p. {page}]", key, etymology=etymology,
                           variant_of=base if printed not in SYNONYMS else "")
                rows.append(kept)
                seen[form, gloss] = kept
                entry["keys"].append(key)
            base = base or kept[11] or kept[10]
        entry["status"] = "ingested" if entry["keys"] else "merged"
        if not entry["keys"]:
            entry["reason"] = "same form and gloss as an earlier entry"
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"SEAlang page": {"sha256": SNAPSHOT_SHA256, "retrieved": "2026-12-31"},
              "sealang.tsv": sha256(HERE / "sealang.tsv")}
    summary = finish(STEM, HERE, "nagaraja-korku", rows, audit, seed=SEED, inputs=inputs,
                     install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
