#!/usr/bin/env python3
"""Install the Memoni Living Dictionary of Aleena Yousuf (Living Tongues Institute for Endangered Languages).

entries.tsv       the 444 entries of the public snapshot; the columns after Word_Class say how an entry is read
lesson-words.tsv  words that stand only in the dictionary's sixteen grammar lessons, and the pronouns, the
                  postpositions and the forms of "to be" from there

README.md explains the spelling and what is left out.

    python3 data/other/forms/raw_data/memoni_living_2026/import_source.py --install
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "sindh_batch_2026")]

from sindh_sources import arguments, finish, row, sha256, tabbed  # noqa: E402

STEM = "20261231-memoni-living"
SOURCE = "living-memoni2026"
SNAPSHOT = "https://snapshots.livingdictionaries.app/dictionaries/memoni.db.gz"
SNAPSHOT_SHA256 = "fef3ed78b9d331fe9f86f43f381f308c12ab4fad3c67f2c8d786526b9033e2df"
SEED = 2026
NOTES = {
    "ghareeb": "The dictionary gives “smart” here and has garib ‘poor’ in another entry.",
    "winnu": "The dictionary also has deenu ‘to give’.",
}


def spelling(typed: str) -> str:
    """Capitals are ordinary letters, except N, which marks a nasal vowel."""
    return "".join(letter if letter == "N" else letter.lower() for letter in typed)


def dictionary(rows: list, audit: list) -> dict[str, str]:
    """One row for each word; entries that repeat a word with another meaning are cited together."""
    by_form: dict[str, list] = {}
    for line in tabbed(HERE / "entries.tsv"):
        record = {"record": f"{SOURCE}:{line['Entry']}",
                  "raw": " | ".join([line["Memoni"], line["English"], line["Word_Class"]])}
        if line["Not_Installed"]:
            audit.append({**record, "status": f"not installed: {line['Not_Installed']}"})
            continue
        form, reference = spelling(line["Memoni"]), f"{SOURCE}[entry {line['Entry']}]"
        if item := by_form.get(form):
            item[3] = "; ".join(dict.fromkeys([*item[3].split("; "), line["Gloss"]]))
            item[7] += f";{reference}"
            item[14] = " ".join(dict.fromkeys([*item[14].split(), *line["Tags"].split()]))
            audit.append({**record, "status": "the same word as an earlier entry", "shared": [item[10]]})
            continue
        by_form[form] = row("memoni", form, line["Gloss"], reference, record["record"],
                            notes=NOTES.get(form, ""), tags=line["Tags"].split())
        rows.append(by_form[form])
        audit.append({**record, "status": "ingested", "keys": [record["record"]]})
    return {form: item[10] for form, item in by_form.items()}


def lessons(rows: list, audit: list, dictionary_keys: dict[str, str]) -> None:
    for number, line in enumerate(tabbed(HERE / "lesson-words.tsv"), 1):
        record = f"{SOURCE}:lesson:{number}"
        note, first = line["Note"], ""
        if note.startswith("~"):  # another spelling of a word of the dictionary
            note, first = "", dictionary_keys[note[1:]]
        keys = []
        for turn, form in enumerate(line["Memoni"].split(", "), 1):
            keys.append(record + (f":v{turn}" if turn > 1 else ""))
            rows.append(row("memoni", spelling(form), line["Gloss"], f"{SOURCE}[grammar lesson {line['Lesson']}]", keys[-1],
                            notes=note, variant_of=keys[0] if turn > 1 else first, tags=line["Tags"].split()))
        audit.append({"record": record, "status": "ingested", "keys": keys, "raw": f"{line['Memoni']} | {line['Gloss']}"})


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    lessons(rows, audit, dictionary(rows, audit))
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"snapshot": SNAPSHOT, "snapshot_sha256": SNAPSHOT_SHA256,
              **{path.name: sha256(path) for path in sorted(HERE.glob("*.tsv"))}}
    summary = finish(STEM, HERE, "memoni-living", rows, audit, seed=SEED, inputs=inputs, install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
