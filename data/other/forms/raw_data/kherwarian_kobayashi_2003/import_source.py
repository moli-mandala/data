#!/usr/bin/env python3
"""Install the word tables of Kobayashi, Murmu & Osada 2003 (JAAS 66: 331-364).

``checked.tsv`` has one line per questionnaire item and one column per speaker.  Its text comes
from SEAlang's copy, but every cell was compared by eye with the printed tables;
``sealang-comparison.json`` lists the cells that had to be corrected.  ``prompts.tsv`` gives the
English prompt and, where the English is repeated or misleading, the sense of the Hindi prompt.

    python3 data/other/forms/raw_data/kherwarian_kobayashi_2003/import_source.py --install
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, optional, row, sha256, split_top_level  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-kobayashi-kherwarian"
SOURCE = "kobayashi2003kherwarian"
PDF_URL = "https://tufs.repo.nii.ac.jp/record/1980/files/jaas066014.pdf"
PDF_SHA256 = "c38838a9170fd46474bd58318c75f8e30bfb24160b2c2fbed5c589c10277da71"
SEED = 20030347

# speaker: (language, dialect id, dialect name); the ids are registered in cldf/dialects.csv
SPEAKERS = {
    "Hf1": ("ho", "kherwarian2003-malidu", "Ma'lidu"),
    "Hf3": ("ho", "kherwarian2003-ghoraduba", "Ghoraduba"),
    "Hf2": ("ho", "kherwarian2003-ghatshila", "Ghatshila"),
    "Mm1": ("mu", "kherwarian2003-darigutu", "Darigutu (Hasada)"),
    "Mm2": ("mu", "kherwarian2003-bandugara", "Bandugara (Hasada)"),
    "Mm3": ("mu", "kherwarian2003-ambajhariya", "Ambajhariya (Tamar)"),
    "Mf1": ("mu", "zoller-mu-shundil", "Shundil"),
    "Sf1": ("sa", "kherwarian2003-kadma", "Kadma"),
    "Sm1": ("sa", "kherwarian2003-heben", "Heben"),
    "Sm2": ("sa", "kherwarian2003-tikahara", "Tikahara"),
    "Sm3": ("sa", "kherwarian2003-hatsara", "Hatsara"),
    "Sm4": ("sa", "kherwarian2003-simoldohi", "Simoldohi"),
}
# Printed page -> 0-based index of its first item.
PAGES = {
    "ho": {347: 0, 348: 52, 349: 103, 350: 159, 351: 212, 352: 264},
    "mu": {353: 0, 354: 51, 355: 105, 356: 158, 357: 210, 358: 258},
    "sa": {359: 0, 360: 47, 361: 97, 362: 146, 363: 194, 364: 239},
}
WRITTEN = "Written by the speaker on the questionnaire but not recorded."
PARTLY = "Printed {}: the speaker wrote the bracketed part, but it was not heard in the recording."


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def page(language: str, index: int) -> int:
    return max(number for number, first in PAGES[language].items() if index >= first)


def answers(cell: str) -> list[tuple[str, str]]:
    """The comma-separated answers of one cell, each with the note it needs."""
    found = []
    for piece in split_top_level(cell, ","):
        if piece.startswith("(") and piece.endswith(")") and piece.count("(") == 1:
            found += [(form, WRITTEN) for form in split_top_level(piece[1:-1], ",")]
        else:
            found.append((piece, PARTLY.format(piece) if "(" in piece else ""))
    return found


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    prompts = read("prompts.tsv")
    for speaker, (language, dialect_id, dialect_name) in SPEAKERS.items():
        tag = dialect_tag(language, dialect_id, dialect_name)
        for index, (cells, prompt) in enumerate(zip(read("checked.tsv"), prompts, strict=True)):
            number, cell = cells["number"], cells[speaker]
            if number != prompt["number"]:
                raise ValueError(f"prompt order differs at {number}")
            record = f"kobayashi-kherwarian-2003:{speaker}:{number}"
            entry = {"record": record, "raw": {"page": page(language, index), "number": number,
                     "prompt": prompt["prompt"], "hindi": prompt["hindi"], "speaker": speaker,
                     "cell": cell}, "keys": []}
            audit.append(entry)
            if not cell:
                entry.update(status="excluded", reason="no answer printed")
                continue
            entry["status"] = "ingested"
            hindi = f"Hindi prompt: {prompt['hindi']}." if prompt["hindi"] else ""
            for position, (form, note) in enumerate(answers(cell), 1):
                key = record + (f":answer:{position}" if position > 1 else "")
                written, *heard = optional(form)
                readings = [(heard[0], key, ""), (written, f"{key}:written", key)] if heard else [(form, key, "")]
                for reading, reading_key, base in readings:
                    rows.append(row(
                        language, reading, prompt["prompt"],
                        f"{SOURCE}[p. {page(language, index)}, item {number}, speaker {speaker}]", reading_key,
                        notes=" ".join(filter(None, [hindi, note])), variant_of=base,
                        tags=[tag, "uncertain" if "?" in form else ""]))
                    entry["keys"].append(reading_key)
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"article": {"url": PDF_URL, "sha256": PDF_SHA256, "retrieved": "2026-12-31"},
              **{name: sha256(HERE / name)
                 for name in ("checked.tsv", "prompts.tsv", "sealang-comparison.json")}}
    summary = finish(STEM, HERE, "kobayashi-kherwarian", rows, audit, seed=SEED, inputs=inputs,
                     install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
