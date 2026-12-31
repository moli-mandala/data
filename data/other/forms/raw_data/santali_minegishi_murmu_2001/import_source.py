#!/usr/bin/env python3
"""Install Minegishi & Murmu 2001, *Santali Basic Lexicon with Grammatical Notes* (ILCAA, Tokyo).

``sealang.tsv`` is SEAlang's digital copy, extracted with ``../munda_batch_2026/sealang.py``.  The
speaker is the book's second author, from Singhbhum.  Minegishi's own 1990 list of the same
speaker (JAAS 39: 69-84) writes ``akʰriñ`` and ``iñ`` where this copy has ``akhriɲ`` and ``iJ``:
``Ch`` is an aspirate, and ``J`` is an unconverted ``ɲ``.  It also writes ``halaṅ`` 'pick up' and
``maṛaṅ te`` 'before', so the copy's ``nŋ`` is a plain ``ŋ``.

    python3 data/other/forms/raw_data/santali_minegishi_murmu_2001/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402
from sealang import read  # noqa: E402

STEM = "20261231-minegishi-santali"
SOURCE = "minegishi2001santali"
SNAPSHOT_SHA256 = "0443f37f69b9e64eb6e84a886370ff28ae1f52144ad95b3b7d5a790f2404fada"
SEED = 20010001
TAG = dialect_tag("sa", "zoller-sa-singhbhum", "Singhbhum")

# Letters the digital copy left unconverted or doubled, with a note where the reading is a guess.
FORMS = {
    "iJ": ("iɲ", ""),
    "ikə iJam": ("ikə iɲam", ""),
    "ayanŋ": ("ayaŋ", ""), "halanŋ": ("halaŋ", ""), "maɽanŋ te": ("maɽaŋ te", ""),
    "nowa-kko`": ("nowa-ko", "The digital copy has “nowa-kko`”."),
}


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit, seen = [], [], {}
    for record in read(HERE / "sealang.tsv"):
        page, number = re.fullmatch(r"c1\.p(\d+)\.r\.i(\d+)", record["item"]).groups()
        base = f"minegishi-santali-2001:{number}"
        entry = {"record": base, "raw": record, "keys": []}
        audit.append(entry)
        if record["note"]:
            raise ValueError(f"unreviewed note: {record}")
        form, note = FORMS.get(record["form"], (record["form"], ""))
        gloss = record["gloss"].replace("[text:something]", "").strip()
        gloss = re.sub(r" \[sic\]", "", gloss)
        pieces = re.split(r" ?/ |, ", re.sub(r"(?<=\D)\d$", "", form))  # drops homonym numbers
        for index, piece in enumerate(pieces, 1):
            kept = seen.get((piece, gloss))
            if kept:
                if f"p. {page}]" not in kept[7]:
                    kept[7] += f";{SOURCE}[p. {page}]"
                entry.setdefault("merged_into", []).append(kept[10])
                continue
            key = base + (f":v{index}" if index > 1 else "")
            kept = row("sa", piece, gloss, f"{SOURCE}[p. {page}]", key, notes=note,
                       variant_of=base if index > 1 else "",
                       tags=[TAG, "uncertain" if note else ""])
            rows.append(kept)
            seen[piece, gloss] = kept
            entry["keys"].append(key)
        entry["status"] = "ingested" if entry["keys"] else "merged"
        if not entry["keys"]:
            entry["reason"] = "same form and gloss as an earlier entry"
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"SEAlang page": {"sha256": SNAPSHOT_SHA256, "retrieved": "2026-12-31"},
              "sealang.tsv": sha256(HERE / "sealang.tsv")}
    summary = finish(STEM, HERE, "minegishi-santali", rows, audit, seed=SEED, inputs=inputs,
                     install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
