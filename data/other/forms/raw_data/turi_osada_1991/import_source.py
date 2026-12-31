#!/usr/bin/env python3
"""Install the Turi vocabulary of Osada 1991, "Father Ponette's Field Note on Turi".

``keyed.txt`` holds the printed vocabulary (pp. 176-189) line by line as ``gloss|form|remark``,
with ``# page`` headings.  The remark column is Osada's own: cognates he compares, page numbers in
Munda 1968, entry numbers in Pinnow 1959, and cross-references.

    python3 data/other/forms/raw_data/turi_osada_1991/import_source.py --install
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import arguments, finish, row, sha256  # noqa: E402
from dialects import dialect_tag  # noqa: E402

STEM = "20261231-osada-turi"
SOURCE = "osada1991turi"
PDF_URL = "https://tufs.repo.nii.ac.jp/record/1835/files/jaas042012.pdf"
PDF_SHA256 = "37efdb569f0135d1f07a5f8f302b64dd0df50ca2ce41052ae90e85e3d03079e6"
SEED = 19910176
TAG = dialect_tag("Turi", "turi_nawni1991", "Nawni (Raigarh)")

# Misprinted or unfinished glosses.
GLOSSES = {
    "beatiful (face)": "beautiful (face)",
    "to remeber": "to remember",
    "diarrheoa": "diarrhoea",
}
GLOSS_NOTES = {"to cry out in": ("to cry out", "The gloss is printed “to cry out in”.")}
# Cells with more than one form: (form, gloss or None for the printed one, variant of the first?,
# share of the remark: "all", "none" or a slice of Osada's text).
CELLS = {
    "saliva": [("todaˀ", "saliva (in mouth)", False, "none"),
               ("uli daˀ", "saliva (when falling)", False, "all")],
    "to stink": [("son", None, False, "all"), ("soan", None, True, "all")],
    "to plait (palms)": [("teṅ", None, False, "all")],
    "heart": [("korji", None, False, "none"), ("buka", None, False, "all")],
    "to refuse": [("kama", None, False, "all"), ("kayae", None, False, "all"),
                  ("kabua", None, False, "all"), ("kakoa", None, False, "all")],
    "hen": [("sim", None, False, "all"), ("eṅga sim", None, False, "none")],
    "bird": [("oreˀ", None, False, "all"), ("cenreˀ", None, False, "all")],
    "thin (man)": [("etaṅ", None, False, "none"), ("usu", None, False, "all")],
    "to sing antiphonally": [("pari", None, False, "none"), ("siriṅ", None, False, "all")],
}
CELL_NOTES = {"to plait (palms)": "Printed “teṅ (weave)”."}
NAMES = [
    (r"\bS\. M\. Ho\b", "Santali, Mundari and Ho"), (r"\bS\. Mu\. Ho\b", "Santali, Mundari and Ho"),
    (r"\bS\. M\. ", "Santali and Mundari "), (r"\bM\.? Ho\b", "Mundari and Ho"),
    (r"\bM\. om S\. Ho\b", "Mundari om, Santali and Ho"), (r"\bS\. Ho\b", "Santali and Ho"),
    (r"\bS\. ", "Santali "), (r"\bM\. ", "Mundari "), (r"\bMu (?=ungud)", "Mundari "),
    (r"\bSd\.? ", "Sadri "), (r"\bK\. ", "Kurux "),
]


def load() -> list[dict]:
    page, records = 0, []
    for line in (HERE / "keyed.txt").read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            page = int(line[1:])
            continue
        gloss, form, remark = line.split("|")
        records.append({"number": len(records) + 1, "page": page, "gloss": gloss, "form": form,
                        "remark": remark})
    return records


def explain(remark: str) -> tuple[str, str]:
    """Osada's remark as (note, etymology), with his abbreviations written out."""
    if not remark:
        return "", ""
    see = re.fullmatch(r"\(see (.+)\)\.?", remark)
    if see:
        # "see above/below" points at the neighbouring line and says nothing on its own
        target = GLOSSES.get(see[1].strip("“”") + " (face)", see[1]).replace(" (face)", "")
        target = target.replace("chidren", "children")
        return ("" if see[1] in ("above", "below") else f"See {target}."), ""
    if remark.startswith("“Go "):
        return f"Osada glosses the phrase {remark}.", ""
    if remark.startswith("(Sadri by Ponette"):
        return "", "Sadri according to Ponette, but Osada did not find it in the English-Sadri dictionary."
    if remark.startswith("c.f. Turi"):
        return "", "Osada compares Turi jʰaṭi in the Linguistic Survey of India."
    start = re.search(r"\b(?:Mu?|Pi):? ?(?=\d|[VK]-)", remark)
    compared, cited = (remark[:start.start()], remark[start.start():]) if start else (remark, "")
    parts = []
    compared = compared.strip(" ,.")
    if compared:
        for pattern, name in NAMES:
            compared = re.sub(pattern, name, compared)
        compared = re.sub(r"\. (?=(?:Mundari|Ho|Kurux)\b)", ", ", compared)
        compared = re.sub(r"(?<! and)(?<!,) (?=(?:Mundari|Ho|Kurux)\b)", ", ", compared)
        compared = re.sub(r"[.,] (?=“)", " ", compared)
        parts.append(f"Osada compares {compared}.")
    if cited:
        cited = cited.replace("(According to Mu: 41 it is a borrowing word from Indo-Aryan)",
                              "Munda 1968: 41 takes it as borrowed from Indo-Aryan")
        cited = re.sub(r"\bMu?: ?(?=\d|[VK]-)", "Munda 1968: ", cited)
        cited = re.sub(r"\bPi:? ?(?=\d|[VK]-)", "Pinnow 1959: ", cited)
        cited = re.sub(r"[.,] (?=Munda|Pinnow)", "; ", cited).replace(". (for", " (for").replace("58,112", "58, 112")
        parts.append(cited.strip(" .") + ".")
    return "", " ".join(parts)


def prepare() -> tuple[list[list[str]], list[dict]]:
    rows, audit = [], []
    for record in load():
        printed = record["gloss"]
        gloss, gloss_note = GLOSS_NOTES.get(printed, (GLOSSES.get(printed, printed), ""))
        note, etymology = explain(record["remark"])
        notes = " ".join(filter(None, [gloss_note, CELL_NOTES.get(printed, ""), note]))
        cell = CELLS.get(printed) or [(record["form"], None, False, "all")]
        if printed not in CELLS and re.search(r"[,()]", record["form"]):
            raise ValueError(f"unreviewed cell: {record}")
        base = f"osada-turi-1991:{record['number']}"
        keys = []
        for index, (form, own_gloss, is_variant, share) in enumerate(cell, 1):
            key = base + (f":v{index}" if index > 1 else "")
            rows.append(row("Turi", form, own_gloss or gloss, f"{SOURCE}[p. {record['page']}]", key,
                            notes=notes, etymology=etymology if share == "all" else "",
                            variant_of=base if is_variant else "", tags=[TAG]))
            keys.append(key)
        audit.append({"record": base, "status": "ingested", "raw": record, "keys": keys})
    return rows, audit


def main() -> None:
    args = arguments(__doc__)
    rows, audit = prepare()
    inputs = {"article": {"url": PDF_URL, "sha256": PDF_SHA256, "retrieved": "2026-12-31"},
              "keyed.txt": sha256(HERE / "keyed.txt")}
    summary = finish(STEM, HERE, "osada-turi", rows, audit, seed=SEED, inputs=inputs,
                     install=args.install)
    print({key: value for key, value in summary.items() if key != "inputs"})


if __name__ == "__main__":
    main()
