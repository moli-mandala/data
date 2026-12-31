#!/usr/bin/env python3
"""Import D. C. Sircar, *Indian Epigraphical Glossary* (Motilal Banarsidass, 1966).

The text is the typed edition of the Cologne Digital Sanskrit Dictionaries (``ieg.txt``, CC
BY-NC-SA 3.0), which is not redistributed here. Run from the git root (``data/``):

    python data/other/forms/raw_data/sircar_ieg_1966/import_source.py            # dry run
    python data/other/forms/raw_data/sircar_ieg_1966/import_source.py --install  # write outputs

``--zip`` (or ``$IEG_ZIP``) names a local copy of ``iegtxt.zip``; without it the archive is fetched
from Cologne into ``../tmp/sircar_ieg/``. Either way its SHA-256 is checked.

One row per headword and language, plus variant rows for the alternate headwords and spellings the
book prints. See README.md for the policy, ``languages.csv`` for the language of articles without
a printed label and ``editorial.csv`` for corrections to single records.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import parse  # noqa: E402

ROOT = HERE.parents[4]  # the git root (data/)
STEM = "20261231-sircar-ieg"
KEY = "sircar1966ieg"
URL = "https://www.sanskrit-lexicon.uni-koeln.de/scans/IEGScan/2020/downloads/iegtxt.zip"
ZIP_SHA256 = "c6e924ad483651c193c9c39777829994d00057b9542b1f67b161898c8f8be305"
MEMBER = "txt/ieg.txt"
CACHE = ROOT.parent / "tmp/sircar_ieg/iegtxt.zip"

FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes",
               "Source", "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key",
               "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
AUDIT_FIELDS = ["Record", "Page", "Status", "Headword", "Languages", "Language_Basis",
                "Entry_Keys", "Variants", "Gloss", "Etymology", "Citations", "References",
                "Left_Out", "Corrections", "Raw_SHA256"]
SAMPLE_SEED = "sircar-ieg-2026-12-31-r4"
SAMPLE_SIZE = 20
#: earlier draws, each compared with the page images; every error class was fixed before the next
SAMPLE_HISTORY = [
    {"seed": "sircar-ieg-2026-12-31", "size": 20, "material_errors": 1,
     "found": "a language label the parser did not know (record 3521), and a cross-reference left "
              "in a gloss (6851, not material); both rules were corrected for the whole book"},
    {"seed": "sircar-ieg-2026-12-31-r2", "size": 20, "material_errors": 0,
     "found": "nothing material, but the parser was changed afterwards, so another sample was drawn"},
    {"seed": "sircar-ieg-2026-12-31-r3", "size": 20, "material_errors": 2,
     "found": "a bracket that closes too early had put the meaning among the citations (3570), and "
              "the meaning of a Tamil compound had been given to the simple word (5655); a search "
              "found 11 articles with such brackets and some 20 with such compounds or prefixed "
              "forms, and all were corrected"},
]

#: articles that describe a hybrid word give it to the vernacular whose inscriptions use it
HYBRID = {"Sanskrit"}


def read_archive(argument: str | None) -> str:
    path = Path(argument or os.environ.get("IEG_ZIP") or CACHE)
    if not path.exists() and path == CACHE:
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    if not path.exists():
        raise SystemExit(f"{path} not found; download {URL} and pass --zip")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != ZIP_SHA256:
        raise SystemExit(f"unexpected SHA-256 {digest} for {path}")
    with zipfile.ZipFile(path) as archive:
        return archive.read(MEMBER).decode("utf-8")


def table(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def label_languages(names: str) -> list[str]:
    parts = re.split(r"\s*(?:-|\band\b|\bor\b)\s*", names)
    if len(parts) > 1:
        parts = [part for part in parts if part not in HYBRID]
    if set(parts) <= {"Pali", "Pāli", "Prakrit"} and "Prakrit" in parts:
        parts = ["Prakrit"]
    return list(dict.fromkeys(parse.LANGUAGES[part] for part in parts if parse.LANGUAGES[part]))


def headwords(head: str) -> list[str]:
    word = re.fullmatch(r"\{%([^%]*)%\}", head, re.S)
    parts = [part.strip() for part in re.sub(r"\s+", " ", word[1]).split(",")] if word else [""]
    if not all(re.fullmatch(r"[^()\[\]˚]+(?:-?[^()\[\]˚]+˚|˚)*", part) for part in parts):
        raise ValueError(f"unusual headword: {head}")  # to be settled in editorial.csv
    return parts


def build(text: str) -> tuple[list[dict], list[dict]]:
    decisions = {row["Record"]: row for row in table("languages.csv")}
    editorial: dict[str, dict[str, list[dict]]] = {}
    for row in table("editorial.csv"):
        editorial.setdefault(row["Record"], {}).setdefault(row["Kind"], []).append(row)
    records = parse.load(text)
    numbers = {record["L"] for record in records}
    assert {key.split("#")[0] for key in decisions} | set(editorial) <= numbers
    forms: list[dict] = []
    audit: list[dict] = []
    for record in records:
        edits = editorial.get(record["L"], {})
        built, row = build_record(record, decisions, edits)
        forms += built
        audit.append(row)
    keys = [form["Entry_Key"] for form in forms]
    assert len(keys) == len(set(keys)), "duplicate Entry_Key"
    return forms, audit


def build_record(record: dict, decisions: dict, edits: dict) -> tuple[list[dict], dict]:
    number, page = record["L"], int(record["pc"])
    body, corrections = parse.clean(record["body"])
    applied = [f"{old} → {new}" for old, new in corrections]
    for edit in edits.get("text", []) + edits.get("spelling", []):
        count = body.count(edit["Typed"])
        assert count == 1 or count and edit["Kind"] == "spelling", (number, edit)
        body = body.replace(edit["Typed"], edit["Read"])
        applied.append(f"{edit['Typed']} → {edit['Read']}".replace("{%", ""))
    head, raw_senses = parse.split_record(body)
    row = {field: "" for field in AUDIT_FIELDS}
    row.update(Record=number, Page=page, Headword=parse.plain(head),
               Raw_SHA256=hashlib.sha256(record["body"].encode()).hexdigest())
    decision = decisions.get(number, {})
    if edits.get("duplicate"):
        row.update(Status="excluded_duplicate_record", Left_Out=edits["duplicate"][0]["Reason"])
        return [], row
    if decision.get("Exclusion"):
        row.update(Status=f"excluded_{decision['Exclusion']}")
        return [], row
    if edits.get("headword"):
        words = edits["headword"][0]["Read"].split("|")
        applied.append(f"{parse.plain(head)} → {' | '.join(words)}")
    else:
        words = headwords(head)

    senses, bases = [], []
    for index, raw in enumerate(raw_senses, 1):
        citation, rest = parse.split_citation(raw)
        names, kind, rest = parse.split_label(rest)
        sense = parse.define(rest, words[0])
        sense["spellings"] = parse.spellings(rest, words[0])
        sense["citations"] = [citation] * bool(citation) + sense["citations"]
        chosen = decisions.get(f"{number}#{index}") or decision
        labelled = label_languages(names) if kind in {"label", "phrase"} else []
        if labelled:
            sense["languages"], basis = labelled, "label"
            if kind == "label" and re.search(r"-| and | or ", names):
                sense["hybrid"] = names
        elif chosen.get("Language_ID"):
            sense["languages"], basis = [chosen["Language_ID"]], chosen["Basis"]
        else:
            sense["languages"], basis = ["Sk"], "default"
        bases.append(basis)
        senses.append(sense)

    forms: list[dict] = []
    languages = list(dict.fromkeys(lang for sense in senses for lang in sense["languages"]))
    for position, language in enumerate(languages):
        own = [sense for sense in senses if language in sense["languages"]]
        own_bases = {basis for sense, basis in zip(senses, bases)
                     if language in sense["languages"]}
        key = f"{KEY}:{number}" + (f":{language}" if position else "")
        glosses: list[str] = []
        for sense in own:  # the same meaning cited from another source is not repeated
            if sense["gloss"] and sense["gloss"] not in "; ".join(glosses).split("; "):
                glosses.append(sense["gloss"])
        etymology = list(dict.fromkeys(sense["equivalent"].removeprefix("= ") for sense in own
                                       if sense["equivalent"]))
        tags = ["multiword-expression"] if " " in words[0] else []
        if own_bases == {"form"}:  # the language rests on the shape of the word alone
            tags.append("uncertain")
        spelt = [word for sense in own for word in sense["spellings"]]
        for order, word in enumerate(dict.fromkeys(words + spelt), 1):
            forms.append(dict.fromkeys(FORM_FIELDS, "") | {
                "Language_ID": language, "Form": word, "Gloss": "; ".join(glosses),
                "Notes": notes(own) if order == 1 else "", "Source": f"{KEY}[p. {page}]",
                "Etymology": "; ".join(etymology), "Entry_Key": key + (f":v{order}" * (order > 1)),
                "Variant_Of_Key": key if order > 1 else "", "Tags": " ".join(tags)})
    row.update(
        Status="installed" if any(sense["gloss"] for sense in senses) else "installed_no_gloss",
        Languages=" ".join(languages), Language_Basis=" ".join(dict.fromkeys(bases)),
        Entry_Keys=" ".join(form["Entry_Key"] for form in forms),
        Variants="; ".join(form["Form"] for form in forms if form["Variant_Of_Key"]),
        Gloss=" / ".join(sense["gloss"] for sense in senses),
        Etymology="; ".join(filter(None, (sense["equivalent"] for sense in senses))),
        Citations="; ".join(part for sense in senses for part in sense["citations"]),
        References="; ".join(part for sense in senses for part in sense["references"]),
        Left_Out=" ".join(f"{part}." for sense in senses for part in sense["commentary"]),
        Corrections="; ".join(applied))
    return forms, row


def notes(senses: list[dict]) -> str:
    """Residual editorial information: where the word is cited from, and cross-references."""
    parts = []
    hybrid = list(dict.fromkeys(sense["hybrid"] for sense in senses if sense.get("hybrid")))
    if hybrid:
        parts.append("Labelled " + "; ".join(hybrid) + ".")
    cited = list(dict.fromkeys(part for sense in senses for part in sense["citations"]))
    if cited:
        parts.append("Cited from " + "; ".join(cited).rstrip(".") + ".")
    references = list(dict.fromkeys(part for sense in senses for part in sense["references"]))
    for reference in references:
        reference = reference[:1].upper() + reference[1:]
        parts.append(reference if reference.endswith((".", ".’")) else reference + ".")
    return " ".join(parts)


def seeded_sample(audit: list[dict]) -> list[dict]:
    pool = [row for row in audit if row["Status"].startswith("installed")]
    return sorted(pool, key=lambda row: hashlib.sha256(
        f"{SAMPLE_SEED}:{row['Record']}".encode()).hexdigest())[:SAMPLE_SIZE]


def summary(forms: list[dict], audit: list[dict]) -> dict:
    return {
        "records": len(audit),
        "audit_statuses": dict(sorted(Counter(row["Status"] for row in audit).items())),
        "form_count": len(forms),
        "headword_rows": sum(1 for form in forms if not form["Variant_Of_Key"]),
        "variant_rows": sum(1 for form in forms if form["Variant_Of_Key"]),
        "uncertain_rows": sum(1 for form in forms if "uncertain" in form["Tags"].split()),
        "rows_by_language": dict(Counter(form["Language_ID"] for form in forms).most_common()),
        "language_bases": dict(Counter(
            basis for row in audit for basis in row["Language_Basis"].split()).most_common()),
    }


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n",
                                extrasaction="ignore")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def write_sample(sample: list[dict], forms: list[dict], records: dict[str, str]) -> None:
    review = HERE / "sample-review.csv"
    verdicts = {row["Record"]: row for row in table(review.name)} if review.exists() else {}
    rows = []
    for row in sample:
        own = [form for form in forms if form["Entry_Key"] in row["Entry_Keys"].split()]
        rows.append({
            "Record": row["Record"], "Page": row["Page"], "Raw_Text": records[row["Record"]][:600],
            "Rows": " || ".join(f"{form['Language_ID']} {form['Form']} ‘{form['Gloss']}’"
                                for form in own),
            "Notes": own[0]["Notes"], "Tags": own[0]["Tags"],
            "Material_Error": verdicts.get(row["Record"], {}).get("Material_Error", "unreviewed"),
            "Review_Note": verdicts.get(row["Record"], {}).get("Review_Note", "")})
    write_csv(HERE / "sample.csv", list(rows[0]), rows)


def write_manifest(stats: dict, sample: list[dict]) -> None:
    manifest = {
        "source_id": KEY,
        "bibliography": ("Sircar, D. C. 1966. Indian Epigraphical Glossary. Delhi, Varanasi, "
                         "Patna: Motilal Banarsidass."),
        "edition": ("Cologne Digital Sanskrit Dictionaries, IEG, version 2020 "
                    "(typed text, proofread; Cologne University)"),
        "licence": "CC BY-NC-SA 3.0; © 2014 The Sanskrit Library and Thomas Malten",
        "archive": {"url": URL, "sha256": ZIP_SHA256, "member": MEMBER, "redistributed": False},
        "scope": {
            "included": ("main glossary (pp. 1–387), Appendix I privileges (388–408), Appendix II "
                         "Dravidian taxes (409–427), Appendix III coins and weights (428–442), "
                         "and 23 entries added in the Addenda et Corrigenda (pp. 556–560)"),
            "excluded": ["English, Greek and Roman words and modern names used as headwords",
                         "three records of the digital edition that repeat part of another"],
        },
        "counts": stats,
        "seeded_sample": {"seed": SAMPLE_SEED, "size": len(sample),
                          "material_errors": sum(row["Material_Error"] == "yes"
                                                 for row in table("sample-review.csv")),
                          "records": [row["Record"] for row in sample]},
        "seeded_sample_history": SAMPLE_HISTORY,
        "outputs": {"forms": str(FORM_OUTPUT.relative_to(ROOT)),
                    "audit": str((HERE / "audit.csv").relative_to(ROOT)),
                    "sample": str((HERE / "sample.csv").relative_to(ROOT))},
    }
    (HERE / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", help="local copy of iegtxt.zip")
    parser.add_argument("--install", action="store_true", help="write the outputs")
    args = parser.parse_args()
    text = read_archive(args.zip)
    forms, audit = build(text)
    stats = summary(forms, audit)
    if args.install:
        write_csv(FORM_OUTPUT, FORM_FIELDS, forms, header=False)
        write_csv(HERE / "audit.csv", AUDIT_FIELDS, audit)
        sample = seeded_sample(audit)
        write_sample(sample, forms, {
            record["L"]: parse.plain(parse.clean(record["body"])[0].replace("¦", ""))
            for record in parse.load(text)})
        write_manifest(stats, sample)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
