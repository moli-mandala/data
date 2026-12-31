#!/usr/bin/env python3
"""Import Winand M. Callewaert's *Dictionary of Bhakti* (3 vols, D.K. Printworld, New Delhi, 2009).

Run from the git root:

    python data/other/forms/raw_data/callewaert_bhakti_2009/import_source.py              # dry run, prints the counts
    python data/other/forms/raw_data/callewaert_bhakti_2009/import_source.py --install    # write the outputs
    python data/other/forms/raw_data/callewaert_bhakti_2009/import_source.py --install --pdf Dictionary_of_Bhakti_Full.pdf

The first two start from ``records.jsonl.gz``, the parsed entries without the book's quotations. ``--pdf``
(or ``$BHAKTI_PDF``) parses the PDF again, about a minute with four processes. The PDF is not redistributed:
the book is © the author, who posted it without a licence. It is at ``PDF_URL``.

README.md explains how entries become rows; the ``*.tsv`` tables hold every decision made by hand.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
import model  # noqa: E402

ROOT = HERE.parents[4]                          # the git root
STEM = "20261231-callewaert-bhakti"
PDF_URL = "https://archive.org/download/20231001_20231001_1754/Dictionary_of_Bhakti_Full.pdf"
FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
AUDIT_OUTPUT = HERE / "audit.csv.gz"
SAMPLE_OUTPUT = HERE / "sample.csv"
SAMPLE_REVIEW = HERE / "sample-review.tsv"      # verdicts typed after comparing the rows with the page images
MANIFEST_OUTPUT = HERE / "manifest.json"
SAMPLE_SEED = "callewaert-bhakti-2026-12-31-3"
SAMPLE_SIZE = 20
TABLES = ("corrections", "readings", "definitions", "references", "relations", "donors")


def build(records: list[dict]) -> model.Dictionary:
    """The rows and the audit. A decision in a table that applies to nothing any more is an error."""
    definitions, references, relations, donors, readings = (
        {(row[key], row[word]): tuple(row[x] for x in values) if len(values) > 1 else row[values[0]]
         for row in extract.table(f"{name}.tsv")}
        for name, key, word, values in (
            ("definitions", "Entry", "Printed", ("Definition",)),
            ("references", "Entry", "Refers_To", ("Target", "Same_Word")),
            ("relations", "Entry", "Printed", ("Relation",)),
            ("donors", "Entry", "Not_The_Donor", ("Reason",)),
            ("readings", "Entry", "Printed", ("Reading",))))
    out = model.Dictionary(records, readings, references, definitions, relations, donors)
    out.build()
    unused = {"definitions": out.unused_definitions, "references": set(references) - out.used_references,
              "relations": out.unused_relations, "donors": out.unused_donors}
    if any(unused.values()):
        raise SystemExit(f"decisions that apply to nothing: { {k: sorted(v) for k, v in unused.items() if v} }")
    keys = [row[10] for row in out.rows]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"repeated entry keys: {[k for k, n in Counter(keys).items() if n > 1][:9]}")
    known = set(keys)
    broken = [row[10] for row in out.rows for links in row[11:14] for link in links.split("|") if link and link not in known]
    if broken:
        raise SystemExit(f"links to keys that do not exist: {broken[:9]}")
    return out


def summary(records: list[dict], built: model.Dictionary) -> dict:
    rows = built.rows
    donors = [row for row in rows if ":donor:" in row[10]]
    words = [row for row in rows if ":donor:" not in row[10]]
    return {
        "entries": len(records),
        "printed_forms_and_phrases": len(built.audit),
        "audit_outcomes": dict(sorted(Counter(f"{a[3]}: {a[7]}" for a in built.audit).items())),
        "phrases_and_fragments_left_out": dict(sorted(Counter(a[8] for a in built.audit if a[3] == "phrase").items())),
        "rows": len(rows),
        "rows_by_language": dict(Counter(row[0] for row in rows).most_common()),
        "donor_rows": len(donors),
        "variants": sum(bool(row[11]) for row in words),
        "loanwords": sum(bool(row[12]) for row in words),
        "derived_or_compound_with_parent": sum(bool(row[13]) for row in words),
        "linked_to_cdial": sum(bool(row[1]) for row in words),
        "see_references_linked": len(built.see),
        "without_definition": sum(not row[3] for row in words),
        "with_origin_bracket": sum(bool(row[9]) for row in words),
        "decisions_by_hand": {name: len(extract.table(f"{name}.tsv")) for name in TABLES},
    }


def sample(built: model.Dictionary) -> list[dict]:
    """Rows for the comparison with the page images: the first in the order of a seeded hash."""
    review = {row["Entry_Key"]: row for row in extract.table(SAMPLE_REVIEW.name)} if SAMPLE_REVIEW.exists() else {}
    audit = {key: a for a in built.audit for key in a[10].split("|") if key}
    chosen = sorted(built.rows, key=lambda row: hashlib.sha256(f"{SAMPLE_SEED}:{row[10]}".encode()).hexdigest())
    out = []
    for row in chosen[:SAMPLE_SIZE]:
        named = dict(zip(model.COLUMNS, row))
        found = dict(zip(model.AUDIT_COLUMNS, audit.get(row[10], [""] * len(model.AUDIT_COLUMNS))))
        verdict = review.get(row[10], {})
        out.append({k: named[k] for k in ("Entry_Key", "Source", "Language_ID", "Native", "Form", "Gloss", "Tags",
                                          "Etymology", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys")}
                   | {k: found[k] for k in ("Bracket", "Citations", "Counts", "Note")}
                   | {"Material_Error": verdict.get("Material_Error", ""), "Review_Note": verdict.get("Review_Note", "")})
    return out


def table_bytes(rows: list[list[str]], header: list[str] | None = None) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerows([*([header] if header else []), *rows])
    return out.getvalue().encode()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default=os.environ.get("BHAKTI_PDF"), help="parse the PDF instead of records.jsonl.gz")
    parser.add_argument("--install", action="store_true", help="write the forms, audit, sample and manifest")
    args = parser.parse_args()
    if args.pdf:
        if not Path(args.pdf).exists():
            raise SystemExit(f"no such file: {args.pdf}. The PDF is at {PDF_URL}")
        records = extract.read(Path(args.pdf))
        same = extract.RECORDS.exists() and extract.load() == records
        print("the PDF gives the same records as records.jsonl.gz" if same else "the records differ from records.jsonl.gz",
              file=sys.stderr)
        if args.install and not same:
            extract.RECORDS.write_bytes(extract.dump(records))
    else:
        records = extract.load()
    built = build(records)
    counts = summary(records, built)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    if not args.install:
        return
    chosen = sample(built)
    FORM_OUTPUT.write_bytes(table_bytes(built.rows))
    AUDIT_OUTPUT.write_bytes(gzip.compress(table_bytes(built.audit, model.AUDIT_COLUMNS), 9, mtime=0))
    SAMPLE_OUTPUT.write_bytes(table_bytes([list(r.values()) for r in chosen], list(chosen[0])))
    manifest = json.loads(MANIFEST_OUTPUT.read_text(encoding="utf-8"))
    manifest["counts"] = counts
    verdicts = [r["Material_Error"] for r in chosen]
    manifest["seeded_sample"] = {"seed": SAMPLE_SEED, "size": SAMPLE_SIZE,
                                 "material_errors": verdicts.count("yes") if all(verdicts) else "not reviewed"}
    manifest["outputs_sha256"] = {str(path.relative_to(ROOT)): extract.sha256(path)
                                  for path in (FORM_OUTPUT, extract.RECORDS, AUDIT_OUTPUT, SAMPLE_OUTPUT)}
    MANIFEST_OUTPUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
