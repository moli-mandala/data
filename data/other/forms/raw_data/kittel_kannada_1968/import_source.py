#!/usr/bin/env python3
"""Import F. Kittel's *Kannada-English Dictionary* in the edition of M. Mariappa Bhat (4 volumes, Madras 1968-71).

The text is DSAL's (1,781 pages, 63,439 headwords), used with permission via the SARVA project. ``records.jsonl.gz`` holds
what those pages say, without the quotations from literature. The pages are not redistributed. Run from the git root
(``data/``):

    python data/other/forms/raw_data/kittel_kannada_1968/import_source.py                       # dry run: only the counts
    python data/other/forms/raw_data/kittel_kannada_1968/import_source.py --install             # write the files
    python data/other/forms/raw_data/kittel_kannada_1968/import_source.py --pages pages.tar.xz  # read the pages first

The tables beside this file hold the decisions made by hand. See README.md for the policy.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import extract  # noqa: E402
from formation import Formation  # noqa: E402
from model import SOURCE, Dictionary  # noqa: E402
from rows import AUDIT_COLUMNS, COLUMNS, Rows  # noqa: E402

ROOT = HERE.parents[4]
STEM = "20261231-kittel-kannada"
OUTPUTS = {
    "forms": ROOT / f"data/other/forms/{STEM}.csv",
    "audit": HERE / "audit.csv.gz",
    "citations": HERE / "citations.csv.gz",
    "sample": HERE / "sample.csv",
}
BIBLIOGRAPHY = (
    "Kittel, Ferdinand. 1968-1971. Kittel's Kannada-English Dictionary, revised and enlarged by M. Mariappa Bhat. "
    "4 volumes. Madras: University of Madras."
)
REVIEWS = [                                                      # random samples of rows read against the printed page
    {"seed": f"kittel-kannada-r{number}", "size": size, "material_errors": len(errors), "errors": errors}
    for number, (size, errors) in enumerate(
        [
            (20, ["a hyphen printed apart from the ending of a compound"]),
            (20, ["a synonym taken for another spelling of the word"]),
            (20, ["the wrong second member of a compound", 'a reference to two homonyms ("= X 1 & 2") left without a link']),
            (20, ["an explanation lost behind a grammatical label", "the object of a verb left out of its meaning"]),
            (20, []),
            (40, ["the ending of a compound taken for its second member"]),
            (20, ["a word listed in DEDR under another spelling of its r left without a link"]),
            (20, []),
        ],
        1,
    )
]
SAMPLE_FIELDS = "Entry_Key Page Column Type Form Native Gloss Etymology Notes Tags Link Rule Evidence".split()
CITATION_FIELDS = ["Entry_Key", "Siglum", "Locator"]
LINK_FIELDS = ("Parameter_ID", "Borrowed_From_Key", "Variant_Of_Key", "Derivation_Parent_Keys")


def build(records: list[dict] | None = None) -> Rows:
    """All rows and the audit, from the records and the tables beside this file."""
    names = ("headwords", "compounds", "same", "apart", "anchors", "links")
    words = Dictionary(records or extract.load(), extract.layout(), *(extract.table(f"{name}.tsv") for name in names))
    words.connect()
    formation = Formation(words, extract.table("formed.tsv"), extract.table("parts.tsv"))
    rows = Rows(words, extract.table("members.tsv"), formation, extract.table("cited.tsv"))
    rows.build()
    check(rows)
    return rows


def check(rows: Rows) -> None:
    keys = {row["Entry_Key"] for row in rows.rows}
    if len(keys) != len(rows.rows):
        raise SystemExit("an Entry_Key is used twice")
    for row in rows.rows:
        targets = [key for field in ("Variant_Of_Key", "Derivation_Parent_Keys") for key in row[field].split("|") if key]
        if unknown := [key for key in targets if key not in keys]:
            raise SystemExit(f"{row['Entry_Key']} hangs on rows that do not exist: {unknown}")
        if sum(bool(row[field]) for field in LINK_FIELDS) > 1:
            raise SystemExit(f"{row['Entry_Key']} has two kinds of links")
    if idle := rows.words.idle_pairs():
        raise SystemExit(f"same.tsv and apart.tsv have lines that change nothing: {idle}")


# ---------------------------------------------------------------- what is written


def as_csv(fields: list[str], rows: list, header: bool = True) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    if header:
        writer.writerow(fields)
    writer.writerows([row[field] for field in fields] if isinstance(row, dict) else row for row in rows)
    return out.getvalue()


def packed(text: str) -> bytes:
    """A .gz that is not compressed: git can then store each new version as its difference from the last."""
    return gzip.compress(text.encode("utf-8"), 0, mtime=0)


def sample(rows: Rows, seed: str, size: int) -> list[dict]:
    """The first rows in the order of a hash of the seed and the key, with the rule that gave them their link."""
    drawn = sorted(rows.rows, key=lambda row: hashlib.sha256(f"{seed}:{row['Entry_Key']}".encode()).hexdigest())[:size]
    audit = {line[0]: line for line in reversed(rows.audit) if line[4] != "="}
    out = []
    for row in drawn:
        _, page, column, size_of_type, _, _, _, rule, evidence = audit[row["Entry_Key"].removeprefix(f"{SOURCE}:")]
        link = next((f"{field} {row[field]}" for field in LINK_FIELDS if row[field]), "")
        place = {"Page": page, "Column": column, "Type": size_of_type, "Link": link, "Rule": rule, "Evidence": evidence}
        out.append({field: place[field] if field in place else row[field] for field in SAMPLE_FIELDS})
    return out


def kind_of_row(row: dict) -> str:
    parts = [part for part in row["Entry_Key"].split(":")[3:] if not part.isdigit()]
    names = {"sub": "compound", "form": "form with a meaning of its own", "variant": "other spelling", "inflection": "inflected form"}
    return names[parts[-1]] if parts else "entry"


def kind_of_link(row: dict) -> str:
    if re.fullmatch(r"(?:id:)?j\d+", row["Parameter_ID"] or row["Borrowed_From_Key"]):
        return "under a set of Jambu's own, or borrowed from one"
    if target := row["Parameter_ID"]:
        of_loans = "an article of Emeneau and Burrow's list of loans, or of the appendix of DEDR"
        return "under an entry of DEDR" if re.match(r"d\d", target) else f"under {of_loans}"
    if target := row["Borrowed_From_Key"]:
        if not target.startswith("id:"):
            return "borrowed from a source word of another dictionary"
        return "borrowed from a headword of CDIAL" if target[3].isdigit() else "borrowed from a word that CDIAL lacks"
    if row["Variant_Of_Key"]:
        return "other spelling or form of another row"
    return "formed from other rows" if row["Derivation_Parent_Keys"] else "none"


def statistics(rows: Rows) -> dict:
    entries = [line for line in rows.audit if line[4] == "entry"]
    refused = sum(not line["Target"] for line in rows.words.links.values())
    return {
        "entries": len(entries),
        "entries_by_type": dict(Counter(line[3] for line in entries).most_common()),
        "entries_added_in_the_revised_edition": sum(word.added is True for word in rows.words.words),
        "rows": len(rows.rows),
        "rows_by_kind": dict(Counter(map(kind_of_row, rows.rows)).most_common()),
        "rows_by_link": dict(Counter(map(kind_of_link, rows.rows)).most_common()),
        "links_to_other_works": len(rows.words.links) - refused,
        "links_refused_by_hand": refused,
        "rows_without_a_meaning": sum(not row["Gloss"] for row in rows.rows),
        "compounds_without_a_row": dict(
            Counter(line[7] for line in rows.audit if line[4] == "compound" and line[6] == "no row").most_common()
        ),
        "audit_lines": len(rows.audit),
        "citations": len(rows.citations()),
    }


def manifest(counts: dict) -> dict:
    return {
        "source_id": SOURCE,
        "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/kittel/",
            "pages": extract.PAGES,
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/kittel_query.py?page=<n>",
            "copied": "2026-12-31",
            "archive": "pages.tar.xz",
            "archive_sha256": extract.ARCHIVE_SHA256,
            "redistributed": False,
            "permission": "used with permission via the SARVA project",
        },
        "print": {"checked_against": "DSAL's images of the printed pages"},
        "scope": {
            "included": "the whole dictionary (63,439 headwords on DSAL)",
            "excluded": [
                "the prefaces, the table of transliteration and the list of abbreviations",
                "the quotations from literature; which text is quoted for a word is in citations.csv.gz",
                "proverbs, sentences and compounds without a meaning: audit only",
            ],
        },
        "outputs": {name: str(path.relative_to(ROOT)) for name, path in OUTPUTS.items()},
        "counts": counts,
        "seeded_samples": REVIEWS,
    }


def install(rows: Rows, counts: dict) -> None:
    OUTPUTS["forms"].write_text(as_csv(COLUMNS, rows.rows, header=False), encoding="utf-8", newline="")
    OUTPUTS["audit"].write_bytes(packed(as_csv(AUDIT_COLUMNS, rows.audit)))
    OUTPUTS["citations"].write_bytes(packed(as_csv(CITATION_FIELDS, rows.citations())))
    if REVIEWS:
        drawn = sample(rows, REVIEWS[-1]["seed"], REVIEWS[-1]["size"])
        OUTPUTS["sample"].write_text(as_csv(SAMPLE_FIELDS, drawn), encoding="utf-8", newline="")
    text = json.dumps(manifest(counts), ensure_ascii=False, indent=2)
    (HERE / "manifest.json").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", type=Path, help="read DSAL's pages (pages.tar.xz) again and compare them with the records")
    parser.add_argument("--install", action="store_true", help="write the installed files")
    args = parser.parse_args()
    if args.pages:
        records = extract.dump(extract.read(args.pages))
        same = gzip.decompress(records) == gzip.decompress(extract.RECORDS.read_bytes())
        print("records.jsonl.gz is", "unchanged" if same else "different")
        if args.install and not same:
            extract.RECORDS.write_bytes(records)
    rows = build()
    counts = statistics(rows)
    if args.install:
        install(rows, counts)
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
