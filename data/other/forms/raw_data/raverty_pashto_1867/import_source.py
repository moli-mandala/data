"""Build the source files of Raverty's 1867 dictionary of Pashto.

    uv run python data/other/forms/raw_data/raverty_pashto_1867/import_source.py --install

Offline.  ``entries.tsv.gz`` is DSAL's text of the 10,653 printed paragraphs (see extract.py).
The files beside it were written by hand while the text was compared with the page images:

corrections.csv  what DSAL mistyped or the print misspells, and what is read instead
editorial.csv    decisions about single entries that no pattern reads safely
forms.csv        plurals, feminines and verb forms that need no row, or are another word
links.csv        older or foreign words of Jambu from which an entry comes, with the evidence

``rows.py`` turns the paragraphs into rows; README.md explains the choices.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(1, str(ROOT))

import extract  # noqa: E402
import parse  # noqa: E402
import rows as R  # noqa: E402
from assign_form_ids import fingerprint, mint_id  # noqa: E402
from dialects import dialect_tag  # noqa: E402
from etymology_assignments import with_later_rows  # noqa: E402
from model import SOURCE_ID as SOURCE  # noqa: E402
from tags import GENDER_TAGS, GRAMMATICAL_TAGS  # noqa: E402

STEM = "20261231-raverty-pashto"
LANGUAGE = "Psht"
SEED = 1869
SAMPLE = 40
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags",
]
TEXTS = ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
ORIGINS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
AUDIT = ["Page", "Number", "Status", "Headword", "Corrections", "Decisions", "Entry_Keys", "Phrases",
         "Regular_Forms", "Not_Used", "Remark"]
INPUTS = ("entries.tsv.gz", "corrections.csv", "editorial.csv", "forms.csv", "links.csv")
# "The letters W. and E. ... refer respectively to the Western and Eastern pronunciation" (p. xxiv)
DIALECTS = {
    "W": dialect_tag(LANGUAGE, "raverty-western", "Western Pashto"),
    "E": dialect_tag(LANGUAGE, "raverty-eastern", "Eastern Pashto"),
}


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{name}: too many or too few columns in {broken[0]}")
    return lines


def citation(entry: str) -> str:
    page, number = entry.split(":")
    return f"{SOURCE}[p. {page}, entry {number}]"


def sentences(notes: list[str]) -> str:
    """The remarks one after another; "plural of <i>tah</i>" gets a full stop when another one follows."""
    ended = [n if n[-1] in ".?!”\"" else n + "." for n in notes[:-1]]
    return " ".join(ended + notes[-1:])


def record(row: R.Row, loan: bool) -> list[str]:
    """One line of the forms table; ``loan`` is a word that Turner calls Indo-Aryan."""
    tags = list(row.tags)
    if loan and "loanword" not in tags:
        tags += ["loanword", "loan:Indo-Aryan"]
    if len(row.lects) == 1:
        tags.append(DIALECTS[row.lects[0]])
    return [LANGUAGE, "", row.form, row.gloss, row.native, row.phonemic, sentences(row.notes), citation(row.entry),
            "", "; ".join(row.etymology), row.key, row.variant_of, "", "|".join(row.parents),
            " ".join(dict.fromkeys(tags))]


def permanent_ids(rows: list[list[str]], wanted: set[str]) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a new row the one that the next build will give it.

    A build makes the ID of a new row from its Entry_Key and its place in the file.
    """
    registry = ROOT / "data/form-identities.csv"
    with registry.open(encoding="utf-8", newline="") as stream:
        lines = csv.DictReader(stream)
        if "Source_Key" not in (lines.fieldnames or ()):
            raise ValueError(f"{registry} is a Git LFS pointer; the real file is needed to name the linked entries")
        known = {item["Source_Key"]: item["Form_ID"] for item in lines
                 if item["Source_Key"] in wanted and item["Status"] == "active"}
    for place, row in enumerate(rows):
        if row[10] in wanted and row[10] not in known:
            known[row[10]] = mint_id(fingerprint({}, row[10]), f"{STEM}-{place}", set())
    return known


def origins(rows: list[list[str]], links: list[dict]) -> list[list[str]]:
    """The etymology sidecar.  Rank 2 is a rival of rank 1."""
    keys = {row[10]: row for row in rows}
    ranks: dict[str, list[str]] = {}
    for link in links:
        ranks.setdefault(link["Entry_Key"], []).append(link["Rank"])
        if link["Entry_Key"] not in keys or keys[link["Entry_Key"]][11]:
            raise ValueError(f"links.csv: {link['Entry_Key']} is no entry, or it hangs on another one")
        if link["Relation"] not in ("reflex", "borrowed"):
            raise ValueError(f"links.csv: {link['Entry_Key']}: relation {link['Relation']}")
    if wrong := [key for key, found in ranks.items() if found != ["1", "2"][:len(found)]]:
        raise ValueError(f"links.csv: ranks of {wrong}")
    ids = permanent_ids(rows, set(ranks))
    return [[ids[link["Entry_Key"]], link["Target"], link["Relation"], link["Rank"], "accepted", link["Source"],
             link["Reason"], ""] for link in links]


def build() -> tuple[list[list[str]], list[list[str]], list[dict]]:
    """The rows, the usage texts and one audit line for every paragraph."""
    builder = R.Builder()
    found, usages, audits = builder.build()
    if unused := {(p, n, unit, what) for (p, n, unit), decided in builder.decisions.items() for what in decided} \
            - builder.used:
        raise ValueError(f"editorial.csv: decisions that are not used: {sorted(unused)[:5]}")
    if unused := set(builder.forms) - builder.used:
        raise ValueError(f"forms.csv: decisions that are not used: {sorted(unused)[:5]}")

    loans = {item["Entry_Key"] for item in read("links.csv") if item["Relation"] == "borrowed" and item["Rank"] == "1"}
    rows = [record(row, row.key in loans) for row in found]
    entry_of = {row.key: row.entry for row in found}
    texts = [["", key, "1", "usage", "markdown", "\n".join(f"- {line}" for line in lines), citation(entry_of[key])]
             for key, lines in usages.items()]

    corrections: dict[str, list[str]] = {}
    for item in read("corrections.csv"):
        corrections.setdefault(f"{item['Page']}:{item['Number']}", []).append(
            f"{item['Typed']} → {item['Printed'] or '–'} ({item['Evidence']})")
    decided = Counter(f"{p}:{n}" for (p, n, _), what in builder.decisions.items() for _ in what)
    decided.update(f"{p}:{n}" for p, n, _, _ in builder.forms)
    heads = {}
    for row in found:
        heads.setdefault(row.entry, row)
    audit = []
    for item in audits:
        page, number = item.entry.split(":")
        head = heads.get(item.entry)
        audit.append({
            "Page": page, "Number": number,
            "Status": "installed" if item.keys else "joined" if item.remark.startswith("goes on from") else "not a word",
            "Headword": f"{head.native} {head.said}".strip() if head else "",
            "Corrections": "; ".join(corrections.get(item.entry, [])), "Decisions": decided[item.entry] or "",
            "Entry_Keys": " ".join(item.keys), "Phrases": item.usages or "",
            "Regular_Forms": "; ".join(item.regular), "Not_Used": " | ".join(item.left), "Remark": item.remark})
    return rows, texts, audit


def check(rows: list[list[str]], texts: list[list[str]], audit: list[dict]) -> None:
    keys = {row[10]: row for row in rows}
    if len(keys) != len(rows):
        raise ValueError("repeated Entry_Key")
    for row in rows:
        if len(row) != len(FIELDS) or not all(row[i] for i in (0, 2, 3, 4, 7, 10)):
            raise ValueError(f"incomplete row {row}")
        relations = [row[11]] * bool(row[11]) + [key for key in row[13].split("|") if key]
        if missing := [key for key in relations if key not in keys or key == row[10]]:
            raise ValueError(f"{row[10]}: relation to {missing}")
        if row[11] and (row[13] or keys[row[11]][11]):
            raise ValueError(f"{row[10]}: a variant hangs on a main form and has no other relation")
        if any(value != nfc(value) or value != value.strip() or "\n" in value for value in row):
            raise ValueError(f"not normalised: {row}")
        if unknown := [tag for tag in row[14].split()
                       if tag not in GRAMMATICAL_TAGS | GENDER_TAGS and not tag.startswith(("dialect:", "loan:"))]:
            raise ValueError(f"{row[10]}: tags that are not registered: {unknown}")
    if missing := [text[1] for text in texts if text[1] not in keys]:
        raise ValueError(f"texts of entries that do not exist: {missing}")
    if sorted(keys) != sorted(key for item in audit for key in item["Entry_Keys"].split()):
        raise ValueError("audit and rows differ")
    if len(audit) != extract.PARAGRAPHS:
        raise ValueError(f"{len(audit)} paragraphs instead of {extract.PARAGRAPHS}")


def table(header: list[str] | None, lines) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    if header:
        writer.writerow(header)
    writer.writerows(lines)
    return stream.getvalue().encode("utf-8")


def summarise(rows, texts, audit, links) -> dict:
    marks = Counter(tag for row in rows for tag in row[14].split())
    return {
        "source": SOURCE, "stem": STEM,
        "inputs": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in INPUTS},
        "paragraphs": len(audit), "paragraphs_by_status": dict(sorted(Counter(item["Status"] for item in audit).items())),
        "corrections": len(read("corrections.csv")), "decisions": len(read("editorial.csv")) + len(read("forms.csv")),
        "rows": len(rows), "headwords": sum(row[10].count(":") == 2 for row in rows),
        "variants": sum(bool(row[11]) for row in rows), "derived": sum(bool(row[13]) for row in rows),
        "linked_to_an_older_word": len({link[0] for link in links}), "links": len(links),
        "links_by_kind": dict(sorted(Counter(link[2] for link in links).items())),
        "loan_words": marks["loanword"], "western": marks[DIALECTS["W"]], "eastern": marks[DIALECTS["E"]],
        "usage_texts": len(texts), "phrases": sum(text[5].count("\n") + 1 for text in texts),
        "regular_forms_without_a_row": sum(item["Regular_Forms"].count(";") + 1 for item in audit if item["Regular_Forms"]),
        "sample_seed": SEED,
    }


def sample(rows: list[list[str]], seed: int, size: int) -> list[list[str]]:
    """Rows to compare with the print, with the text they come from.

    A hash of the key picks them, so that adding or removing one row leaves the others in the sample.
    """
    printed = {(str(page), str(number)): parse.show(*parse.mark(text)) for page, number, _, text in extract.load()}
    drawn = {row[10] for row in sorted(rows, key=lambda row: hashlib.sha256(f"{seed} {row[10]}".encode()).digest())[:size]}
    out = []
    for row in rows:
        if row[10] not in drawn:
            continue
        page, number = row[10].split(":")[1:3]
        out.append([row[10], printed[page[1:], number[1:]], *(row[j] for j in (2, 3, 4, 5, 6, 9, 11, 13, 14))])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Raverty 1867")
    parser.add_argument("--install", action="store_true", help="write the source files, the audit, the manifest and the sample")
    arguments = parser.parse_args()
    rows, texts, audit = build()
    check(rows, texts, audit)
    links = origins(rows, read("links.csv"))
    summary = summarise(rows, texts, audit, links)
    if arguments.install:
        (ROOT / f"data/other/forms/{STEM}.csv").write_bytes(table(None, rows))
        (ROOT / f"data/other/entry_texts/{STEM}.csv").write_bytes(table(TEXTS, texts))
        sidecar = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
        kept = with_later_rows([dict(zip(ORIGINS, link)) for link in links], sidecar)
        sidecar.write_bytes(table(ORIGINS, ([row[name] for name in ORIGINS] for row in kept)))
        lines = table(AUDIT, ([item[name] for name in AUDIT] for item in audit))
        (HERE / "audit.csv.gz").write_bytes(gzip.compress(lines, 9, mtime=0))
        (HERE / "sample.csv").write_bytes(table(
            ["Entry_Key", "Text", "Form", "Gloss", "Native", "Phonemic", "Notes", "Etymology", "Variant_Of_Key",
             "Derivation_Parent_Keys", "Tags"], sample(rows, SEED, SAMPLE)))
        (HERE / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
