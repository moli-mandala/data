"""
make_refs.py — build cldf/references.csv from sources.bib: a short citation key + a formatted
(markdown) source string + inclusion status, for each bibliography entry. Ports the reference
logic from neojambu/scripts/make_database.py so the jambu-static build can read references from a
CSV instead of re-running pybtex.

Run:  uv run --with pybtex python make_refs.py
"""

import csv
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
import source_meta

import pybtex
import pybtex.database
from pybtex.style.formatting.plain import Style as PlainStyle
from pybtex.style.template import field, sentence


FORM_INPUTS = [
    "data/cdial/cdial.csv",
    "data/dedr/dedr_new.csv",
    "data/dedr/pdr.csv",
    "data/munda/forms.csv",
    "data/other/forms/*.csv",
]

DEFAULT_JAMBU_EDITOR = "Aryaman Arora"
# Per-source reference metadata (editor credit, OCR provenance, etymology provenance) is declared
# in each source's YAML settings under ``reference``; see source_meta.py.
_META = source_meta.load()
JAMBU_EDITOR_OVERRIDES = {
    key: block["reference"]["editor"]
    for key, block in _META.sources.items() if block.get("reference", {}).get("editor")
}
OCR_OVERRIDES = set(_META.keys_where("reference", "ocr"))

# Reference-level summary of who supplied the etymological analysis represented in Jambu.
# ``source-mapped`` means that the publication supplies the etymon/analysis and Jambu only
# resolves it to a canonical CDIAL/DEDR entry.  Keep this deliberately conservative: an absent
# value is displayed as "Not recorded" rather than silently crediting either the author or us.
ETYMOLOGY_PROVENANCE_OVERRIDES = {
    key: block["reference"]["etymology_provenance"]
    for key, block in _META.sources.items()
    if block.get("reference", {}).get("etymology_provenance")
}

ETYMOLOGY_PROVENANCE_VALUES = {"source", "source-mapped", "jambu", "mixed", "none", ""}

CDIAL_REFERENCE_CATALOG = Path("data/cdial/reference_catalog.json")


class SourceStyle(PlainStyle):
    """pybtex's "plain" style, but with the titles as sources.bib has them. The original writes those of
    articles, reports and manuscripts in small letters, unless a word stands in braces: "Linguistic
    survey of india: tamil nadu", "Fieldnotes collected by t. burrow"."""

    def format_title(self, e, which_field, as_sentence=True):
        title = field(which_field)
        return sentence[title] if as_sentence else title


def cdial_reference_catalog():
    """Descriptions transcribed from the main and addenda CDIAL prefaces."""
    if not CDIAL_REFERENCE_CATALOG.exists():
        return {}
    with CDIAL_REFERENCE_CATALOG.open(encoding="utf-8") as f:
        return json.load(f)


def source_ids(value):
    """Yield bare bibliography IDs from a CLDF Source cell (dropping optional [pages])."""
    for token in (value or "").split(";"):
        key = token.split("[", 1)[0].strip()
        if key:
            yield key


def collect_provenance():
    """Map each citation key to the source-data files through which it entered Jambu."""
    paths_by_ref = defaultdict(set)
    for pattern in FORM_INPUTS:
        for filename in glob.glob(pattern):
            with open(filename, encoding="utf-8") as f:
                for row in csv.reader(f):
                    if len(row) < 8:
                        continue
                    for key in source_ids(row[7]):
                        paths_by_ref[key].add(Path(filename).as_posix())
    return paths_by_ref


def own_words_are_in(provenance):
    """Whether the file with a source's words is in the repository. A dictionary can be cited before that, for the date
    of a text or the source of a loan, and its record already says what will be in and names the files."""
    files = re.findall(r"data/other/forms/[^/;\s]+\.csv", provenance.replace("\\_", "_"))
    return not files or any(Path(name).exists() for name in files)


def files_that_cite(key):
    """The tables of source words of loans and of texts that cite a source."""
    files = sorted(glob.glob("data/other/params/*.csv")) + ["data/texts/texts.csv"]
    return [name for name in files if re.search(rf"\b{re.escape(key)}\b", Path(name).read_text(encoding="utf-8"))]


def used_references(path="cldf/forms.csv"):
    used = set()
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            used.update(source_ids(row.get("Source", "")))
    return used


def create_short_ref(entry):
    """Short key like 'T1962' from first-author initial + year (deduped downstream)."""
    if entry.fields.get("shorthand", "").strip():
        return entry.fields["shorthand"].strip()
    year = entry.fields.get("year")
    authors = entry.persons.get("author", [])
    if year == "n.d.":
        year = "?"
    if authors and year:
        fa = authors[0]
        surname = fa.last_names[0] if fa.last_names else fa.first()
        first_letter = surname.lstrip("{")[0].upper()
        year = year.replace("--", "—")
        return f"{first_letter}{year}"
    return "?"


def main():
    sources = pybtex.database.parse_file("cldf/sources.bib")
    engine = pybtex.PybtexEngine()
    provenance_by_ref = collect_provenance()
    used_refs = used_references()
    cdial_catalog = cdial_reference_catalog()
    used = set()
    rows = []
    for key in sources.entries:  # insertion (file) order → stable dedup suffixes
        entry = sources.entries[key]
        try:
            formatted = engine.format_from_string(
                entry.to_string("bibtex"), SourceStyle, output_backend="markdown"
            )
            formatted = formatted[3:].strip()
            # Pybtex preserves a URL tilde as a LaTeX command, including a separator space that
            # breaks the generated Markdown destination. Emit the actual URL character instead.
            formatted = re.sub(r"\\+textasciitilde\s*", "~", formatted)
            # Pybtex's "plain" style hardcodes the degree of a thesis and ignores
            # BibTeX's ``type`` field, so it calls a bachelor's thesis a master's
            # one. Honour the field the entry actually states.
            degree = entry.fields.get("type", "").strip()
            if degree and entry.type in {"mastersthesis", "phdthesis"}:
                formatted = re.sub(
                    r"(Master's|PhD) thesis", degree.replace("\\", ""), formatted, count=1
                )
        except Exception as e:  # noqa: BLE001
            print(f"format error for {key}: {e}", file=sys.stderr)
            formatted = ""
        short = create_short_ref(entry)
        while short in used and short != "?":
            if short[-1].isdigit() or short[-1] == "?":
                short += "a"
            else:
                short = short[:-1] + chr(ord(short[-1]) + 1)
        used.add(short)
        included = entry.fields.get("included", "No")
        provenance = entry.fields.get("provenance", "").strip()
        etymology_provenance = entry.fields.get("etymology_provenance", "").strip().lower()
        if not own_words_are_in(provenance):
            included, provenance, etymology_provenance = "No", "; ".join(files_that_cite(key)), ""
        provenance = provenance or "; ".join(sorted(provenance_by_ref.get(key, ())))
        if not provenance:
            provenance = (
                "cldf/forms.csv (upstream import path unavailable)" if key in used_refs
                else "Named by another source; no words were taken directly from it"
            )
        editor = entry.fields.get("jambu_editor", "").strip() or JAMBU_EDITOR_OVERRIDES.get(
            key, DEFAULT_JAMBU_EDITOR
        )
        ocr = (
            entry.fields.get("ocr", "").strip().lower() in {"yes", "true", "1"}
            or key in OCR_OVERRIDES
        )
        if not etymology_provenance:
            etymology_provenance = ETYMOLOGY_PROVENANCE_OVERRIDES.get(key, "")
        if etymology_provenance not in ETYMOLOGY_PROVENANCE_VALUES:
            raise ValueError(
                f"Invalid etymology_provenance for {key}: {etymology_provenance!r}"
            )
        rows.append(
            [key, short, formatted, included, provenance, editor,
             "Yes" if ocr else "No", etymology_provenance]
        )

    # A cited key without a BibTeX record must still be a first-class, traceable reference rather
    # than an id-only row silently synthesised by the database transform.
    for key in sorted(used_refs - set(sources.entries)):
        provenance = "; ".join(sorted(provenance_by_ref.get(key, ())))
        if not provenance:
            provenance = "cldf/forms.csv (upstream import path unavailable)"
        editor = JAMBU_EDITOR_OVERRIDES.get(key, DEFAULT_JAMBU_EDITOR)
        description = cdial_catalog.get(
            key,
            f"Reference abbreviation `{key}` cited in the source data; full citation not yet catalogued.",
        )
        rows.append([
            key, key, description, "No", provenance, editor,
            "Yes" if key in OCR_OVERRIDES else "No", "",
        ])

    with open("cldf/references.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "ID", "Short", "Source", "Progress", "Provenance", "Editor", "OCR",
            "Etymology_Provenance",
        ])
        w.writerows(rows)
    print(f"wrote cldf/references.csv ({len(rows)} references)", file=sys.stderr)


if __name__ == "__main__":
    main()
