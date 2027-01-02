#!/usr/bin/env python3
"""Import Grierson, *A Dictionary of the Kashmiri Language* (Calcutta, 1916-32).

The text is the transcription of the Digital South Asia Library (DSAL, University of Chicago),
kept here as ``articles.jsonl.gz``: one line for each of the 21,163 articles, with its markup.
Run from the git root:

    python data/other/forms/raw_data/grierson_kashmiri_1932/import_source.py            # dry run
    python data/other/forms/raw_data/grierson_kashmiri_1932/import_source.py --install  # write the files

``--pages DIR`` first makes the snapshot anew from a folder of saved DSAL pages (``manifest.json``
beside them lists every page with its address and checksum).  ``--turner`` first copies Turner's Kashmiri
words anew from ``data/cdial/cdial.csv``.

``parse.py`` reads an article into its words, ``rows.py`` decides what becomes of each word,
``cdial.py`` finds the words that Turner cites from this dictionary and ``citations.py`` lists the
works that each word is quoted from. README.md explains the rules.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from contextlib import contextmanager
from dataclasses import astuple
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cdial  # noqa: E402
import citations  # noqa: E402
import parse  # noqa: E402
import rows as rows_module  # noqa: E402
import source  # noqa: E402

ROOT = HERE.parents[4]                               # the git root (data/)
STEM = "20261231-grierson-kashmiri"
SNAPSHOT = HERE / "articles.jsonl.gz"
SNAPSHOT_SHA256 = "0646d23715e68958d945d044ec6df847d10638d4ee447634759c8641c27e8550"
ARTICLES, LAST_PAGE, PAGES = 21163, 1247, 1203     # no article begins on the other 44 pages
CDIAL = ROOT / "data/cdial/cdial.csv"

FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
AUDIT_OUTPUT = HERE / "audit.jsonl.gz"
LINK_OUTPUT = HERE / "cdial-links.csv"
CITATION_OUTPUT = HERE / "citations.csv.gz"
SAMPLE_OUTPUT = HERE / "sample.csv"
REPORT_OUTPUT = HERE / "report.json"
MANIFEST_OUTPUT = HERE / "manifest.json"
HAND_MADE = ["corrections.csv", "meanings.csv", "cdial-review.csv", cdial.TURNER.name]
SAMPLE_SEED = "grierson-kashmiri-2026-12-31-r13"
SAMPLE_SIZE = 20

FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
               "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def opened(path: Path):
    """A text file to write; a compressed one has the same bytes whenever it has the same lines."""
    if path.suffix != ".gz":
        with path.open("w", encoding="utf-8", newline="") as stream:
            yield stream
        return
    level = 0 if path == AUDIT_OUTPUT else 9                       # Git keeps of a file that is not compressed only the changed lines
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=level) as packed:
        with io.TextIOWrapper(packed, encoding="utf-8", newline="") as stream:
            yield stream


def write_json_lines(path: Path, lines) -> None:
    with opened(path) as stream:
        for line in lines:
            stream.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_csv(path: Path, fields: list[str], lines, header: bool = True) -> None:
    with opened(path) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        if header:
            writer.writerow(fields)
        writer.writerows(lines)


def load() -> list[tuple[int, int, str]]:
    """The articles of the committed snapshot."""
    digest = sha256(SNAPSHOT)
    if digest != SNAPSHOT_SHA256:
        raise SystemExit(f"unexpected SHA-256 {digest} for {SNAPSHOT.name}")
    return check(list(source.snapshot_articles(SNAPSHOT)))


def check(raw: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    assert len(raw) == ARTICLES, len(raw)
    places = [(page, ordinal) for page, ordinal, _ in raw]
    assert places == sorted(set(places))
    assert len({page for page, _ in places}) == PAGES and places[-1][0] == LAST_PAGE
    return raw


class Import:
    """Everything that is made from the snapshot."""

    def __init__(self, raw: list[tuple[int, int, str]], jobs: int = 1):
        self.articles = parse.read(raw, jobs)
        self.builder = rows_module.Builder(self.articles)
        self.rows = self.builder.build()
        finder = cdial.Finder(self.rows, cdial.read_review())
        self.links = cdial.settle([match for cited in cdial.read_citations() for match in finder.find(cited)], self.rows)
        self.turner_first({match.entry for match in self.links if match.status == "linked"})
        self.quoted = citations.cited_rows(self.builder)
        keys = [row.key for row in self.rows]
        assert len(keys) == len(set(keys)), "duplicate Entry_Key"
        missing = {key for row in self.rows for key in (row.variant_of, *row.parents) if key} - set(keys)
        assert not missing, f"links to rows that do not exist: {sorted(missing)[:5]}"

    def turner_first(self, linked: set[str]) -> None:
        """A word that Turner derives from Old Indo-Aryan is no Persian loan, though Persian has it too: ‹dand› ⟨دند⟩, a tooth."""
        by_key = {row.key: row for row in self.rows}
        for row in self.rows:
            main = row
            while main.key not in linked and main.variant_of:
                main = by_key[main.variant_of]
            if main.key in linked and "loan:Persian" in row.tags:
                row.etymology = row.etymology.replace("Origin: Persian:", "Cf. Persian:")
                row.tags = tuple(tag for tag in row.tags if tag not in ("loanword", "loan:Persian"))

    # ----------------------------------------------------------------------------------- audit

    def audit(self):
        """One record for each article of DSAL, with every word printed in it and what became of it."""
        for article in self.articles:
            record = {"key": article.key, "page": article.page, "entry": article.ordinal}
            repeated = source.REPEATED.get((article.page, article.ordinal))
            if repeated:
                record["status"] = f"repeated in DSAL's text; read at entry {repeated[1]}"
                yield record
                continue
            if article.key in self.builder.enlarged:
                record["adds to"] = self.key_of(self.builder.enlarged[article.key])
            lemmas = []
            for number, node in enumerate(article.nodes):
                choice = self.builder.decisions[article.key, number]
                forms = node.forms + node.inflections
                line = {
                    "text": node.text,
                    "status": choice.status,
                    "reason": choice.reason,
                    "rows": list(filter(None, (self.builder.row_of(article, form) for form in forms))),
                    "gloss": choice.gloss,
                    "meaning from": choice.sense.how if choice.sense and choice.sense.how != "own" else "",
                    "named": self.key_of(choice.sense.place) if choice.sense and choice.sense.place else "",
                    "homonym": next((form.number for form in node.forms if form.number), ""),
                    "Sanskrit of the Paṇḍits": node.entry.sanskrit,
                    "remarks": node.meaning.remarks,
                    "not installed": {form.roman: self.builder.refused[article.key, form.tag] for form in forms
                                      if (article.key, form.tag) in self.builder.refused},
                    "read as": node.notes,
                    "review": choice.review,
                }
                lemmas.append({name: value for name, value in line.items() if value})
            record["lemmas"] = lemmas
            yield record

    def key_of(self, place) -> str:
        return self.builder.row_of(place.article, place.form) or rows_module.key_of(place.article, place.form)

    def link_lines(self) -> list[list[str]]:
        """Every Kashmiri line of CDIAL, with the entry that it was found in or the reason why it was not."""
        return [[str(m.citation.line), m.citation.number, cdial.plain(m.citation.form), m.citation.gloss, m.status, m.entry, m.reason,
                 " ".join(m.candidates)] for m in self.links]

    # ---------------------------------------------------------------------------------- sample

    def sample(self) -> list[list[str]]:
        """Twenty headwords and twenty compounds or phrases, drawn by a seeded hash of their key."""
        spellings: dict[str, list[str]] = {}
        for row in self.rows:
            if row.variant_of:
                spellings.setdefault(row.variant_of, []).append(f"{row.form} ({' '.join(t for t in row.tags if t != 'alternate')})")
        markup = {article.key: article.markup for article in self.articles}
        lines = []
        for kind, pool in (("headword", [r for r in self.rows if not r.variant_of and r.key.count(":") == 2]),
                           ("phrase", [r for r in self.rows if not r.variant_of and r.key.count(":") == 3])):
            drawn = sorted(pool, key=lambda row: hashlib.sha256(f"{SAMPLE_SEED}:{row.key}".encode()).hexdigest())[:SAMPLE_SIZE]
            for row in drawn:
                article = markup[":".join(row.key.split(":")[:3])]
                lines.append([kind, row.key, row.place, row.form, row.native, row.gloss, " ".join(row.tags), row.etymology, row.notes,
                              "; ".join(spellings.get(row.key, [])), "|".join(row.parents), article])
        return lines

    SAMPLE_FIELDS = ["Kind", "Entry_Key", "Place", "Form", "Native", "Gloss", "Tags", "Etymology", "Notes", "Other_Forms",
                     "Derivation_Parent_Keys", "Markup_Of_Article"]

    # --------------------------------------------------------------------------------- numbers

    def summary(self) -> dict:
        decisions = self.builder.decisions.values()
        return {
            "articles": len(self.articles),
            "articles_repeated_in_dsal_text": len(source.REPEATED),
            "lemmas": len(self.builder.decisions),
            "lemma_statuses": dict(sorted(Counter(d.status for d in decisions).items())),
            "audit_only_reasons": dict(Counter(re.sub(r" on p\. \d+$", " in the body of the dictionary", d.reason)
                                               for d in decisions if d.status == "audit-only").most_common()),
            "forms_not_installed": dict(Counter(self.builder.refused.values()).most_common()),
            "form_rows": len(self.rows),
            "headword_rows": sum(not row.variant_of and not row.parents for row in self.rows),
            "variant_rows": sum(bool(row.variant_of) for row in self.rows),
            "derived_rows": sum(bool(row.parents) for row in self.rows),
            "rows_without_gloss": sum(not row.gloss for row in self.rows),
            "rows_without_nagari": sum(not row.native for row in self.rows),
            "persian_loans": sum("loan:Persian" in row.tags for row in self.rows),
            "cdial_lines": len({match.citation.line for match in self.links}),
            "cdial_statuses": dict(Counter(match.status for match in self.links).most_common()),
            "entries_with_a_cdial_origin": len({match.entry for match in self.links if match.status == "linked"}),
            "rows_quoted_from_a_work": len({key for key, _, _ in self.quoted}),
            "rows_by_work": dict(Counter(siglum for _, siglum, _ in self.quoted).most_common()),
            "labels_without_a_tag": dict(self.builder.unknown.most_common()),
        }

    # --------------------------------------------------------------------------------- writing

    def install(self) -> None:
        write_csv(FORM_OUTPUT, FORM_FIELDS, [row.values() for row in self.rows], header=False)
        write_json_lines(AUDIT_OUTPUT, self.audit())
        write_csv(LINK_OUTPUT, ["Line", "CDIAL", "Form", "Gloss", "Status", "Entry_Key", "Reason", "Candidates"], self.link_lines())
        write_csv(CITATION_OUTPUT, ["Entry_Key", "Siglum", "Locator"], self.quoted)
        write_csv(SAMPLE_OUTPUT, self.SAMPLE_FIELDS, self.sample())
        REPORT_OUTPUT.write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        MANIFEST_OUTPUT.write_text(json.dumps(self.manifest(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def manifest() -> dict:
        old = json.loads(MANIFEST_OUTPUT.read_text(encoding="utf-8")) if MANIFEST_OUTPUT.exists() else {}
        read, made = [SNAPSHOT, *(HERE / name for name in HAND_MADE)], [FORM_OUTPUT, AUDIT_OUTPUT, LINK_OUTPUT, CITATION_OUTPUT, SAMPLE_OUTPUT, REPORT_OUTPUT]
        return {**old, **{name: {str(path.relative_to(ROOT)): sha256(path) for path in files} for name, files in (("inputs", read), ("outputs", made))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", type=Path, help="folder of saved DSAL pages; makes the snapshot anew")
    parser.add_argument("--turner", action="store_true", help="copy Turner's Kashmiri words anew from data/cdial/cdial.csv")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--install", action="store_true", help="write the files; without it only the counts are printed")
    args = parser.parse_args()
    if args.pages:
        raw = check(list(source.snapshot_articles(args.pages)))
        if args.install:
            write_json_lines(SNAPSHOT, ({"page": page, "ordinal": ordinal, "markup": markup} for page, ordinal, markup in raw))
            print(f"{SNAPSHOT.name}: {sha256(SNAPSHOT)}")
    else:
        raw = load()
    if args.turner:
        write_csv(cdial.TURNER, cdial.FIELDS, [astuple(cited) for cited in cdial.copy_citations(CDIAL)])
    result = Import(raw, args.jobs)
    if args.install:
        result.install()
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
