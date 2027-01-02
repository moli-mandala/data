#!/usr/bin/env python3
"""Import A. A. Macdonell, *A Sanskrit-English Dictionary* (London: Longmans, Green, and Co., 1893).

The text is that of the Cologne Digital Sanskrit Dictionaries (mdtxt.zip, version 2020, CC BY-NC-SA 3.0). The zip is not
redistributed: pass it with ``--zip`` or ``$MACDONELL_ZIP``. Run from the git root (``data/``):

    python data/other/forms/raw_data/macdonell_sanskrit_1893/import_source.py --zip mdtxt.zip            # dry run
    python data/other/forms/raw_data/macdonell_sanskrit_1893/import_source.py --zip mdtxt.zip --install  # write

``source.py`` reads the articles and repairs them, ``lexicon.py`` makes the list of the words with their meanings, ``rows.py``
the rows, ``links.py`` adds the links of links.csv; those of roots.csv go into the etymology sidecar. README.md explains the rules and names the tables made by hand.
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
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import idioms  # noqa: E402
import lexicon  # noqa: E402
import links  # noqa: E402
import rows  # noqa: E402
import source  # noqa: E402

ROOT = HERE.parents[4]                               # the git root (data/)
sys.path.insert(0, str(ROOT))

from assign_form_ids import fingerprint, mint_id  # noqa: E402

STEM = "20270102-macdonell-sanskrit"
ZIP_SHA256 = "b4d827ec761dcbe229a75ee85f8882dc22b0965c3e3bafe8d99ec8a7ec152ccb"
ARTICLES = 20752

FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
TEXT_OUTPUT = ROOT / f"data/other/entry_texts/{STEM}.csv"
SIDECAR = ROOT / f"data/other/forms/etymologies/{STEM}.csv"
REGISTRY = ROOT / "data/form-identities.csv"
CITATIONS = HERE / "citations.csv"
AUDIT_OUTPUT = HERE / "audit.jsonl.gz"
SAMPLE_OUTPUT = HERE / "sample.csv"
MANIFEST = HERE / "manifest.json"
HAND_MADE = ["additions.csv", "corrections.csv", "forms.csv", "gaps.csv", "idioms.csv", "joins.csv", "links.csv", "meanings.csv", "remarks.csv", "returns.csv",
             "roots.csv"]
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
               "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source"]
TEXT_FIELDS = ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
SAMPLE_FIELDS = ["Kind", "Entry_Key", "Source", "Form", "Native", "Gloss", "Tags", "Etymology", "Notes", "Turner", "Links", "Link_Source"]
SAMPLE_SEED, SAMPLE_SIZE = "macdonell-sanskrit-2027-01-02, third sample", 20
SIDECAR_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
ROOT_NOTE = "Turner's root "                         # begins the note of every link that roots.csv makes
TEXTS = {"RV": "RV", "AV": "AV", "VS": "VS", "TS": "TS", "ŚBr": "ŚB"}             # tag → the sign that the book prints


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, text: str) -> None:
    """A file with the same bytes whenever it has the same text, packed or not."""
    data = text.encode("utf-8")
    if path.suffix == ".gz":
        packed = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=packed, mtime=0) as stream:
            stream.write(data)
        data = packed.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def as_csv(lines, fields: list[str] | None = None) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([fields, *lines] if fields else lines)
    return out.getvalue()


class Import:
    """Everything that is made from the zip."""

    def __init__(self, archive: Path):
        assert sha256(archive) == ZIP_SHA256, f"{archive} is not the version 2020 that manifest.json names"
        self.articles = source.articles(source.text(archive), source.corrections(HERE / "corrections.csv"))
        assert len(self.articles) == ARTICLES, len(self.articles)
        self.lexicon = lexicon.Lexicon(self.articles)
        self.lexicon.check()
        self.table = rows.Rows(self.lexicon)
        self.table.check()
        self.rows = self.table.rows
        links.apply(self.rows)
        self.idioms = idioms.Idioms(self.lexicon)
        self.check()

    def check(self) -> None:
        keys = {row.key for row in self.rows}
        assert len(keys) == len(self.rows)
        for row in self.rows:
            assert sum(map(bool, (row.parameter, row.variant, row.parents))) < 2, f"{row.key}: the build would take the second link for a rival origin"
            assert bool(row.link_source) == bool(row.parameter or row.variant or row.parents), row.key
        assert not links.circles(self.rows)

    # ------------------------------------------------------------------------------------ what is written

    def texts(self) -> list[list[str]]:
        """The idioms and examples, one text for each word that has some."""
        found = defaultdict(list)
        for entry, page, text in self.idioms.lines:
            found[self.table.of_entry[id(entry)].key, rows.headword(entry.article), page].append(f"- {text}")
        return [["", key, "20", "usage", "markdown", "\n".join(dict.fromkeys(lines)), f"{rows.SOURCE}[p. {page}, s.v. {word}]"] for (key, word, page), lines in found.items()]

    @cached_property
    def roots(self) -> list[list[str]]:
        """The links of 181 roots to Turner's roots. Those have only an f_ address, which the forms file cannot name."""
        rows_of = {row.key: row for row in self.rows}
        with (HERE / "roots.csv").open(encoding="utf-8", newline="") as stream:
            table = {links.PREFIX + line["Entry_Key"]: line for line in csv.DictReader(stream)}
        assert not (unknown := table.keys() - rows_of.keys()), sorted(unknown)
        assert not (twice := [key for key in table if rows_of[key].link_source]), twice
        ids = self.permanent_ids(set(table))
        made = [[ids[key], line["Etymon_ID"], "variant", "1", "accepted", line["Source"], ROOT_NOTE + line["Root"], ""] for key, line in table.items()]
        later = []
        if SIDECAR.exists():                         # links that others added since
            with SIDECAR.open(encoding="utf-8", newline="") as stream:
                later = [line for line in list(csv.reader(stream))[1:] if not line[6].startswith(ROOT_NOTE)]
        return made + later

    def permanent_ids(self, wanted: set[str]) -> dict[str, str]:
        """The address of a word: the registered one, or the one that the next build makes from its key and its place."""
        with REGISTRY.open(encoding="utf-8", newline="") as stream:
            lines = csv.DictReader(stream)
            assert "Source_Key" in (lines.fieldnames or ()), f"{REGISTRY} is a Git LFS pointer; the real file is needed"
            known = {line["Source_Key"]: line["Form_ID"] for line in lines if line["Source_Key"] in wanted and line["Status"] == "active"}
        for place, row in enumerate(self.rows):
            if row.key in wanted and row.key not in known:
                known[row.key] = mint_id(fingerprint({}, row.key), f"{STEM}-{place}", set())
        return known

    def citations(self) -> list[list[str]]:
        """The Vedic texts that the book names beside a word; they date it."""
        return [[row.key, sign, f"p. {row.entry.page}"] for row in self.rows for tag, sign in TEXTS.items() if tag in row.tags]

    def left_out(self) -> list[tuple[str, str, str]]:
        """The words of the book that are no row: article, form, reason. Those of meanings.csv with ‹-› only name another word, or are two words."""
        return self.table.left_out + [(number, form, "given in another place, or no word of its own") for (number, form), told in self.lexicon.by_hand.items() if told == "-"]

    def audit(self) -> list[dict]:
        """One record for each article: its rows, and what has none and why. The text of the book is not repeated."""
        made, missing, unused = defaultdict(list), defaultdict(list), defaultdict(list)
        for row in self.rows:
            made[row.entry.article.number].append(row.key)
        for number, form, why in self.left_out():
            missing[number].append({"form": form, "why": why})
        for number, form, why in self.idioms.left_out:
            unused[number].append({"form": form, "why": why})
        records = []
        for a in self.articles:
            record = {"article": a.number, "page": a.page, "word": rows.headword(a), "rows": made[a.number], "without a row": missing[a.number], "idioms not taken": unused[a.number]}
            records.append({name: value for name, value in record.items() if value})
        return records

    def sample(self) -> list[list[str]]:
        """Twenty headwords, twenty words from inside an article and twenty verbs, drawn by a seeded hash of their key."""
        lines = []
        for kind, pool in (("headword", [r for r in self.rows if r.entry.verb is None and r.entry.place == 0]),
                           ("inside", [r for r in self.rows if r.entry.verb is None and r.entry.place]), ("verb", [r for r in self.rows if r.entry.verb is not None])):
            for r in sorted(pool, key=lambda row: hashlib.sha256(f"{SAMPLE_SEED}:{row.key}".encode()).hexdigest())[:SAMPLE_SIZE]:
                lines.append([kind, r.key, r.source, r.form, r.native, r.gloss, " ".join(r.tags), r.etymology, "; ".join(r.notes), r.parameter, r.variant or "|".join(r.parents), r.link_source])
        return lines

    def summary(self) -> dict:
        kinds = Counter("same word as Turner's" if r.parameter else "variant" if r.variant else "component" if len(r.parents) > 1 else "derived" if r.parents else "no link" for r in self.rows)
        return {
            "articles": len(self.articles),
            "rows": len(self.rows),
            "rows_of_verbs": sum(r.entry.verb is not None for r in self.rows),
            "rows_without_a_word_class": sum(not r.tags for r in self.rows),
            "left_out": dict(Counter(why.split(":")[0] for _, _, why in self.left_out()).most_common()),
            "rows_by_link": dict(kinds.most_common()),
            "links_by_source": dict(Counter(";".join(part.split("[")[0] for part in r.link_source.split(";")) for r in self.rows if r.link_source).most_common()),
            "roots_linked_in_the_sidecar": sum(line[6].startswith(ROOT_NOTE) for line in self.roots),
            "words_cited_from_a_text": dict(Counter(sign for _, sign, _ in self.citations()).most_common()),
            "idioms": len(self.idioms.lines),
            "idioms_not_taken": len(self.idioms.left_out),
        }

    def install(self) -> None:
        write(FORM_OUTPUT, as_csv(r.line() for r in self.rows))
        write(TEXT_OUTPUT, as_csv(self.texts(), TEXT_FIELDS))
        write(SIDECAR, as_csv(self.roots, SIDECAR_FIELDS))
        write(CITATIONS, as_csv(self.citations(), ["Entry_Key", "Siglum", "Locator"]))
        write(AUDIT_OUTPUT, "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in self.audit()))
        write(SAMPLE_OUTPUT, as_csv(self.sample(), SAMPLE_FIELDS))
        old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
        files = {"made by hand": [HERE / name for name in HAND_MADE], "made by the importer": [FORM_OUTPUT, TEXT_OUTPUT, SIDECAR, CITATIONS, AUDIT_OUTPUT, SAMPLE_OUTPUT]}
        new = {**old, "counts": self.summary(), **{name: {str(p.relative_to(ROOT)): sha256(p) for p in paths} for name, paths in files.items()}}
        write(MANIFEST, json.dumps(new, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", type=Path, default=os.environ.get("MACDONELL_ZIP"), help="mdtxt.zip, Cologne's text of the book")
    parser.add_argument("--install", action="store_true", help="write the files; without it only the counts are printed")
    args = parser.parse_args()
    if not args.zip or not Path(args.zip).is_file():
        raise SystemExit("Cologne's text is needed: --zip mdtxt.zip or $MACDONELL_ZIP (see README.md)")
    result = Import(Path(args.zip))
    if args.install:
        result.install()
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
