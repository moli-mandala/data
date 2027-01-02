#!/usr/bin/env python3
"""Import R. S. McGregor, *The Oxford Hindi-English Dictionary* (Oxford University Press, 1993).

The text is DSAL's (1,083 pages, 34,975 articles), used with permission via the SARVA project. The pages are not
redistributed: pass the archive with ``--pages`` or ``$MCGREGOR_HINDI_PAGES``. Run from the git root (``data/``):

    python data/other/forms/raw_data/mcgregor_hindi_1993/import_source.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/mcgregor_hindi_1993/import_source.py --pages pages.tar.xz --install  # write

``source.py`` cuts the pages into articles and repairs them, ``parse.py`` reads an article, ``rows.py`` makes the
rows. README.md explains the rules and names the tables made by hand.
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
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import agree  # noqa: E402
import cdial  # noqa: E402
import chosen  # noqa: E402
import lexicon  # noqa: E402
import parse  # noqa: E402
import rows  # noqa: E402
import source  # noqa: E402
import supply  # noqa: E402

ROOT = HERE.parents[4]                               # the git root (data/)
STEM = "20261231-mcgregor-hindi"
PAGES_SHA256 = "ea8857bd094127b7b4f09693ec4eefe09825f9ddc214951c561e51a6406d49ef"
ARTICLES = 34975

FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
TEXT_OUTPUT = ROOT / f"data/other/entry_texts/{STEM}.csv"
AUDIT_OUTPUT = HERE / "audit.jsonl.gz"
SAMPLE_OUTPUT = HERE / "sample.csv"
MANIFEST = HERE / "manifest.json"
HAND_MADE = ["corrections.csv", "slips.csv", "headwords.csv", "phrases.csv", "bases.csv", "etyma.csv"]
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
               "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags"]
TEXT_FIELDS = ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
SAMPLE_FIELDS = ["Kind", "Entry_Key", "Source", "Language_ID", "Form", "Native", "Gloss", "Tags", "Etymology", "Notes", "Turner", "Links"]
SAMPLE_SEED, SAMPLE_SIZE = "mcgregor-hindi-2026-12-31-r1", 20


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, text: str) -> None:
    """A file with the same bytes whenever it has the same text, packed or not."""
    data = text.encode("utf-8")
    if path.suffix == ".gz":
        packed = io.BytesIO()
        # not compressed, so that Git keeps of a new version only the lines that changed
        with gzip.GzipFile(filename="", mode="wb", fileobj=packed, mtime=0, compresslevel=0) as stream:
            stream.write(data)
        data = packed.getvalue()
    path.write_bytes(data)


def as_csv(lines, fields: list[str] | None = None) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([fields, *lines] if fields else lines)
    return out.getvalue()


class Import:
    """Everything that is made from the pages."""

    def __init__(self, pages: Path):
        assert sha256(pages) == PAGES_SHA256, f"{pages} is not the archive that manifest.json names"
        raw = source.articles(source.saved(pages), source.corrections(HERE / "corrections.csv"), source.slips(HERE / "slips.csv"))
        assert len(raw) == ARTICLES, len(raw)
        self.articles = [parse.read(r.page, r.entry, r.html) for r in raw]
        words = lexicon.Lexicon(self.articles, lexicon.read_repairs(HERE / "headwords.csv"))
        assert not words.unused, f"headwords.csv repairs words that are not there: {len(words.unused)} {sorted(words.unused)}"
        self.chosen = chosen.read(HERE / "bases.csv", HERE / "etyma.csv")
        self.builder = rows.Builder(self.articles, words, cdial.Turner(ROOT), supply.own(HERE / "phrases.csv"), self.chosen)
        self.rows = self.builder.build()
        self.check()

    def check(self) -> None:
        keys = {row.key for row in self.rows}
        assert len(keys) == len(self.rows)
        for row in self.rows:
            assert {row.variant_of, *row.parents} - {""} <= keys, row.key
            assert sum(map(bool, (row.parameter, row.variant_of, row.borrowed_from, row.parents))) < 2, f"{row.key}: the build would take the second link for a rival origin"
            assert agree.agree(row.native, row.form), f"{row.key}: {row.native} is not {row.form}"

    # ------------------------------------------------------------------------------------ audit

    def audit(self) -> list[dict]:
        """One record for each article, with what became of it and of every word printed in it; DSAL's text itself is not repeated."""
        links = defaultdict(list)
        for key, kind, word, target, reason in self.builder.links:
            links[key].append({"names": word, "as": kind, "leads to": target} | ({"why not": reason} if reason else {}))
        records = []
        for a in self.articles:
            first = self.builder.first[a.page, a.entry, -1]
            record = {"page": a.page, "entry": a.entry, "homonym": a.hom, "word": a.deva, "roman": a.tran, "rows": [r.key for r in first],
                      "status": self.builder.status.get((a.page, a.entry, -1), "a row"), "etymology": [x for r in first for x in links[r.key]], "inside": []}
            for i, w in enumerate(a.subs):
                spot = (a.page, a.entry, i)
                record["inside"].append({"printed": rows.phrase.plain(w.printed), "words": self.builder.written[spot][0], "status": self.builder.status.get(spot, "a row"),
                                         "rows": [r.key for r in self.builder.first.get(spot, [])]})
            records.append({name: value for name, value in record.items() if value})
        return records

    def texts(self) -> list[list[str]]:
        """The sentences that show how a word is used, one text for each article."""
        found = defaultdict(list)
        for key, text, place in self.builder.usage:
            found[key, place].append(f"- {text}")
        return [["", key, "20", "usage", "markdown", "\n".join(lines), f"mcgregor[{place}]"] for (key, place), lines in found.items()]

    # ------------------------------------------------------------------------------------ sample and numbers

    def sample(self) -> list[list[str]]:
        """Twenty headwords and twenty words or phrases from inside an article, drawn by a seeded hash of their key."""
        lines = []
        for kind, pool in (("headword", [r for r in self.rows if ":s" not in r.key]), ("inside", [r for r in self.rows if ":s" in r.key])):
            for r in sorted(pool, key=lambda row: hashlib.sha256(f"{SAMPLE_SEED}:{row.key}".encode()).hexdigest())[:SAMPLE_SIZE]:
                language, turner, form, gloss, native, _, notes, place, _, etymology, key, variant, donor, parents, tags = r.values()
                lines.append([kind, key, place, language, form, native, gloss, tags, etymology, notes, turner or donor, variant or parents])
        return lines

    def summary(self) -> dict:
        kinds = Counter("variant" if r.variant_of else "borrowed" if r.borrowed_from else "reflex" if r.parameter else "derived" if r.parents else "unlinked" for r in self.rows)
        inside = Counter(self.builder.status.get((a.page, a.entry, i), "a row") for a in self.articles for i, _ in enumerate(a.subs))
        return {
            "articles": len(self.articles),
            "words_inside_articles": sum(len(a.subs) for a in self.articles),
            "what_became_of_them": dict(inside.most_common()),
            "rows": len(self.rows),
            "rows_by_language": dict(Counter(r.language for r in self.rows).most_common()),
            "rows_by_link": dict(kinds.most_common()),
            "rows_without_gloss": sum(not r.gloss for r in self.rows),
            "loans": dict(Counter(t for r in self.rows for t in r.tags if t.startswith("loan:")).most_common()),
            "articles_with_an_etymology": sum(bool(a.head.origin) for a in self.articles),
            "etymologies_by_result": {kind: dict(found.most_common()) for kind, found in self.results().items()},
            "examples_of_use": len(self.builder.usage),
        }

    def results(self) -> dict[str, Counter]:
        out = defaultdict(Counter)
        for _, kind, _, target, reason in self.builder.links:
            out[kind]["linked" if target and not reason else re.sub(r"^several.*", "several headwords", reason)] += 1
        return dict(out)

    # ------------------------------------------------------------------------------------ writing

    def install(self) -> None:
        write(FORM_OUTPUT, as_csv(r.values() for r in self.rows))
        write(TEXT_OUTPUT, as_csv(self.texts(), TEXT_FIELDS))
        write(AUDIT_OUTPUT, "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in self.audit()))
        write(SAMPLE_OUTPUT, as_csv(self.sample(), SAMPLE_FIELDS))
        old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
        files = {"made by hand": [HERE / name for name in HAND_MADE], "made by the importer": [FORM_OUTPUT, TEXT_OUTPUT, AUDIT_OUTPUT, SAMPLE_OUTPUT]}
        new = {**old, "counts": self.summary(), **{name: {str(p.relative_to(ROOT)): sha256(p) for p in paths} for name, paths in files.items()}}
        write(MANIFEST, json.dumps(new, ensure_ascii=False, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", type=Path, default=os.environ.get("MCGREGOR_HINDI_PAGES"), help="pages.tar.xz, DSAL's saved pages")
    parser.add_argument("--install", action="store_true", help="write the files; without it only the counts are printed")
    args = parser.parse_args()
    if not args.pages or not Path(args.pages).is_file():
        raise SystemExit("DSAL's saved pages are needed: --pages pages.tar.xz or $MCGREGOR_HINDI_PAGES (see README.md)")
    result = Import(Path(args.pages))
    if args.install:
        result.install()
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
