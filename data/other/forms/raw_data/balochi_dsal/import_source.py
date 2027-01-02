#!/usr/bin/env python3
"""Import DSAL's five vocabularies of Balochi: Dames 1881 and 1922, Barker and Mengal 1969, Mumtaz Ahmad 1985, Collett 1986.

The text is DSAL's, used with permission via the SARVA project. The pages are not redistributed: pass the folder that holds
``barker-baluchi/pages.tar.xz`` and the other four archives with ``--copies`` or ``$DSAL_COPIES``. Run from the git root (``data/``):

    python data/other/forms/raw_data/balochi_dsal/import_source.py --copies dsal            # dry run
    python data/other/forms/raw_data/balochi_dsal/import_source.py --copies dsal --install  # write

``pages.py`` cuts the pages into entries; ``barker.py``, ``collett.py``, ``mumtaz.py`` and ``dames.py`` read an entry of each
book, ``course_rows.py`` and ``dames_rows.py`` make the rows, ``loans.py`` gives the loans their source words, ``letters.py``
knows the letters. README.md explains the rules and names the tables made by hand.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import barker  # noqa: E402
import collett  # noqa: E402
import course_rows  # noqa: E402
import dames_books  # noqa: E402
import dames_rows  # noqa: E402
import dames_words  # noqa: E402
import letters  # noqa: E402
import loans  # noqa: E402
import mumtaz  # noqa: E402
import pages  # noqa: E402
from rows import Row  # noqa: E402

ROOT = HERE.parents[4]                               # the git root (data/)
STEM = "20270102-balochi-dsal"
COPIES = {                                           # DSAL's title → SHA-256 of the archive of its pages
    "barker-baluchi": "03eb3a722d7cb73b9a021175e7945db01027aa82ee5f62b4331dcdd472d08e6f",
    "collett-baluchi": "e4020765a49d3028f7f5f0b26ddfb20b5576711d7b4b2ae8d16dcc3a36c8a5c2",
    "mumtaz-baluchi": "0595aab1f780132cffebed0eb29760a8c4bcb5cfb96e33d68f5f639198cd324e",
    "dames-sketch-balochi": "08c6e94e00c600c2342268145bf7cca394363d1648d35f28d5f370fae0e83432",
    "dames-textbook-balochi": "f97cf33aea3328d59ad9c8913bbabccec38d635d24dd74f2a3022ddfc9429087",
}
ENTRIES = {"barker": 2769, "mumtaz": 2085, "collett": 2452, "dames": 5952}        # Dames: both books, with those read from the scans

FORM_OUTPUT = ROOT / f"data/other/forms/{STEM}.csv"
AUDIT_OUTPUT = HERE / "audit.jsonl"
SAMPLE_OUTPUT = HERE / "sample.csv"
MANIFEST = HERE / "manifest.json"
FORM_FIELDS = ["Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
               "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source"]
SAMPLE_FIELDS = ["Book", "Entry_Key", "Place", "Source", "Form", "Jambu", "Native", "Gloss", "Tags", "Etymology", "Notes", "Links", "Link_Source"]
SAMPLE_SEED, SAMPLE_SIZE = "balochi-dsal-2027-01-02d", 20
EASTERN_HILL = "dialect:Bal:EHB:Eastern%20Hill%20Balochi"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def as_csv(lines, fields: list[str] | None = None) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([fields, *lines] if fields else lines)
    return out.getvalue()


def spelled(form: str) -> str:
    """The book's own spelling; letters that some speakers leave out stand in round brackets, as in Jambu's other sources."""
    return unicodedata.normalize("NFC", form.replace("[", "(").replace("]", ")"))


def written(text: str, book: str) -> str:
    """A note, a meaning or an origin as the table has it: the book's Balochi words, which stand between ‹ ›, in Jambu's letters."""
    def house(found: re.Match) -> str:
        return "".join(letters.house(part, book) if re.search(r"\w", part) and part != "X" else part for part in re.split(r"(X|\.\.\.|[!?])", found[1]))
    return re.sub(r"‹([^›]*)›", house, text)


class Import:
    """Everything that is made from the pages."""

    def __init__(self, copies: Path):
        archives = {title: copies / title / "pages.tar.xz" for title in COPIES}
        for title, path in archives.items():
            assert sha256(path) == COPIES[title], f"{path} is not the archive that manifest.json names"
        self.entries = {name: [reader.parse(*pages.plain(entry)) for entry in pages.entries(archives[f"{name}-baluchi"])]
                        for name, reader in (("barker", barker), ("mumtaz", mumtaz), ("collett", collett))}
        self.entries["dames"] = dames_books.books({"1881": list(pages.entries(archives["dames-sketch-balochi"])), "1922": list(pages.entries(archives["dames-textbook-balochi"]))})
        assert {name: len(found) for name, found in self.entries.items()} == ENTRIES
        self.courses = {name: course_rows.Book(name, self.entries[name]) for name in ("barker", "mumtaz", "collett")}
        self.books: dict[str, list[Row]] = {name: book.build() for name, book in self.courses.items()}
        self.words = dames_words.finish(dames_words.join(self.entries["dames"]))
        self.books["dames"] = dames_rows.build(self.words)
        for row in self.books["dames"]:
            row.tag(EASTERN_HILL)
        course_rows.join(self.books)
        assert not (odd := loans.give(self.books)), odd
        self.rows = [row for rows in self.books.values() for row in rows]
        self.check()

    def check(self) -> None:
        keys = {row.key for row in self.rows}
        assert len(keys) == len(self.rows)
        for row in self.rows:
            assert row.gloss, f"{row.key} has no meaning"
            assert sum(map(bool, (row.variant, row.borrowed, row.parents))) < 2, f"{row.key}: the build would take the second link for a rival origin"
            assert bool(row.link_source) == bool(row.variant or row.borrowed or row.parents), row.key
            assert all(other.key in keys and other is not row for other in [*row.parents, *([row.variant] if row.variant else [])]), row.key
        seen: dict[str, int] = {}                     # no word may come from itself
        def deep(row: Row, above: tuple[str, ...]) -> None:
            assert row.key not in above, f"links in a circle: {above}"
            if row.key not in seen:
                for other in [*row.parents, *([row.variant] if row.variant else [])]:
                    deep(other, (*above, row.key))
                seen[row.key] = 1
        for row in self.rows:
            deep(row, ())

    # ------------------------------------------------------------------------------------ what is written

    def line(self, row: Row) -> list[str]:
        said = letters.spoken(row.form) if row.book in ("barker", "mumtaz") else ""
        return ["Bal", "", spelled(row.form), written(row.gloss, row.book), row.native, said, "; ".join(written(note, row.book) for note in row.notes), row.source, "",
                written(row.etymology, row.book), row.key, row.variant.key if row.variant else "", row.borrowed, "|".join(other.key for other in row.parents),
                " ".join(row.tags), row.link_source]

    def audit(self) -> list[dict]:
        """One record for each entry of DSAL's text and of the scans: the rows that it has. The text of the books is not repeated."""
        made = defaultdict(list)
        for row in self.rows:
            made[row.book, row.place].append(row)
        records = []
        for name in ("barker", "mumtaz", "collett"):
            for e in self.entries[name]:
                place = f"{int(e.page)}.{e.number}"
                rows = made[name, place] or [next(r for r in self.books[name] if r.form.strip() == e.form.strip("!? ") and f"[p. {int(e.page)}]" in r.source)]
                records.append({"book": course_rows.KEYS[name], "page": e.page, "entry": e.number, "rows": [r.key for r in rows]})
        of = {id(e): word for word in self.words for e in (word.new, word.old, *word.olds) if e}
        for e in self.entries["dames"]:
            rows = made["dames", of[id(e)].place()] if id(e) in of else []
            records.append({"book": e.book, "page": e.page, **({"word": e.form, "from": "the scan"} if e.scan else {"entry": e.place}), "rows": [r.key for r in rows]})
        return records

    def sample(self) -> list[list[str]]:
        """Twenty words of each book, drawn by a seeded hash of their key."""
        lines = []
        for name, rows in self.books.items():
            for row in sorted(rows, key=lambda r: hashlib.sha256(f"{SAMPLE_SEED}:{r.key}".encode()).hexdigest())[:SAMPLE_SIZE]:
                _, _, form, gloss, native, _, notes, source, _, etymology, key, variant, donor, parents, tags, behind = self.line(row)
                lines.append([name, key, row.place, source, form, letters.house(row.form, name), native, gloss, tags, etymology, notes, variant or donor or parents, behind])
        return lines

    def summary(self) -> dict:
        def kinds(rows: list[Row]) -> dict[str, int]:
            return dict(Counter("variant" if r.variant else "borrowed" if r.borrowed else "component" if len(r.parents) > 1 else "derived" if r.parents else "no link" for r in rows).most_common())
        return {
            "entries": {name: len(found) for name, found in self.entries.items()},
            "entries_read_from_the_scans": sum(e.scan for e in self.entries["dames"]),
            "words_of_dames_in_both_books": sum(bool(w.old and w.new) for w in self.words),
            "rows": {name: len(rows) for name, rows in self.books.items()},
            "rows_by_link": {name: kinds(rows) for name, rows in self.books.items()},
            "links_by_source": dict(Counter(r.link_source for r in self.rows if r.link_source).most_common()),
            "loans_by_dictionary": dict(Counter(r.borrowed.split(":")[0] for r in self.rows if r.borrowed).most_common()),
            "rows_by_dialect": dict(Counter(tag.split(":")[2] for r in self.rows for tag in r.tags if tag.startswith("dialect:")).most_common()),
        }

    def install(self) -> None:
        FORM_OUTPUT.write_text(as_csv(self.line(row) for row in self.rows), encoding="utf-8")
        AUDIT_OUTPUT.write_text("".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in self.audit()), encoding="utf-8")
        SAMPLE_OUTPUT.write_text(as_csv(self.sample(), SAMPLE_FIELDS), encoding="utf-8")
        old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
        files = {"made by hand": sorted([*HERE.glob("*.txt"), HERE / "same_words.csv"]), "made by the importer": [FORM_OUTPUT, AUDIT_OUTPUT, SAMPLE_OUTPUT]}
        new = {**old, "counts": self.summary(), **{name: {str(path.relative_to(ROOT)): sha256(path) for path in paths} for name, paths in files.items()}}
        MANIFEST.write_text(json.dumps(new, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--copies", type=Path, default=os.environ.get("DSAL_COPIES"), help="the folder with the archives of DSAL's pages")
    parser.add_argument("--install", action="store_true", help="write the files; without it only the counts are printed")
    args = parser.parse_args()
    if not args.copies or not Path(args.copies).is_dir():
        raise SystemExit("DSAL's pages are needed: --copies FOLDER or $DSAL_COPIES (see README.md)")
    result = Import(Path(args.copies))
    if args.install:
        result.install()
    print(json.dumps(result.summary(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
