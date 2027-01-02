#!/usr/bin/env python3
"""Import S. G. Tulpule and Anne Feldhaus, *A Dictionary of Old Marathi* (1999): all of its 19,907 articles.

The text is DSAL's (807 pages), used with permission via the SARVA project. The pages are not redistributed: name the
saved ones, the folder or ``pages.tar.xz``, with ``--pages`` or ``$TULPULE_PAGES``. Run from the git root (``data/``):

    python data/other/forms/raw_data/tulpule_1999/import_tulpule.py --pages pages.tar.xz            # dry run
    python data/other/forms/raw_data/tulpule_1999/import_tulpule.py --pages pages.tar.xz --install  # write
    python data/other/forms/raw_data/tulpule_1999/import_tulpule.py --pages pages.tar.xz --sample 7 # 40 articles beside their rows

The rows that Jambu has had since August 2026 stay in ``20260810-tulpule-old-marathi.csv`` (``first-file.txt`` holds
their keys); all others are in ``20270101-tulpule-old-marathi-rest.csv``. ``links.csv`` holds the origin of every
article as it was decided, so that a change of Turner's tables does not change this dictionary. See README.md.
It also names words of the dictionaries in ``OTHERS``, whose files must be there.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import book  # noqa: E402
import origin  # noqa: E402
import records  # noqa: E402

ROOT = HERE.parents[4]
SOURCE, CLAUDE = "tulpule1999", "claude-opus-5-6"
FIRST, REST = "20260810-tulpule-old-marathi", "20270101-tulpule-old-marathi-rest"
FIELDS = ("Language_ID Parameter_ID Form Gloss Native Phonemic Notes Source Cognateset Etymology "
          "Entry_Key Variant_Of_Key Borrowed_From_Key Derivation_Parent_Keys Tags Link_Source").split()
LINK_FIELDS = "Form_ID Etymon_ID Kind Rank Status Source Notes Pos".split()
AUDIT_FIELDS = "Article Headwords Label Origin Senses Idioms Repaired Rows First_File Outcome".split()
BY_THE_BOOK = ("book", "spelling", "see")       # the word that it names, its "cf. …" and its "See …"
IN_SIDECAR = ("word", "words", "set")           # a file of words cannot hold these links
OTHERS = {"kittel1968": "20261231-kittel-kannada", "steingass1892": "20270101-steingass-persian",
          "macdonell": "20270102-macdonell-sanskrit"}        # the dictionaries whose words links.csv names by Entry_Key → their files
TABLES = "corrections.csv headwords.csv nasals.csv remarks.csv links.csv first-file.txt citations.csv.gz".split()

Row = dict[str, str]


@dataclass
class Link:
    """A line of links.csv: what the word comes from, and how it is connected with it."""

    kind: str                       # reflex, loan, formed, parts, own, word, words, set, variant, misreading, none or ""
    targets: list[str]              # Turner's numbers, articles of this book ("683.1"), words of another dictionary
                                    # ("macdonell:yūpa-1"), words of Jambu ("f_…") or its sets ("j17")
    loan: str = ""                  # the language that the word was borrowed from, or "unknown"
    doubt: bool = False
    headword: str = ""
    basis: str = ""                 # who says so: BY_THE_BOOK, or Claude after Turner's Marathi words or its own reading

    def key(self, target: str) -> str:
        return target if ":" in target else main_key(target) if "." in target else f"id:{target}"

    def source(self, place: str) -> str:
        """Who stands behind the link: the book, or Claude after the entries of Turner and of others that it chose."""
        if self.basis in BY_THE_BOOK:
            return place
        entries = [target for target in self.targets if target[0].isdigit() and "." not in target]
        others = [places()[target] for target in self.targets if ":" in target]
        return ";".join([f"CDIAL[{', '.join(entries)}]"] * bool(entries) + others + [CLAUDE])


def read_links() -> dict[str, Link]:
    return {row["Article"]: Link(row["Kind"], row["Target"].split(), row["Loan"], bool(row["Doubt"]), row["Headword"],
                                 row["Basis"]) for row in records.rows("links.csv")}


@lru_cache
def places() -> dict[str, str]:
    """Entry_Key → Source of the words of other dictionaries that links.csv names. The build passes over a key that is not there."""
    wanted = {target for link in read_links().values() for target in link.targets if ":" in target}
    found = {}
    for stem in {OTHERS[key.split(":")[0]] for key in wanted}:
        with (ROOT / f"data/other/forms/{stem}.csv").open(encoding="utf-8", newline="") as stream:
            found |= {row[10]: row[7] for row in csv.reader(stream) if row[10] in wanted}
    if missing := sorted(wanted - found.keys()):
        raise SystemExit(f"links.csv names words that the other dictionaries do not have: {missing[:5]}")
    return found


def main_key(article: str) -> str:
    """The key of the first spelling of an article: 683.1 → tulpule:p683:e1:v1."""
    page, number = article.split(".")
    return f"tulpule:p{page}:e{number}:v1"


def place(row_or_record) -> str:
    return f"{SOURCE}[p. {row_or_record.page}, entry {row_or_record.number}]"


# what the bracket on the origin says about the making of a word, where no question mark follows
MADE = {"onomatopoeia": re.compile(r"(?:^|; )onom[ao]to\b(?!\.?\?)"), "reduplicated": re.compile(r"\bredupl\b(?!\.?\?)")}


class Importer:
    def __init__(self, pages: Path) -> None:
        self.links = read_links()
        places()                    # stops here if one of their words is missing in the other dictionaries
        self.entries: dict[str, book.Entry] = {}
        self.records: dict[str, records.Record] = {}
        reader = records.Reader()
        self.repairs = reader.repairs
        self.heads = reader.heads
        for page, source in book.pages(pages):
            for entry in book.articles(page, source.decode("utf-8"), reader.repairs):
                record = reader.read(entry)
                self.entries[record.article], self.records[record.article] = entry, record
        if list(self.records) != list(self.links):
            raise SystemExit("these pages do not have the articles of links.csv")

    def gloss(self, record: records.Record, link: Link) -> str:
        """The meaning. An article that only says "See X" has the one of X."""
        if not record.gloss and link.kind == "variant":
            return self.records[link.targets[0]].gloss
        return record.gloss

    @staticmethod
    def tags(record: records.Record, word: records.Word, link: Link, first: bool) -> str:
        tags = [tag for tag in record.tags if not word.gender or tag not in ("m", "f", "n")]
        if word.gender:
            tags.insert(tags.index("noun"), word.gender)
        tags += [tag for tag, mark in MADE.items() if mark.search(record.printed)]
        if link.loan:
            tags += ["loanword"] + ([f"loan:{link.loan}"] if link.loan != "unknown" else [])
        if first and link.doubt and link.kind not in IN_SIDECAR:        # the sidecar says so itself
            tags.append("uncertain")
        return " ".join(tags)

    def rows(self, record: records.Record, link: Link, head: str = "") -> list[Row]:
        """A row for each spelling: the first one carries the origin, the others hang on it. Idioms hang on the headword."""
        out, first = [], f"{record.key}:v1"
        for at, word in enumerate(record.words, 1):
            row = dict.fromkeys(FIELDS, "") | {
                "Language_ID": "OM", "Form": word.form, "Gloss": self.gloss(record, link), "Native": word.native,
                "Notes": "; ".join(record.notes), "Source": place(record), "Etymology": origin.tidy(record.printed),
                "Entry_Key": f"{record.key}:v{at}", "Tags": self.tags(record, word, link, at == 1),
            }
            if at > 1:
                row["Variant_Of_Key"] = first
                row["Link_Source"] = place(record)
            elif head:
                row["Derivation_Parent_Keys"] = head
                row["Link_Source"] = place(record)
            elif link.kind == "reflex":
                row["Parameter_ID"], = link.targets
            elif link.kind in ("loan", "variant"):
                row["Borrowed_From_Key" if link.kind == "loan" else "Variant_Of_Key"], = map(link.key, link.targets)
            elif link.kind in ("formed", "parts", "own"):
                row["Derivation_Parent_Keys"] = "|".join(map(link.key, link.targets))
            if at == 1 and link.targets and link.kind not in IN_SIDECAR:
                row["Link_Source"] = link.source(row["Source"])
            out.append(row)
        for idiom in record.idioms:
            out += self.rows(idiom, Link("", []), first)
        return out

    def build(self) -> dict[str, list[Row]]:
        """The rows of both files, by the stem of the file."""
        first = frozenset((HERE / "first-file.txt").read_text(encoding="utf-8").split())
        files: dict[str, list[Row]] = {FIRST: [], REST: []}
        for article, record in self.records.items():
            link, forms = self.links[article], " | ".join(word.form for word in record.words)
            if link.headword != forms:
                raise SystemExit(f"links.csv has {link.headword!r} for article {article}, the book {forms!r}")
            if link.kind != "misreading":
                for row in self.rows(record, link):
                    files[FIRST if row["Entry_Key"] in first else REST].append(row)
        if missing := first - {row["Entry_Key"] for row in files[FIRST]}:
            raise SystemExit(f"first-file.txt has keys that no row has: {sorted(missing)[:5]}")
        return files

    def sidecars(self, files: dict[str, list[Row]]) -> dict[str, list[Row]]:
        """The links to words of other languages in Jambu and to its own cognate sets."""
        linked = {main_key(article): article for article, link in self.links.items() if link.kind in IN_SIDECAR}
        out: dict[str, list[Row]] = {}
        for stem, rows in files.items():
            out[stem] = []
            for key, form_id in permanent_ids(stem, rows, set(linked)).items():
                article = linked[key]
                record, link = self.records[article], self.links[article]
                claims = [claim for proposal in record.origin.proposals for claim in proposal]
                if link.kind == "set":                     # of some sets the book names the word that heads them
                    named = claims[:1] if link.basis in BY_THE_BOOK else []
                    source = link.source(place(record))
                else:                                      # the book names the language at most; most Arabic words came through Persian
                    same = {"Persian", "Arabic"} if link.loan in ("Persian", "Arabic") else {link.loan}
                    named = [claim for claim in claims if claim.language in same]
                    source = f"{place(record)};{CLAUDE}" if named else CLAUDE
                note = ("the dictionary derives the word from " + f"{named[0].language} {named[0].words}".rstrip() if named
                        else "the origin is not the dictionary's")
                parts = link.kind == "words"               # the build wants to know their order
                relation = "component" if parts else "reflex" if link.kind == "set" and not link.loan else "borrowed"
                out[stem] += [dict(zip(LINK_FIELDS, (
                    form_id, target, relation, "1", "uncertain" if link.doubt else "accepted",
                    source, note, str(n) if parts else ""))) for n, target in enumerate(link.targets, 1)]
        return out

    def audit(self, files: dict[str, list[Row]]) -> list[Row]:
        """What became of each article."""
        rows = Counter(row["Source"] for stem in files for row in files[stem])
        first = Counter(row["Source"] for row in files[FIRST])
        out = []
        for article, entry in self.entries.items():
            record = self.records[article]
            repaired = [name for name, done in (
                ("text", article in self.repairs), ("headword", any(a == article for a, _ in self.heads))) if done]
            out.append(dict(zip(AUDIT_FIELDS, map(str, (
                article, " | ".join(native for native, _ in entry.heads), entry.label, entry.origin, len(entry.senses),
                len(entry.idioms), " ".join(repaired), rows[place(record)], first[place(record)],
                "no row: the book calls it a wrong reading" if self.links[article].kind == "misreading" else "rows")))))
        return out


def permanent_ids(stem: str, rows: list[Row], wanted: set[str]) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give."""
    sys.path.insert(1, str(ROOT))
    from assign_form_ids import fingerprint, mint_id

    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as stream:
        known = {row["Source_Key"]: row["Form_ID"] for row in csv.DictReader(stream)
                 if row["Source_Key"] in wanted and row["Status"] == "active"}
    return {row["Entry_Key"]: known.get(row["Entry_Key"]) or mint_id(fingerprint({}, row["Entry_Key"]), f"{stem}-{at}", set())
            for at, row in enumerate(rows) if row["Entry_Key"] in wanted}


def text(fields: list[str], rows: list[Row], header: bool = True) -> bytes:
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fields, lineterminator="\n")
    if header:
        writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def counts(importer: Importer, files: dict[str, list[Row]], sidecars: dict[str, list[Row]]) -> dict:
    every = [row for rows in files.values() for row in rows]
    return {
        "articles": len(importer.records),
        "articles without a row": sum(1 for link in importer.links.values() if link.kind == "misreading"),
        "rows": {stem: len(rows) for stem, rows in files.items()},
        "spellings after the first": sum(1 for row in every if not row["Entry_Key"].endswith(":v1")),
        "idioms": sum(1 for row in every if ":i" in row["Entry_Key"] and row["Entry_Key"].endswith(":v1")),
        "links of the articles": dict(Counter(link.kind or "no origin" for link in importer.links.values()).most_common()),
        "links in the sidecars": {stem: len(rows) for stem, rows in sidecars.items()},
        "rows whose link is the dictionary's own": sum(1 for row in every if row["Link_Source"].startswith(SOURCE)),
        "rows whose link Claude worked out": sum(1 for row in every if row["Link_Source"].endswith(CLAUDE)),
        "rows marked as loans": sum(1 for row in every if "loanword" in row["Tags"].split()),
        "rows with a doubtful origin": sum(1 for row in every if "uncertain" in row["Tags"].split())
        + sum(1 for rows in sidecars.values() for row in rows if row["Status"] == "uncertain"),
    }


def sample(seed: int, articles) -> list[str]:
    """Forty articles drawn at random, the same ones for the same seed. sample-review.csv has the verdicts on twelve draws."""
    return sorted(random.Random(seed).sample(list(articles), 40), key=lambda article: [*map(int, article.split("."))])


def show(seed: int, pages: Path, importer: Importer, files: dict[str, list[Row]]) -> None:
    """Print the articles of a sample as DSAL has them, with the quotations cut short, and under each one its rows."""
    wanted = set(sample(seed, importer.links))
    for page, source in book.pages(pages):
        for number, found in enumerate(book.ARTICLE.finditer(source.decode("utf-8")), 1):
            if (article := f"{page}.{number}") not in wanted:
                continue
            short = re.sub(r"<d>(.{42}).*?</d>", r"<d>\1…</d>", found[0], flags=re.S)
            print(f"\n{article}  {book.plain(re.sub('<[^>]+>', ' ', short))}")
            for row in (row for rows in files.values() for row in rows if row["Source"] == place(importer.records[article])):
                print("    " + " | ".join(f"{name}: {row[name]}" for name in FIELDS[1:] if row[name] and name != "Source"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pages", default=os.environ.get("TULPULE_PAGES"), help="DSAL's pages: the folder or pages.tar.xz")
    parser.add_argument("--install", action="store_true", help="write the files")
    parser.add_argument("--sample", type=int, metavar="SEED", help="only print forty random articles and their rows")
    args = parser.parse_args()
    if not args.pages:
        parser.error("the pages are not redistributed: name the saved ones with --pages or $TULPULE_PAGES")
    importer = Importer(Path(args.pages))
    files = importer.build()
    keys = Counter(row["Entry_Key"] for rows in files.values() for row in rows)
    assert max(keys.values()) == 1, [key for key, n in keys.items() if n > 1][:5]
    if args.sample is not None:
        show(args.sample, Path(args.pages), importer, files)
        return
    sidecars = importer.sidecars(files)
    summary = counts(importer, files, sidecars)
    if args.install:
        from etymology_assignments import with_later_rows

        outputs = {f"data/other/forms/{stem}.csv": text(FIELDS, rows, header=False) for stem, rows in files.items()}
        outputs[str((HERE / "audit.csv.gz").relative_to(ROOT))] = gzip.compress(text(AUDIT_FIELDS, importer.audit(files)), mtime=0)
        for name, data in outputs.items():
            (ROOT / name).write_bytes(data)
        for stem, rows in sidecars.items():
            path = ROOT / f"data/other/forms/etymologies/{stem}.csv"
            if not rows and not path.exists():
                continue
            linked = permanent_ids(stem, files[stem], {row["Entry_Key"] for row in files[stem] if row["Parameter_ID"]
                                                       or row["Variant_Of_Key"] or row["Borrowed_From_Key"]})
            path.write_bytes(text(LINK_FIELDS, with_later_rows(rows, path, linked.values()) if path.exists() else rows))
        contents = hashlib.sha256()
        for _, page in book.pages(Path(args.pages)):
            contents.update(page)
        manifest = {
            "source": "S. G. Tulpule and Anne Feldhaus, A Dictionary of Old Marathi (1999), digital edition of DSAL",
            "sha256 of the 807 pages, joined in their order": contents.hexdigest(),
            "sha256 of the tables": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in TABLES},
            "sha256 of the output": {name: hashlib.sha256(data).hexdigest() for name, data in outputs.items()},
            "counts": summary,
        }
        (HERE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
