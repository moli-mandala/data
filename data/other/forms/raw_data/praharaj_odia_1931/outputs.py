"""Write what the import produces: the installed tables, the origins and citations, the audit, the review sample and the manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from collections import Counter
from collections.abc import Iterable
from multiprocessing import Pool
from pathlib import Path

import extract
import refs
import signs
from book import Article
from origins import SAME, roman
from rows import BIBKEY, Row, Rows

LINK_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
ORIGIN_FIELDS = ["Entry_Key", "Mark", "Claim", "Relation", "Language", "Etymon", "Native", "Meaning"]
CITATION_FIELDS = ["Entry_Key", "Siglum", "Locator"]
SAMPLE_FIELDS = ["Unit_ID", "Printed_Page", "Raw_Text", "Rows", "Origins", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = "Praharaj, Gopal Chandra. 1931-1940. Purnnachandra Ordia Bhashakosha. 7 volumes. Cuttack: Utkal Sahitya Press."
SITE = "https://dsal.uchicago.edu/dictionaries/praharaj/"
SCANS = "https://archive.org/details/Purnachandra.Odia.Bhashakosha.Complete"
REVIEWS = [                                                        # rounds of the review, the last one in sample-review.csv
    {"seed": "praharaj-odia-r1", "entries": "1-20", "material_errors": 1, "note": "a reference (See) was read as an English meaning; the rule was repaired for all such entries"},
    {"seed": "praharaj-odia-r1", "entries": "21-40", "material_errors": 0,
     "note": "one source word was missing, because the digital text lacks its opening bracket; 55 more such notes were found and are read now"},
    {"seed": "praharaj-odia-r1", "entries": "41-60", "material_errors": 0, "note": ""},
    {"seed": "praharaj-odia-r2", "entries": "1-21", "material_errors": 1,
     "note": "the sign that opens an example (ଉ—) was read as the name of the language Urdu; 66 words had that label and have lost it"},
    {"seed": "praharaj-odia-r2", "entries": "22-41", "material_errors": 0,
     "note": "beside one entry, two senses had run together, because the second number lacks its stroke; 24 such words are divided now"},
]


def write_rows(path: Path, fields: list[str], rows: Iterable[Iterable]) -> None:
    """A table; packed, without a date inside, if its name ends in .gz."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    if fields:
        writer.writerow(fields)
    writer.writerows(rows)
    write_text(path, text.getvalue())


def write_text(path: Path, text: str) -> None:
    if path.suffix != ".gz":
        path.write_text(text, encoding="utf-8", newline="")
        return
    with path.open("wb") as file, gzip.GzipFile("", "wb", 9, file, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- loans from words that have no number in Turner

def permanent_ids(rows: list[Row], wanted: set[str], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give.

    A build derives a new ID from the Entry_Key and the row's place in the file, but only for a row without a
    ``Parameter_ID`` or with a plain number there.
    """
    from assign_form_ids import fingerprint, mint_id

    with (repository / "data/form-identities.csv").open(encoding="utf-8", newline="") as lines:
        known = {row["Source_Key"]: row["Form_ID"] for row in csv.DictReader(lines) if row["Source_Key"] in wanted and row["Status"] == "active"}
    for index, row in enumerate(rows):
        if row.key in wanted and row.key not in known:
            assert not row.parameter, row.key
            known[row.key] = mint_id(fingerprint({}, row.key), f"{stem}-{index}", set())
    return known


BASIS = {"turner": "CDIAL derives the word from {}", "named": "the dictionary derives the word from {}",
         "sound": "a loan from {} by its sounds and meaning", "read": "a loan from {} by its sounds and meaning"}


def sidecar(rows: Rows, stem: str, repository: Path) -> list[list[str]]:
    """The etymology sidecar: the forms table can name an entry of Turner's, but not a word inside one."""
    ids = permanent_ids(rows.rows, {key for key, link in rows.linked.items() if link.inside}, stem, repository)
    source = {row.key: row.source for row in rows.rows if row.key in ids}
    out = []
    for key, link in rows.linked.items():
        if link.inside:
            by = [f"CDIAL[{link.number}]"] if link.number else []
            by += [source[key]] if link.how != "turner" else []
            out.append([ids[key], link.etymon, link.kind, "1", "accepted", ";".join(by), BASIS[link.how].format(f"{link.lender} {link.form}".strip()), ""])
    return out


def with_later_links(own: list[list[str]], rows: Rows, path: Path, stem: str, repository: Path) -> list[list[str]]:
    """The links made here, then those that the file has got since for words that this import leaves without one."""
    from etymology_assignments import with_later_rows

    ours = re.compile("|".join(re.escape(text).replace(r"\{\}", ".+") for text in set(BASIS.values())))          # of an earlier run, too
    kept = with_later_rows([dict(zip(LINK_FIELDS, line)) for line in own], path)[len(own):]
    later = [row for row in kept if not ours.fullmatch(row["Notes"])]
    free = {row.key for row in rows.rows if not (row.parameter or row.borrowed_from or row.variant_of)} if later else set()
    if lost := sorted({row["Form_ID"] for row in later} - set(permanent_ids(rows.rows, free, stem, repository).values())):
        raise SystemExit(f"{path.name}: the links of {len(lost)} IDs, such as {lost[0]}, fit no word that this import leaves without a link. "
                         "Take them out by hand")
    return own + [[row[name] for name in LINK_FIELDS] for row in later]


# ---------------------------------------------------------------- what the book says of a word: origins and cited works

def origins(rows: Rows) -> list[list]:
    """Every word that the book names in an origin, one a line; the parts of a compound share the number of their claim."""
    out = []
    for key, word in rows.words:
        for number, claim in enumerate(word.found.claims, 1):
            for named in claim.words:
                same = named.form == SAME
                out.append([key, word.origin, number, claim.relation, named.language, "id." if same else ("√" if named.root else "") + roman(named),
                            "" if same else named.form, named.meaning])
    return out


def cited(job: tuple[str, list[str]]) -> tuple[str, dict[str, list[str]]]:
    key, quotes = job
    found: dict[str, list[str]] = {}
    for quote in quotes:
        for sign, locator in signs.cite(quote):
            places = found.setdefault(sign, [])
            if locator and locator not in places:
                places.append(locator)
    return key, found


def citations(rows: Rows) -> list[list[str]]:
    """The works that the quotations of a word come from."""
    jobs = [(key, quotes) for key, word in rows.words if (quotes := [q for b in word.blocks for q in b.quotes if q.strip()] + word.found.quotes)]
    with Pool() as pool:
        return [[key, sign, "; ".join(places)] for key, found in pool.imap(cited, jobs, chunksize=200) for sign, places in found.items()]


# ---------------------------------------------------------------- the record of every entry

def record(article: Article, rows: Rows) -> dict:
    """What was read in an entry and what became of it; DSAL's own text stays with DSAL."""
    entry = article.entry
    out = {
        "entry": article.key, "page": article.printed, "typed": entry.printed.strip(), "roman": entry.roman.strip(),
        "repeats": article.main.key if article.main else "",
        "repairs": [[row["field"], row["typed"], row["meant"]] for row in article.repairs],
        "words": [] if article.main else [{name: value for name, value in {
            "mark": word.origin, "classes": word.classes, "brackets": [b for block in word.blocks for b in [*block.brackets, *(x for s in block.senses for x in s.brackets)]],
            "meaning_from": [rows.key(other) for other in word.seen], "leads_nowhere": word.missing, "edited": word.edited,
        }.items() if value} for word in article.words],
        "rows": rows.made.get(article.number, []),
    }
    return {name: value for name, value in out.items() if value}


def audit(rows: Rows) -> str:
    return "".join(json.dumps(record(article, rows), ensure_ascii=False) + "\n" for article in rows.book.articles)


# ---------------------------------------------------------------- the review sample, counts and the manifest

def drawn(rows: Rows, seed: str, numbers: str) -> list[Article]:
    """The entries with these ``numbers`` ("21-40") in the order of a hash of the seed."""
    first, last = map(int, numbers.split("-"))
    return sorted(rows.book.articles, key=lambda a: hashlib.sha256(f"{seed}:{a.key}".encode()).hexdigest())[first - 1:last]


def sample(rows: Rows, articles: list[Article], archive: Path, verdicts: dict[str, dict[str, str]]) -> list[list[str]]:
    """What DSAL's page says in an entry, the rows and origins made of it, and the reviewer's verdict."""
    wanted = {article.page for article in articles}
    pages = {page: extract.entries(html) for page, html in extract.pages(archive) if page in wanted}
    made = {row.key: row for row in rows.rows}
    named: dict[str, list[str]] = {}
    for line in origins(rows):
        named.setdefault(line[0], []).append(" ".join(str(part) for part in line[3:6] if part))
    out = []
    for article in articles:
        keys = rows.made.get(article.number, [])
        text = re.sub(r"<[^<>]*>", "", pages[article.page][article.nth - 1])
        verdict = verdicts.get(article.key, {})
        out.append([article.key, article.printed, re.sub(r"\s+", " ", text).strip(),
                    "\n".join(" | ".join(cell for cell in made[key].cells() if cell) for key in keys),
                    "\n".join(origin for key in keys for origin in named.get(key, [])),
                    verdict.get("Material_Error", ""), verdict.get("Review_Note", "")])
    return out


def statistics(rows: Rows) -> dict:
    def link(row: Row) -> str:
        if row.variant_of:
            return "a spelling or form of another row"
        if row.key in rows.linked and rows.linked[row.key].inside:
            return "linked in the etymology sidecar"
        if row.borrowed_from:
            return "borrowed from a word of CDIAL"
        if row.parameter:
            return "inherited from an entry of CDIAL"
        return "derived from another word of the book" if row.parents else "no link"

    articles = rows.book.articles
    words = [word for _, word in rows.words]
    return {
        "entries": len(articles), "entries_that_repeat_one": sum(a.main is not None for a in articles), "words": len(words),
        "rows": len(rows.rows), "row_kinds": dict(rows.kinds.most_common()), "row_links": dict(Counter(map(link, rows.rows)).most_common()),
        "marks": dict(Counter(word.origin or "none" for word in words).most_common()),
        "without_gloss": sum(not row.gloss for row in rows.rows),
        "repairs": dict(Counter(row["field"] for a in articles for row in a.repairs).most_common()),
    }


def manifest(root: Path, files: dict[str, Path], counts: dict, drawn: list[list[str]]) -> dict:
    return {
        "source_id": BIBKEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago", "url": SITE, "pages": extract.PAGES,
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/praharaj_query.py?page=<n>", "copied": "2026-12-31",
            "archive": "pages.tar.xz", "archive_sha256": extract.ARCHIVE_SHA256, "redistributed": False,
            "permission": "used with permission via the SARVA project",
        },
        "print": {"checked_against": "the first edition in seven volumes, 1931-1940", "scan": SCANS},
        "scope": {
            "included": "all 148,261 entries of the digital edition",
            "excluded": ["the synonyms from Bengali, Hindi and other languages", "the definitions and remarks in Odia, unless an entry has no English meaning",
                         "the quotations (the works that they name are in citations.csv.gz)", "the front matter and lists of abbreviations"],
        },
        "outputs": {name: str(path.relative_to(root)) for name, path in files.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "entries": REVIEWS[-1]["entries"], "size": len(drawn), "unit_ids": [row[0] for row in drawn],
            "material_errors": sum(row[5] == "yes" for row in drawn), "unreviewed": sum(not row[5] for row in drawn),
        },
    }
