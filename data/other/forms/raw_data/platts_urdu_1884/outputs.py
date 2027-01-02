"""Write what the import produces: the installed tables, the record of every article, the review sample, the manifest."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from entries import Entry
from match import Cdial
from link import CLAUDE
from rows import CDIAL, FIELDS, KEY, STEMS, Row, Rows, credit, installed, locator

HERE = Path(__file__).resolve().parent
OWN_SET = re.compile(r"j\d+")                                       # one of Jambu's own cognate sets
LINK_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
SAMPLE_FIELDS = ["Unit_ID", "Printed_Page", "Raw_Text", "Rows", "Texts", "Link", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = ("Platts, John T. 1884. A Dictionary of Urdū, Classical Hindī, and English. London: W. H. Allen & Co.")
SCAN = "https://archive.org/details/platts-a-dictionary-of-urdu-classical-hindi-and-english-1884"
REVIEWS = [                                                         # rounds of the review, the last one in sample-review.csv
    {"seed": "platts-urdu-r1", "size": 40, "compared_with": "the digital text", "material_errors": 2, "classes": [
        "compounds in an article of several braced headwords hung on the first of them: hung on the one they contain (about 375)",
        "forms of the headword itself had the tag of a compound (406)"]},
    {"seed": "platts-urdu-r2", "size": 40, "compared_with": "the digital text", "material_errors": 2, "classes": [
        "short meanings of articles that begin with a reference to another word: they give the first meanings of that word (164)"]},
    {"seed": "platts-urdu-r3", "size": 40, "compared_with": "the digital text and the page images", "material_errors": 1, "classes": [
        "Persian and Arabic headwords with a short -i- where the Arabic script has the long vowel (8)",
        "typing errors of the digital text that are English words themselves, such as 'pat a lock' for 'put' (about 190 errors in all)",
        "Hindi words that Turner names in his text only, not in the project's table of his words (106 links by hand)",
        "words that Platts explains through another headword without an origin in brackets: hung on that word (370)"]},
    {"seed": "platts-urdu-r4", "size": 40, "compared_with": "the digital text and the page images", "material_errors": 0, "classes": [
        "Hindi words whose entry in Turner has the meaning in other words, so that the test of the meaning refused it (7 links by hand)",
        "English words torn in two at a line end of the book: 'With out helpers' (19)"]},
    {"seed": "platts-urdu-r5", "size": 40, "compared_with": "the digital text", "material_errors": 0, "classes": [
        "Arabic plurals, comparatives and other forms whose base stands in Urdu script only: hung on that word (72)"]},
]


def write_csv(path: Path, fields, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_source(path: Path, rows: list[dict]) -> None:
    """A file of rows; the 16th column, who made a link, stands only in the rows that name somebody."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        for row in rows:
            cells = [row[name] for name in FIELDS]
            writer.writerow(cells if cells[-1] else cells[:-1])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def by_file(rows: Rows) -> dict[str, list[Row]]:
    out: dict[str, list[Row]] = {stem: [] for stem in STEMS.values()}
    for row in rows.rows:
        out[row.stem].append(row)
    return out


# ---------------------------------------------------------------- links that the forms table cannot express

def in_sidecar(row: Row) -> bool:
    return bool(row.links) and not (row.values["Parameter_ID"] or row.values["Borrowed_From_Key"])


def permanent_ids(rows: list[Row], wanted: set[str], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID of the rows whose keys are ``wanted``: the registered ID, or for a row that no build has seen
    yet the one that a build will give it.

    A build derives a new ID from the Entry_Key and the row's place in the file, but only for a row without a
    ``Parameter_ID`` or with a plain number there.
    """
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in Cdial._read(repository / "data/form-identities.csv")
             if row["Source_Key"] in wanted and row["Status"] == "active"}
    for index, row in enumerate(rows):
        if row.key in wanted and row.key not in known:
            known[row.key] = mint_id(fingerprint({}, row.key), f"{stem}-{index}", set())
    return known


def note_on(row: Row, rank: int, lender: tuple[str, str] | None) -> str:
    """What a link of the sidecar says of itself where ``link_notes.csv`` has nothing on it."""
    said = row.why.partition("read by hand: ")[2]
    if CLAUDE in row.by:
        return said
    if lender:
        return f"CDIAL derives the word from {' '.join(lender)}" if row.by else f"Platts marks the word as {lender[0]}"
    if said.startswith("CDIAL: "):
        return said
    if rank > 1:
        return "CDIAL lists the word under this entry too" if row.by else "a headword of the same form and a similar meaning"
    return ""


def own_sets(repository: Path) -> set[str]:
    """The numbers of Jambu's own cognate sets, which are in the tables only after the next rebuild."""
    return {row["ID"] for path in (repository / "data/cognate-sets").glob("*.csv") for row in Cdial._read(path) if "ID" in row}


def links(rows: Rows, repository: Path) -> dict[str, list[dict]]:
    """The etymology sidecar of each file: numbered sections of CDIAL, Jambu's own sets, words of other languages, second parents."""
    linked = [row for row in rows.rows if in_sidecar(row)]
    parents = {parent for row in linked for parent, _kind in row.links if not CDIAL.fullmatch(parent)}
    sets = {parent for parent in parents if OWN_SET.fullmatch(parent)}
    parents -= sets
    names = {row["ID"]: row["Name"] for row in Cdial._read(repository / "cldf/languages.csv")}
    lender = {row["ID"]: (names[row["Language_ID"]], row["Original"] or row["Form"])
              for row in Cdial._read(repository / "cldf/forms.csv") if row["ID"] in parents}
    if missing := parents - set(lender) | sets - own_sets(repository):
        raise ValueError(f"parents that Jambu does not have: {sorted(missing)[:5]}")
    above = {edge["Child_ID"]: edge["Parent_ID"] for edge in Cdial._read(repository / "cldf/edges.csv") if edge["Rank"] == "1"}

    def number(parent: str) -> str:
        while not CDIAL.fullmatch(parent):
            parent = above[parent]
        return parent.split("-")[0]

    decided = {(line["Entry_Key"], line["Etymon_ID"]): line for line in table("link_notes.csv")}
    out = {}
    for stem, mine in by_file(rows).items():
        ids = permanent_ids(mine, {row.key for row in mine if in_sidecar(row)}, stem, repository)
        out[stem] = []
        for row in mine:
            if not in_sidecar(row):
                continue
            for rank, (parent, kind) in enumerate(row.links, 1):
                if line := decided.pop((row.key, parent), None):
                    source, note, status = line["Source"], line["Notes"], line["Status"]
                else:
                    source = credit(row.by, number(parent) if "CDIAL" in row.by else parent, row.entry) or locator(row.entry)
                    note, status = note_on(row, rank, lender.get(parent)), "accepted"
                out[stem].append(dict(zip(LINK_FIELDS, (ids[row.key], parent, kind, rank, status, source, note, ""))))
    if decided:
        raise ValueError(f"link_notes.csv: no such links: {sorted(decided)}")
    return out


def with_later_links(own: list[dict], sidecar: Path, rows: list[Row], stem: str, repository: Path) -> list[dict]:
    """A sidecar with the links that somebody has added to it since for words that the import links to nothing."""
    from etymology_assignments import with_later_rows

    linked = {row.key for row in rows if any(row.values[name] for name in ("Parameter_ID", "Borrowed_From_Key", "Variant_Of_Key"))}
    return with_later_rows(own, sidecar, permanent_ids(rows, linked, stem, repository).values())


# ---------------------------------------------------------------- the record of every article

def relation(row: Row) -> str:
    values = row.values
    if values["Parameter_ID"]:
        return "under a CDIAL entry"
    if values["Borrowed_From_Key"]:
        return "borrowed from a CDIAL headword"
    if row.links:
        return "linked in the etymology sidecar"
    if values["Variant_Of_Key"]:
        return "variant of another word"
    parts = len([key for key in values["Derivation_Parent_Keys"].split("|") if key])
    return ("no link", "formed from another word", "compound of other words")[min(parts, 2)]


def printed_page(entry: Entry) -> str:
    return re.search(r"pp?\. ([\d–]+)", locator(entry)).group(1)


def repairs(entry: Entry) -> list[str]:
    record = entry.record
    return ([f"{fix.get('Find') or fix.get('DSAL')} → {fix['Replace'] if 'Replace' in fix else fix['Corrected']}" for fix in record.fixes]
            + [f"{fix['Field']}: {fix['DSAL']} → {fix['Corrected']}" for fix in record.changes])


def link_record(rows: Rows, entry: Entry) -> dict:
    """What link.py found, whether or not the row uses it: a variant hangs on its main word instead.

    Without a ``parent``, ``rule`` says why there is none, and ``rejected`` what was found with another meaning.
    """
    link = rows.links.get(entry)
    if link is None or not link.rule:
        return {}
    out = {"parent": link.parent, "kind": link.kind, "rule": link.rule, "by": link.by if link else "", "others": link.others,
           "lender": link.lender, "rejected": link.rejected}
    return {name: value for name, value in out.items() if value}


def record(rows: Rows, entry: Entry, made: list[Row]) -> dict:
    article = entry.record
    out = {
        "entry": article.label, "printed_page": printed_page(entry), "letters": article.letters,
        "headword": [word.form for word in entry.spellings], "status": relation(made[0]), "rows": [row.key for row in made],
        "repairs": repairs(entry), "braced_with": entry.lead.key if entry.lead not in (None, entry) else "",
        "reference": entry.reference, "could_be": [other.key for other in entry.candidates], "link": link_record(rows, entry),
        "in_the_article_only": [new.form for new in entry.compounds if not installed(new) and not new.merged_into],
        "printed_twice": {new.form: new.merged_into.key for new in entry.compounds if new.merged_into},
    }
    return {name: value for name, value in out.items() if value not in ("", [], {})}


def rows_of(rows: Rows) -> dict[Entry, list[Row]]:
    """The rows made from each article; the headword's comes first."""
    home = {new: entry for entry in rows.dictionary.entries for new in (entry, *entry.compounds)}
    out: dict[Entry, list[Row]] = defaultdict(list)
    for row in rows.rows:
        out[home[row.entry]].append(row)
    return out


def write_audit(path: Path, rows: Rows) -> None:
    made = rows_of(rows)
    text = "".join(json.dumps(record(rows, entry, made[entry]), ensure_ascii=False) + "\n" for entry in rows.dictionary.entries)
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 0, handle, mtime=0) as packed:      # not compressed: Git does that
        packed.write(text.encode("utf-8"))


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int) -> list[dict]:
    """Articles in the order of a hash of the seed: their raw text, what was made of them and the reviewer's verdict."""
    drawn = sorted(rows.dictionary.entries, key=lambda e: hashlib.sha256(f"{seed}:{e.key}".encode()).hexdigest())[:size]
    made, texts = rows_of(rows), defaultdict(list)
    for text in rows.texts:
        texts[text["Entry_Key"]].append(text["Content"])
    out = []
    for entry in drawn:
        shown = [{name: value for name, value in row.values.items() if value and name not in ("Language_ID", "Source")} for row in made[entry]]
        unit = entry.record.label
        out.append({
            "Unit_ID": unit, "Printed_Page": printed_page(entry), "Raw_Text": re.sub(r"\s+", " ", entry.record.raw).strip(),
            "Rows": json.dumps(shown, ensure_ascii=False), "Texts": "\n".join(texts[entry.key]),
            "Link": json.dumps(link_record(rows, entry), ensure_ascii=False),
            **{name: verdicts.get(unit, {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def statistics(rows: Rows, sidecars: dict[str, list[dict]]) -> dict:
    entries, made = rows.dictionary.entries, rows_of(rows)
    compounds = [new for entry in entries for new in entry.compounds]

    def kind(row: Row) -> str:
        words = "compound" if row.entry.sub else "headword"
        return words if row.key == row.entry.key else f"other spelling of a {words}"

    def ordered(counter: Counter) -> dict[str, int]:
        return dict(counter.most_common())

    return {
        "articles": len(entries), "article_status": ordered(Counter(relation(made[entry][0]) for entry in entries)),
        "compounds": ordered(Counter("printed twice, one row" if new.merged_into else "with a row" if installed(new) else
                                     "without a word class: in the article only" for new in compounds)),
        "rows": len(rows.rows), "rows_by_file": {stem: len(mine) for stem, mine in by_file(rows).items()},
        "rows_by_kind": ordered(Counter(map(kind, rows.rows))), "row_links": ordered(Counter(map(relation, rows.rows))),
        "sidecar_links": {stem: len(lines) for stem, lines in sidecars.items()},
        "entry_texts": ordered(Counter(text["Kind"] for text in rows.texts)),
        "without_gloss": sum(not row.values["Gloss"] for row in rows.rows),
        "repairs": {"passages": len(table("corrections.csv")), "typing errors in the English": len(table("word_corrections.csv")),
                    "headwords": ordered(Counter(fix["Field"] for fix in table("headword_corrections.csv"))),
                    "language letters": len(table("letter_corrections.csv"))},
        "decided_by_reading": {
            "links": len(table("links_by_hand.csv")), "meanings": len(table("meanings_by_hand.csv")),
            "which of several words of one spelling is meant": len(table("homonyms_by_hand.csv")),
            "one word or two synonyms": len(table("same_word_by_hand.csv")),
            "which word a word is formed from": len(table("sources_by_hand.csv")),
            "which word a word is formed from, by its form alone": len(table("sources_by_form.csv"))},
    }


def manifest(repository: Path, outputs: dict[str, Path], counts: dict, drawn: list[dict]) -> dict:
    pages = table("pages.csv")
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/platts/", "pages": len(pages),
            "articles": sum(int(page["Entries"]) for page in pages),
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/platts_query.py?page=<n>",
            "copied": "2026-12-31", "page_checksums": "pages.csv", "articles_as_copied": "articles.jsonl.xz",
            "articles_sha256": digest(HERE / "articles.jsonl.xz"),
            "permission": "used with permission via the SARVA project",
        },
        "print": {"checked_against": "the edition of 1884", "scan": SCAN},
        "scope": {
            "included": "all 1,254 pages of the dictionary: every headword with its other spellings, and every compound or phrase that "
                        "the book gives a word class",
            "excluded": ["preface and lists of abbreviations",
                         "phrases without a word class: they stay in the text of their article",
                         "a compound printed under two headwords, or that is a headword too, has one row"],
        },
        "links_made_with": {name: digest(repository / "cldf" / name) for name in ("forms.csv", "edges.csv")},
        "outputs": {name: str(path.relative_to(repository)) for name, path in outputs.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn),
            "unreviewed": sum(not row["Material_Error"] for row in drawn),
        },
    }
