"""Write what the import produces: the installed tables, the record of every article, the review sample, the manifest."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from entries import KEY, Entry
from extract import HERE
from parse import Article
from rows import Row, Rows

SAMPLE_FIELDS = ["Unit_ID", "Printed_Page", "Raw_Text", "Rows", "Texts", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = ("Steingass, Francis Joseph. 1892. A Comprehensive Persian-English Dictionary, Including the Arabic Words and Phrases to Be Met with "
                "in Persian Literature. London.")
SCANS = ["https://archive.org/details/" + name for name in (
    "a-comprehensive-persian-english-dictionary",                                       # 1973, the page images that were read
    "francis-joseph-steingass-a-comprehensive-persian-english-dictionary-including-th",       # 1963
    "EkdF_persian-english-dictionary-f.-steingass",
    "vgss_a-comprehensive-persian-english-dictionary-including-arabic-words-by-f-stei")]
REVIEWS = [                                             # rounds of the review, the last one in sample-review.csv
    {"seed": "steingass-r1", "size": 40, "compared_with": "the digital text and the page images", "material_errors": 1, "classes": [
        "misprints and typing slips that are English words themselves, such as 'month' for 'mouth': every English word was compared with two "
        "more machine-read scans, and 706 passages are corrected"]},
    {"seed": "steingass-r2", "size": 40, "compared_with": "the digital text", "material_errors": 4, "classes": [
        "compounds that led to a like-spelled word of another meaning, such as zard-chūl 'steel' to zard 'strangling': the 11,200 compounds "
        "whose parts have a look-alike were read (520 corrected)",
        "forms with a double hyphen"]},
    {"seed": "steingass-r3", "size": 40, "compared_with": "the digital text", "material_errors": 1, "classes": [
        "compounds whose short or rare part is another spelling of the real word, or a word of its own: all 1,800 of them were read (430 corrected)"]},
    {"seed": "steingass-r4", "size": 40, "compared_with": "the digital text", "material_errors": 0, "classes": []},
]
COMPOUND_REVIEWS = [                                    # compounds drawn at random, the meanings of their parts compared with their own
    {"size": 150, "wrong": 5, "then": "the compounds of the rounds above were read"},
    {"size": 150, "wrong": 2, "then": "only the two were corrected, so about one compound in 75 may still lead to a wrong word"},
]


def write_csv(path: Path, fields, rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------- the record of every article

def unit(article: Article) -> str:
    """Page and number of an article: "949/12"."""
    return f"{article.page}/{article.number}"


def relation(row: Row) -> str:
    values = row.values
    if values["Borrowed_From_Key"]:
        return "borrowed from a word of the dictionary"
    if values["Variant_Of_Key"]:
        return "another form of a word"
    parts = len([key for key in values["Derivation_Parent_Keys"].split("|") if key])
    if parts:
        return "formed from another word" if parts == 1 else "compound of other words"
    return "marked as foreign" if "loanword" in values["Tags"].split() else "no origin given"


def printed_page(rows: Rows, article: Article) -> str:
    return re.search(r"pp?\. ([\d–]+)", rows.locator(rows.d.of_article[article.page, article.number][0])).group(1)


def not_in_the_book(rows: Rows, entry: Entry) -> list[str]:
    """What the remarks on the origin of a word name and the dictionary does not have."""
    return list(dict.fromkeys(" ".join(filter(None, target)) for relation in entry.relations for target in relation.targets
                              if any(target[1:]) and not rows.r.meant(entry, *target[1:])))


def repairs(fixes: list[dict]) -> list[str]:
    return [f"{fix['Find']} → {fix['Replace']}" if "Find" in fix else f"{fix['DSAL']} → {fix['Corrected']}" for fix in fixes]


def record(rows: Rows, article: Article, made: dict[int, list[Row]], fixes: list[dict]) -> dict:
    words = []
    for entry in rows.d.of_article[article.page, article.number]:
        first, *others = made[entry.index]
        word = {"row": first.key.removeprefix(KEY + ":"), "form": entry.form, "status": relation(first), "further_rows": len(others),
                "remarks": entry.origin, "not_in_the_book": not_in_the_book(rows, entry), "phrases": len(entry.word.phrases)}
        words.append({name: value for name, value in word.items() if value})
    out = {"article": unit(article), "printed_page": printed_page(rows, article), "letter": article.letter, "words": words, "repairs": repairs(fixes)}
    return {name: value for name, value in out.items() if value}


def rows_of(rows: Rows) -> dict[int, list[Row]]:
    """The rows made from each word, its first spelling first."""
    out: dict[int, list[Row]] = defaultdict(list)
    for row in rows.rows:
        out[row.entry.index].append(row)
    return out


def write_audit(path: Path, rows: Rows) -> None:
    made = rows_of(rows)
    text = "".join(json.dumps(record(rows, article, made, rows.d.fixes.get((article.page, article.number), [])), ensure_ascii=False) + "\n"
                   for article in rows.d.articles)
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int) -> list[dict]:
    """Articles in the order of a hash of the seed: their raw text, what was made of them and the reviewer's verdict."""
    def order(article: Article) -> str:
        return hashlib.sha256(f"{seed}:{unit(article)}".encode()).hexdigest()

    made, texts = rows_of(rows), defaultdict(list)
    for text in rows.texts:
        texts[text["Entry_Key"]].append(text["Content"])
    out = []
    for article in sorted(rows.d.articles, key=order)[:size]:
        words = rows.d.of_article[article.page, article.number]
        shown = [{name: value for name, value in row.values.items() if value and name not in ("Language_ID", "Source")} for word in words for row in made[word.index]]
        out.append({
            "Unit_ID": unit(article), "Printed_Page": printed_page(rows, article),
            "Raw_Text": re.sub(r"\s+", " ", re.sub("<[^>]*>", "", rows.d.raw[article.page, article.number])).strip(),
            "Rows": json.dumps(shown, ensure_ascii=False), "Texts": "\n".join(text for word in words for text in texts[word.key]),
            **{name: verdicts.get(unit(article), {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows) -> dict:
    def ordered(counter: Counter) -> dict[str, int]:
        return dict(counter.most_common())

    named = {"word": "word", "variant": "other spelling", "alternate": "other word of the same article and meaning", "form": "other form that an article names"}
    kinds = {"head": "headword", "letters": "further word in Persian letters or of the same letters", "homonym": "word of the same spelling and another origin",
             "formed": "word formed from the headword"}
    fixes = table("headword_corrections.csv")
    return {
        "articles": len(rows.d.articles),
        "words": ordered(Counter(kinds[entry.word.kind] for entry in rows.d.entries)),
        "rows": len(rows.rows), "rows_by_kind": ordered(Counter(named[row.kind] for row in rows.rows)),
        "row_links": ordered(Counter(map(relation, rows.rows))),
        "links_worked_out_by_claude": sum(bool(row.values["Link_Source"]) for row in rows.rows),
        "marked_as_foreign": ordered(Counter(tag[5:] for row in rows.rows for tag in row.values["Tags"].split() if tag.startswith("loan:"))),
        "phrases_in_the_article_texts": sum(len(entry.word.phrases) for entry in rows.d.entries),
        "entry_texts": ordered(Counter(text["Kind"] for text in rows.texts)),
        "without_gloss": sum(not row.values["Gloss"] for row in rows.rows),
        "repairs": {"headwords": ordered(Counter(fix["Field"] for fix in fixes)), "passages": len(table("corrections.csv")),
                    "spellings that the book leaves out": len(table("unprinted.csv"))},
        "decided_by_reading": {
            "words that the book runs together in one article": len(table("splits.csv")), "meanings": len(table("glosses.csv")),
            "which word a remark means, or the members of a compound": len(table("relations.csv")),
            "which of several like-spelled words is the usual member of a compound": len(table("members.csv"))},
    }


def manifest(repository: Path, outputs: dict[str, Path], counts: dict, drawn: list[dict]) -> dict:
    pages = table("pages.csv")
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/steingass/", "pages": len(pages),
            "articles": sum(int(page["Entries"]) for page in pages),
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/steingass_query.py?page=<n>",
            "copied": "2027-01-01", "page_checksums": "pages.csv", "articles_as_copied": "articles.jsonl.xz",
            "articles_sha256": digest(HERE / "articles.jsonl.xz"),
            "permission": "used with permission via the SARVA project",
        },
        "print": {"checked_against": "later impressions of the edition of 1892, which have the same pages", "scans": SCANS},
        "scope": {
            "included": "all 1,539 pages of the dictionary: every headword with its other spellings, and every further word inside an article",
            "excluded": ["preface", "phrases of several words: they stay in the text of their article"],
        },
        "outputs": {name: str(path.relative_to(repository)) for name, path in outputs.items()},
        "counts": counts, "seeded_sample_history": REVIEWS, "samples_of_compounds": COMPOUND_REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn),
            "unreviewed": sum(not row["Material_Error"] for row in drawn),
        },
    }
