"""Write what the import produces: the installed tables, the audit, the review sample and the manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from book import Word
from links import DRAVIDIAN, SET
from rows import Rows

SAMPLE_FIELDS = ["Unit_ID", "Printed_Page", "Text", "Rows", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = ("Gundert, Hermann. 1872. A Malayalam and English Dictionary. Mangalore: C. Stolz; London: Trübner & Co.; "
                "Basel: Missionshaus.")
ARCHIVE_SHA256 = "2f510e79f2d9df7d24e3a14f8373ddc9240bacb178494f7c5b6818d9dd97912d"
PAGES = 1082
REVIEWS: list[dict] = [                                             # rounds of the review, the last one in sample-review.csv
    {"seed": "gundert-malayalam-r1", "size": 40, "material_errors": 4, "classes": [
        "an example behind 'part. pass.' read as the headword (939.6 vāsitam)",
        "a word that the book only refers to another one had no meaning (902.4 vaṭuvan)",
        "meanings behind an example or a dash were missing (572.2 nīṟal, 452.4 tiṇma)"]},
    {"seed": "gundert-malayalam-r2", "size": 40, "material_errors": 1, "classes": [
        "Turner has the word under another spelling (947.2 viḍālam, his biḍāla)"]},
    {"seed": "gundert-malayalam-r3", "size": 40, "material_errors": 6, "classes": [
        "a meaning cut off or too long, because an English word was read as a label or a label as English (862.1 mēlēṭam, 349.20 "
        "carvvaṇam, 700.2 peruku)",
        "a meaning behind an example was missing (683.2 pulimukham)",
        "base words that are only spelled alike (424.3 taṇṭēlan, 487.1 tēviyān)"]},
    {"seed": "gundert-malayalam-r4", "size": 40, "material_errors": 3, "classes": [
        "senses given only as '= X' or behind a label were missing (62.8 avi, 544.1 nāyuṇṇi, 283.2 kūṭṭaṅkūṭuka)"]},
    {"seed": "gundert-malayalam-r5", "size": 40, "material_errors": 5, "classes": [
        "words printed short, with a replaced part or behind a grammar label, had no row or a wrong base (979.2 vēṭṭakkariyan, 1075.2 "
        "svāmini, 287.1 kūṟṟāyma)",
        "a base word that is only spelled alike (616.2 parakkaḻi)",
        "the meaning of the causative use was missing (338.14 ghrāṇikka)"]},
    {"seed": "gundert-malayalam-r6", "size": 40, "material_errors": 2, "classes": [
        "a meaning behind an example was missing (556.1 nirākarikka)",
        "one of two origins was missing (20.11 ati)"]},
    {"seed": "gundert-malayalam-r7", "size": 40, "material_errors": 2, "classes": [
        "a meaning behind an example was missing (276.2 kulaṅkūṭuka)",
        "one of two origins was missing (348.15 caraṇam)"]},
    {"seed": "gundert-malayalam-r8", "size": 40, "material_errors": 4, "classes": [
        "a region sign that is a word of the sentence cut off the meaning (432.3 taraṇan)",
        "a reference printed short was written out wrongly (354.10 cātikka)",
        "meanings behind an example were missing (993.1 vēnal, 125.1 uṭekka)"]},
    {"seed": "gundert-malayalam-r9", "size": 40, "material_errors": 2, "classes": [
        "a base word that is only spelled alike (925.3 vaḻalatvam)",
        "the meaning of a compound given to its second part (308.11 koṟumpu)"]},
    {"seed": "gundert-malayalam-r10", "size": 40, "material_errors": 3, "classes": [
        "a wrong correction of the English (86.12 āravāram)",
        "a word of another language read as a second spelling (288.15 kūḷam)",
        "a form that the book does not print (544.1 nīrnāyi)"]},
    {"seed": "gundert-malayalam-r11", "size": 40, "material_errors": 1, "classes": [
        "the use as an auxiliary verb was missing (163.4 eḻuka)"]},
    {"seed": "gundert-malayalam-r12", "size": 40, "material_errors": 5, "classes": [
        "typing errors of DSAL (547.3 nāḷkkunāḷ, 223.12 kaśukuśu)",
        "base words that are only spelled alike, or were missing (755.1 brahmiṣṭhan, 317.11 kōyamuttūr, 213.13 cevikāṣṭham)"]},
    {"seed": "gundert-malayalam-r13", "size": 40, "material_errors": 2, "classes": [
        "a meaning behind an example was missing (759.1 bharikka)",
        "one of two origins was missing (782.4 mattu)"]},
    {"seed": "gundert-malayalam-r14", "size": 40, "material_errors": 0, "classes": []},
    {"seed": "gundert-malayalam-r15", "size": 40, "material_errors": 1, "classes": [
        "two of three origins were missing (824.12 mukku)"]},
    {"seed": "gundert-malayalam-r16", "size": 40, "material_errors": 1, "classes": [
        "a verb whose only meaning is the translation of its example had none (559.1 nirōdhikka)"]},
    {"seed": "gundert-malayalam-r17", "size": 40, "material_errors": 0, "classes": []},
    {"seed": "gundert-malayalam-r18", "size": 40, "material_errors": 1, "classes": [
        "a numbered sense whose number is glued to the sign of a text was missing (81.8 ānayikka)"]},
    {"seed": "gundert-malayalam-r19", "size": 40, "material_errors": 0, "classes": []},
]


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- the record of every article

def status(rows: Rows, word: Word) -> str:
    if word in rows.elsewhere:
        return f"points to {rows.elsewhere[word].key}"
    return "word" if rows.made.get(word) else "no word"


def records(rows: Rows, texts: dict[tuple[int, int], str], repairs: dict[tuple[int, int], list[str]]) -> list[dict]:
    """One record for every article: its text, what was repaired in it, and what became of each of its paragraphs."""
    words = defaultdict(list)
    for word in rows.book.words:
        words[word.page, word.entry].append(word)
    out = []
    for place, text in texts.items():
        parts = []
        for word in words[place]:
            part = {"paragraph": word.key.split(":", 3)[3] if word.key.count(":") > 2 else "0", "printed_page": word.printed, "status": status(rows, word),
                    "rows": rows.made.get(word, []), "remarks": rows.remarks.get(word, [])}
            parts.append({name: value for name, value in part.items() if value not in ("", [])})
        out.append({"article": f"{place[0]}.{place[1]}", "text": text, **({"repairs": repairs[place]} if place in repairs else {}), "paragraphs": parts})
    return out


def write_audit(path: Path, audit: list[dict]) -> None:
    """Packed without compression: git compresses it anyway, and can then store a later version as the difference from this one."""
    text = "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in audit)
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 0, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int) -> list[dict]:
    """Words in the order of a hash of the seed: the paragraph in which each stands, its row and the reviewer's verdict."""
    made = {row["Entry_Key"]: row for row in rows.forms}
    drawn = sorted((word for word in rows.book.words if rows.made.get(word)), key=lambda word: hashlib.sha256(f"{seed}:{word.key}".encode()).hexdigest())
    paragraph = {(word.page, word.entry, word.paragraph): word.par.text for word in rows.book.words if not word.run}
    out = []
    for word in drawn[:size]:
        shown = [{**{name: value for name, value in made[key].items() if value and name != "Language_ID"},
                  **({"Entries": [line.origin for line in found]} if (found := rows.links.entries(key)) else {})} for key in rows.made[word]]
        out.append({"Unit_ID": word.key, "Printed_Page": word.printed, "Text": paragraph[word.page, word.entry, word.paragraph],
                    "Rows": json.dumps(shown, ensure_ascii=False),
                    **{name: verdicts.get(word.key, {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, audit: list[dict], citations: list[dict]) -> dict:
    def kind(row: dict) -> str:
        key = row["Entry_Key"]
        if ":variant:" in key:
            return "another spelling"
        if ":also:" in key:
            return "another word printed beside one"
        if ":run:" in key:
            return "word explained in passing"
        return "word under a main word" if ":sub:" in key else "main word"

    def relation(row: dict) -> str:
        if row["Variant_Of_Key"]:
            return "variant of another row"
        if entries := rows.links.entries(row["Entry_Key"]):
            if rows.links.divided(row["Entry_Key"]):
                return "several or uncertain origins"
            return ("in a set of Indo-Aryan loans" if SET.match(entries[0].origin) else "under a DEDR entry" if DRAVIDIAN.match(entries[0].origin)
                    else "borrowed from an Indo-Aryan entry")
        if row["Borrowed_From_Key"]:
            return "borrowed from a word of another dictionary or a record"
        if row["Derivation_Parent_Keys"]:
            return "compound of other words" if "|" in row["Derivation_Parent_Keys"] else "made from another word"
        return "loan from a word without an entry" if "loanword" in row["Tags"].split() else "no link"

    paragraphs = [part for article in audit for part in article["paragraphs"]]
    return {
        "articles": len(audit), "paragraphs_and_words_in_passing": len(paragraphs),
        "status": dict(Counter(part["status"].split(" to ")[0] for part in paragraphs).most_common()),
        "rows": len(rows.forms), "row_kinds": dict(Counter(map(kind, rows.forms)).most_common()),
        "row_links": dict(Counter(map(relation, rows.forms)).most_common()),
        "loan_words": sum("loanword" in row["Tags"].split() for row in rows.forms),
        "without_gloss": sum(not row["Gloss"] for row in rows.forms),
        "with_a_line_on_the_origin": sum(bool(row["Etymology"]) for row in rows.forms),
        "references_to_texts": len(citations), "words_with_references": len({line["Entry_Key"] for line in citations}),
        "texts_cited": len({line["Siglum"] for line in citations}),
        "repairs": sum(len(article.get("repairs", ())) for article in audit),
    }


def manifest(root: Path, files: dict[str, Path], counts: dict, drawn: list[dict]) -> dict:
    return {
        "source_id": "gundert1872", "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/gundert/", "pages": PAGES,
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/gundert_query.py?page=<n>",
            "copied": "2026-12-31", "archive": "pages.tar.xz", "archive_sha256": ARCHIVE_SHA256, "redistributed": False,
            "permission": "used with permission via the SARVA project",
        },
        "print": {"checked_against": "the first edition of 1872", "scan": "https://archive.org/details/ldpd_8661431_000", "image_of_page_n": "n + 19"},
        "scope": {
            "included": "all 9,291 articles of the dictionary (pp. 1-1082) with the words that they explain in passing",
            "excluded": ["the appendix with additions and corrections (pp. 1083-1116), which DSAL's text lacks",
                         "preface and abbreviations; works.csv has the cited texts from pp. xv-xviii",
                         "paragraphs that explain no word of their own: audit only"],
        },
        "outputs": {name: str(path.relative_to(root)) for name, path in files.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn),
            "unreviewed": sum(not row["Material_Error"] for row in drawn),
        },
    }
