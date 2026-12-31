"""Write what the import produces: the installed tables, the cited texts, the audit, the review sample and the manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
from bisect import bisect
from collections import Counter
from pathlib import Path

import citations
import extract
from book import Article, table
from link import Link
from rows import KEY, Rows, key, raised

CITATION_FIELDS = ["Entry_Key", "Siglum", "Locator"]
SAMPLE_FIELDS = ["Unit_ID", "Printed_Page", "Raw_Text", "Rows", "Texts", "Link", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = ("University of Madras. 1924-1936. Tamil Lexicon. Six volumes, with a Supplement (1938-1939). Madras: "
                "University of Madras.")
PARTS = [  # volume and part, its first page, and the number of words that the preface counts in it (vol. 6, p. xiii)
    ("I.1", 1, 7511), ("I.2", 267, 6318), ("I.3", 507, 3186), ("II.1", 633, 4312), ("II.2", 793, 4419), ("II.3", 953, 4067),
    ("II.4", 1113, 2448), ("III.1", 1209, 1769), ("III.2", 1273, 4571), ("III.3", 1433, 4381), ("III.4", 1593, 4136), ("III.5", 1753, 4816),
    ("IV.1", 1935, 4157), ("IV.2", 2097, 4247), ("IV.3", 2257, 4097), ("IV.4", 2417, 4054), ("V.1", 2577, 4394), ("V.2", 2739, 4268),
    ("V.3", 2897, 4019), ("V.4", 3057, 4359), ("VI.1", 3217, 4165), ("VI.2", 3377, 4050), ("VI.3", 3537, 4119), ("VI.4", 3697, 4112),
    ("VI.5", 3857, 2430), ("Supplement 1", 3929, 4897), ("Supplement 2", 4089, 5150), ("Supplement 3", 4249, 3310),
]
SCANS = {
    "I.1": "tdl.25899-tamil-lexicon-vol-1-part-1", "II": "tdl.25896-tamil-lexicon-vol-2-part-1", "III.2": "rbanms.3867.tamillexiconvoli0000unse",
    "IV": "tdl.25897-tamil-lexicon-vol-4-part-1", "VI.1": "tdl.43991-tamil-lexicon-vol-vi-part-i", "VI.2": "tdl.43994-tamil-lexicon-vol-vi-part-ii",
    "VI.3": "tdl.43995-tamil-lexicon-vol-vi-part-iii", "VI.4": "tdl.43996-tamil-lexicon-vol-vi-part-iv", "VI.5": "tdl.43997-tamil-lexicon-vol-vi",
    "Supplement": "tamil-lexicon",
}
# the tables of the repository that the links are made with
LINKED = ("data/dedr/dedr_new.csv", "data/cdial/params.csv", "cldf/forms.csv", "cldf/edges.csv", "cldf/merges.csv")
REVIEWS = [  # rounds of the review, the last one in sample-review.csv
    {"seed": "tamil-lexicon-r1", "size": 40, "material_errors": 0, "classes": []},
    {"seed": "tamil-lexicon-r2", "size": 60, "material_errors": 3,
     "classes": ["mistyped Tamil word inside an English meaning", "loan linked to a doubtful Sanskrit headword"]},
    {"seed": "tamil-lexicon-r3", "size": 20, "material_errors": 1,
     "classes": ["compound linked to the wrong one of two words from like Sanskrit words"]},
    {"seed": "tamil-lexicon-r4", "size": 20, "material_errors": 0, "classes": []},
]


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    writer = csv.DictWriter(text, fields, lineterminator="\n")
    if header:
        writer.writeheader()
    writer.writerows(rows)
    write(path, text.getvalue())


def write(path: Path, text: str) -> None:
    """Plain or, for a name in .gz, packed without a date, so that the same text gives the same file."""
    if path.suffix != ".gz":
        path.write_text(text, encoding="utf-8", newline="")
        return
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- the texts cited for a word

def cited_texts(rows: Rows) -> list[dict[str, str]]:
    """One line for every text that an installed article cites, with the first place given for it."""
    return [dict(zip(CITATION_FIELDS, (key(a), sign, place))) for a in rows.book.articles if a.place not in rows.status
            for sign, place in citations.cited(a.text)]


# ---------------------------------------------------------------- the record of every article

def shown(link: Link) -> dict:
    out = {
        "dedr": link.number, "variant_of": link.variant and key(link.variant), "parents": [key(x) for x in link.parents],
        "cdial": link.borrowed, "donor": link.donor, "rule": link.rule,
    }
    return {name: value for name, value in out.items() if value}


def record(a: Article, rows: Rows) -> dict:
    """What was made of an article. Its text stays out, since DSAL's edition may not be passed on in another form."""
    link, own, senses = rows.links[a.place], rows.senses.own[a.place], rows.senses.full(a)
    out = {
        "key": key(a), "printed_page": f"{'Supplement ' if a.supplement else ''}{a.printed_page}",
        "word": f"{a.head.roman}{'-' if a.verb else ''}{raised(a.head.number)}",
        "status": f"left out: {rows.status[a.place]}" if a.place in rows.status else "installed",
        "origin": a.sections[0].head.origin, "link": shown(link), "left_open": link.left,
        "meanings_from": list(dict.fromkeys(key(s.source) for s in senses if s.source)),
        "references_unresolved": own.unclear, "authorities": sorted(set(own.authorities)), "repairs": a.repairs,
        "worded_by_hand": sorted(rows.editorial.get(a.place, ())),
    }
    return {name: value for name, value in out.items() if value not in ("", [], {}, None)}


def audit(rows: Rows) -> str:
    return "".join(json.dumps(record(a, rows), ensure_ascii=False) + "\n" for a in rows.book.articles)


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int = 20) -> list[dict]:
    """Articles in the order of a hash of the seed: their text, what was made of them and the reviewer's verdict."""
    drawn = sorted(rows.book.articles, key=lambda a: hashlib.sha256(f"{seed}:{key(a)}".encode()).hexdigest())[:size]
    made = {row["Entry_Key"]: row for row in rows.forms}
    out = []
    for a in drawn:
        row = {k: v for k, v in made.get(key(a), {}).items() if v and k != "Language_ID"}
        unit = f"{a.page}.{a.entry}"
        out.append({
            "Unit_ID": unit, "Printed_Page": record(a, rows)["printed_page"], "Raw_Text": re.sub(r"\s+", " ", a.html).strip(),
            "Rows": json.dumps(row, ensure_ascii=False), "Texts": "\n".join(t["Content"] for t in rows.texts if t["Entry_Key"] == key(a)),
            "Link": json.dumps({"left_open": rows.links[a.place].left}, ensure_ascii=False) if rows.links[a.place].left else "",
            **{name: verdicts.get(unit, {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, texts_cited: list[dict[str, str]]) -> dict:
    def kind(row: dict[str, str]) -> str:
        if row["Parameter_ID"]:
            return "under an entry of DEDR"
        if row["Variant_Of_Key"]:
            return "variant of another row"
        if row["Borrowed_From_Key"]:
            return "borrowed from a CDIAL headword"
        members = len(row["Derivation_Parent_Keys"].split("|")) if row["Derivation_Parent_Keys"] else 0
        if members:
            return "derived from another word" if members == 1 else "compound of other words"
        return "a loan without a link" if re.search(r"\bloanword\b", row["Tags"]) else "no link"

    articles = rows.book.articles
    starts = [start for _, start, _ in PARTS]
    found = Counter(PARTS[bisect(starts, a.page) - 1][0] for a in articles)
    return {
        "articles": len(articles), "main_work": sum(not a.supplement for a in articles), "supplement": sum(a.supplement for a in articles),
        "articles_by_part": {part: {"found": found[part], "printed_count": printed} for part, _, printed in PARTS},
        "rows": len(rows.forms), "left_out": dict(Counter(rows.status.values()).most_common()),
        "meanings": sum(len(rows.senses.full(a)) for a in articles if a.place not in rows.status),
        "row_links": dict(Counter(map(kind, rows.forms)).most_common()),
        "literal_meanings": len(rows.texts), "without_gloss": sum(not row["Gloss"] for row in rows.forms),
        "with_dialect": sum("dialect:" in row["Tags"] for row in rows.forms),
        "citations": {"lines": len(texts_cited), "texts": len({c["Siglum"] for c in texts_cited}),
                      "words": len({c["Entry_Key"] for c in texts_cited})},
        "repairs": {
            "headword_spellings": len(table("headwords.csv")), "homonym_numbers": sum(r.startswith("number ") for a in articles for r in a.repairs),
            "text": len(table("corrections.csv")),
        },
        "decisions": {name: len(table(f"{name}.csv")) for name in ("references", "homonyms", "dedr", "loans", "editorial")},
    }


def manifest(root: Path, outputs: dict[str, Path], counts: dict, drawn: list[dict]) -> dict:
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/tamil-lex/", "pages": extract.PAGES,
            "page_url": extract.URL.format("<n>"), "copied": "2026-12-31", "archive": "pages.tar.xz",
            "archive_sha256": extract.ARCHIVE_SHA256, "redistributed": False, "permission": "used with permission via the SARVA project",
        },
        "print": {
            "checked_against": "scans of the first edition",
            "scans": {part: f"https://archive.org/details/{item}" for part, item in SCANS.items()},
            "no_scan_found": "volume I, parts 2 and 3; volume III, parts 1 and 3 to 5; volume V",
        },
        "scope": {
            "included": "every word of the main work (DSAL pages 1-3928, the printed pages) and of the Supplement (3929-4351, its pages 1-423)",
            "excluded": ["the Tamil definitions and the quotations; the texts that they come from are in citations.csv.gz",
                         "letters of the alphabet, syllables and signs for numbers: audit only",
                         "front matter: preface, plan, abbreviations and lists of cited works"],
        },
        "links_made_with": {name: digest(root / name) for name in LINKED},
        "outputs": {name: str(path.relative_to(root)) for name, path in outputs.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn),
            "unreviewed": sum(not row["Material_Error"] for row in drawn),
        },
    }

