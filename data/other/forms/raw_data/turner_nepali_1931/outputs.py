"""Write what the import produces: the installed tables, the audit, the review sample and the manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import extract
import parse
from match import Cdial
from model import FORM_FIELDS, KEY, TEXT_FIELDS, Article
from rows import Rows

LINK_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
SAMPLE_FIELDS = ["Unit_ID", "Printed_Page", "Raw_Text", "Rows", "Texts", "Link", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = ("Turner, Ralph Lilley. 1931. A Comparative and Etymological Dictionary of the Nepali Language. With "
                "indexes of all words quoted from other Indo-Aryan languages compiled by Dorothy Rivers Turner. "
                "London: Kegan Paul, Trench, Trübner.")
REVIEWS = [                                                         # rounds of the review, the last one in sample-review.csv
    {"seed": "turner-nepali-r1", "size": 20, "material_errors": 1, "classes": [
        "a meaning was cut off at a Nepali word inside it (87.31 kābhre): the parser now tells an example from a name in the "
        "meaning, and editorial.csv has the cases that it cannot tell"]},
    {"seed": "turner-nepali-r2", "size": 40, "material_errors": 0, "classes": []},
    {"seed": "turner-nepali-print", "size": 24, "material_errors": 0, "read_against": "the printed page", "classes": [
        "not material: one slip each in the brackets of 68.28 and 261.4, repaired in corrections.csv"]},
    {"seed": "turner-nepali-r3", "size": 40, "material_errors": 1, "classes": [
        "the causative that the book names after a verb was read as its origin (370.38 pasrinu)"]},
    {"seed": "turner-nepali-r4", "size": 40, "material_errors": 1, "classes": [
        "a remark on where the word occurs left a piece in the meaning (505.21 māl)"]},
    {"seed": "turner-nepali-r5", "size": 40, "material_errors": 1, "classes": [
        "only the first of the two words in 'der. X and Y' was linked (138.4 gal-phulā): 91 words got their second parent"]},
    {"seed": "turner-nepali-r6", "size": 40, "material_errors": 0, "classes": []},
    {"seed": "turner-nepali-r7", "size": 20, "material_errors": 0, "classes": []},
    {"seed": "turner-nepali-r8", "size": 20, "material_errors": 0, "classes": []},
]


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- links that the forms table cannot express

def permanent_ids(forms: list[dict], wanted: set[str], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give.

    A build derives a new ID from the Entry_Key and the row's place in the file, but only for a row without a
    ``Parameter_ID`` or with a plain number there.
    """
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in Cdial.read(repository / "data/form-identities.csv")
             if row["Source_Key"] in wanted and row["Status"] == "active"}
    for index, row in enumerate(forms):
        key = row["Entry_Key"]
        if key in wanted and key not in known:
            assert not row["Parameter_ID"], key
            known[key] = mint_id(fingerprint({}, key), f"{stem}-{index}", set())
    return known


def sidecar_articles(rows: Rows) -> list[Article]:
    """The articles whose link needs the sidecar; a variant hangs on its main word instead."""
    variants = {row["Entry_Key"] for row in rows.forms if row["Variant_Of_Key"]}
    return [a for a in rows.book.articles if a.link and a.link.sidecar and a.keys and a.keys[0] not in variants]


def links(rows: Rows, stem: str, repository: Path) -> list[dict]:
    """The etymology sidecar: parents that are words of a modern language, and words that CDIAL lists more than once."""
    articles = sidecar_articles(rows)
    ids = permanent_ids(rows.forms, {a.keys[0] for a in articles}, stem, repository)
    parents = {parent for a in articles for parent in (a.link.parent, *(p for p, _ in a.link.others))}
    names = {row["ID"]: row["Name"] for row in Cdial.read(repository / "cldf/languages.csv")}
    lender = {row["ID"]: f"{names[row['Language_ID']]} {row['Original'] or row['Form']}"
              for row in Cdial.read(repository / "cldf/forms.csv") if row["ID"] in parents and row["ID"].startswith("f_")}
    out = []
    for article in articles:
        in_cdial = {word.parent for word in rows.linker.cdial_words(article)}
        for rank, (parent, kind) in enumerate([(article.link.parent, article.link.kind), *article.link.others], 1):
            by_cdial = parent in in_cdial
            if parent in lender:
                note = f"{'CDIAL' if by_cdial else 'the dictionary'} derives the word from {lender[parent]}"
            else:
                note = "CDIAL lists the word under this entry too" if rank > 1 else ""
            out.append(dict(zip(LINK_FIELDS, (
                ids[article.keys[0]], parent, kind, rank, "accepted",
                f"CDIAL[{rows.linker.root(parent)}]" if by_cdial or parent not in lender else article.source, note, ""))))
    return out


# ---------------------------------------------------------------- the record of every article

def record(article: Article) -> dict:
    def shown(remarks: list[str]) -> list[str]:                    # K. {o̯ṭᵘ}
        return [text.replace(parse.RAISE, "<sup>").replace(parse.LOWER, "</sup>") for text in remarks]

    link = article.link
    out = {
        "entry": f"{article.page}.{article.number}", "printed_page": article.printed, "devanagari": article.native,
        "html": article.raw, "repairs": article.repairs, "kind": article.kind, "status": article.status, "rows": article.keys,
        "targets": [target.key for target in article.targets], "remarks": shown(article.remarks),
    }
    if link:
        out["link"] = {
            "parent": link.parent, "kind": link.kind, "rule": link.rule, "others": [parent for parent, _ in link.others],
            "parts": link.parents or [a.key for a in link.formed], "rejected": link.rejected, "remarks": shown(link.remarks),
        }
        out["link"] = {name: value for name, value in out["link"].items() if value}
    return {name: value for name, value in out.items() if value not in ("", [], {})}


def write_audit(path: Path, articles: list[Article]) -> None:
    text = "".join(json.dumps(record(a), ensure_ascii=False) + "\n" for a in articles)
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int = 20) -> list[dict]:
    """Articles in the order of a hash of the seed: their raw text, what was made of them and the reviewer's verdict."""
    drawn = sorted(rows.book.by_place.values(), key=lambda a: hashlib.sha256(f"{seed}:{a.key}".encode()).hexdigest())[:size]
    texts = {}
    for text in rows.texts:
        texts.setdefault(text["Entry_Key"], []).append(text["Content"])
    made = {row["Entry_Key"]: row for row in rows.forms}
    out = []
    for article in drawn:
        shown = [{k: v for k, v in made[key].items() if v and k not in ("Language_ID", "Etymology")} for key in article.keys]
        unit = f"{article.page}.{article.number}"
        out.append({
            "Unit_ID": unit, "Printed_Page": article.printed,
            "Raw_Text": re.sub(r"\s+", " ", re.sub(r"</?span>", "", article.raw)).strip(),
            "Rows": json.dumps(shown, ensure_ascii=False), "Texts": "\n".join(t for key in article.keys for t in texts.get(key, [])),
            "Link": json.dumps(record(article).get("link", {}), ensure_ascii=False),
            **{name: verdicts.get(unit, {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, articles: list[Article], sidecar: list[dict]) -> dict:
    def kind(row: dict) -> str:
        if row["Variant_Of_Key"]:
            return "variant of another row"
        if row["Borrowed_From_Key"]:
            return "borrowed from a CDIAL headword"
        if row["Parameter_ID"]:
            return "under a CDIAL entry"
        if row["Entry_Key"] in linked:
            return "linked in the etymology sidecar"
        parts = row["Derivation_Parent_Keys"].count("|") + bool(row["Derivation_Parent_Keys"])
        return ["no link", "derived from another word"][parts] if parts < 2 else "compound of other words"

    linked = {a.keys[0] for a in sidecar_articles(rows)}
    status = Counter("left out" if a.status.startswith("left out") else a.status for a in articles)
    return {
        "articles": len(articles), "article_status": dict(status.most_common()),
        "rows": len(rows.forms), "row_links": dict(Counter(map(kind, rows.forms)).most_common()),
        "sidecar_links": len(sidecar), "entry_texts": dict(Counter(t["Kind"] for t in rows.texts)),
        "without_gloss": sum(not row["Gloss"] for row in rows.forms),
        "repairs": sum(len(a.repairs) for a in articles),
    }


def manifest(root: Path, repository: Path, outputs: dict[str, Path], counts: dict, drawn: list[dict]) -> dict:
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/turner/", "pages": extract.PAGES,
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/turnernepali_query.py?page=<n>",
            "copied": "2026-12-31", "archive": "pages.tar.xz", "archive_sha256": extract.ARCHIVE_SHA256, "redistributed": False,
            "permission": "used with permission via the SARVA project",
        },
        "print": {
            "checked_against": "first Indian reprint, New Delhi: Allied Publishers 1980",
            "scan": "https://archive.org/details/pydw-a-comparative-and-etymological-dictionary-of-the-n",
        },
        "scope": {
            "included": "all 26,504 articles of the dictionary and its Addenda (DSAL pages 1-654), and karsimlā, which only the "
                        "printed corrigenda have",
            "excluded": ["introduction, abbreviations and the indexes of words from other languages",
                         "eight headings that are no words (letters, remarks on spelling, an empty heading): audit only"],
        },
        "links_made_with": {name: digest(repository / "cldf" / name) for name in ("forms.csv", "edges.csv")},
        "outputs": {name: str(path.relative_to(root)) for name, path in outputs.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn),
            "unreviewed": sum(not row["Material_Error"] for row in drawn),
        },
    }
