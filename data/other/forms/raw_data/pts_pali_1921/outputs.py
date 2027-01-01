"""Write what the import produces: the installed tables, the audit, the review sample and the manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections import Counter
from collections.abc import Collection
from pathlib import Path

import citations
import extract
import markup
from match import Cdial, spelling
from model import KEY, Article
from rows import Rows

LINK_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
SAMPLE_FIELDS = ["Unit_ID", "Raw_Text", "Rows", "Texts", "Link", "Material_Error", "Review_Note"]
BIBLIOGRAPHY = ("Rhys Davids, Thomas William, and William Stede. 1921–1925. The Pali Text Society's Pali–English Dictionary. "
                "Chipstead: Pali Text Society.")
REVIEWS = [                                              # rounds of the review, the last one in sample-review.csv
    {"seed": "pts-pali-r1", "size": 66, "material_errors": 0, "classes": []},
    {"seed": "pts-pali-r2", "size": 60, "material_errors": 0, "classes": []},
    {"seed": "pts-pali-r3", "size": 22, "material_errors": 1, "classes": [
        "a shortened form was completed from the headword and not from the word before it (issikā)"]},
    {"seed": "pts-pali-r4", "size": 22, "material_errors": 2, "classes": [
        "a remark was taken for the meaning (kāyika)", "a form named only in the middle of a sentence was missing (mudutara)"]},
    {"seed": "pts-pali-r5", "size": 70, "material_errors": 1, "classes": [
        "the meaning of a phrase was taken for that of the verb (vipañciyati)"]},
    {"seed": "pts-pali-r6", "size": 62, "material_errors": 1, "classes": [
        "a derived word had the headword's meaning instead of its own (lajjitā)"]},
    {"seed": "pts-pali-r7", "size": 62, "material_errors": 0, "classes": []},
    {"seed": "pts-pali-r8", "size": 24, "material_errors": 0, "classes": []},
    {"seed": "pts-pali-r9", "size": 34, "material_errors": 2, "read_against": "the printed page", "classes": [
        "a homonym was linked to the verb of the other one (pamāya² 'crushing')", "a letter mis-keyed in the digital text (sithilī)"]},
    {"seed": "pts-pali-r10", "size": 26, "material_errors": 1, "classes": [
        "the potential of a causative was called one of the simple verb (ghātaye)"]},
    {"seed": "pts-pali-r11", "size": 22, "material_errors": 1, "classes": [
        "the feminine of the second of two words was given to both (lāja & lājā f.); not material: a sense after '(of hair:)' and one after "
        "'(opp. purima)' were left out, and the rule behind the second had cut 72 rows"]},
    {"seed": "pts-pali-r12", "size": 20, "material_errors": 0, "read_against": "the printed page", "classes": [
        "not material: a comma that the digital text lacks (vilanghaka), repaired in corrections.csv"]},
    {"seed": "pts-pali-r13", "size": 40, "material_errors": 3, "classes": [
        "a sense behind 'usually as adj.' was left out (parivāra 'surrounded by')",
        "a phrase carried the meaning of the word that it is combined with (tāṇa, akkhāti)"]},
    {"seed": "pts-pali-r14", "size": 30, "material_errors": 1, "classes": [
        "a form of a verb stood under CDIAL's noun of the same spelling (nivatti)"]},
    {"seed": "pts-pali-r15", "size": 30, "material_errors": 0, "classes": [
        "not material: a second word of the heading behind the reference was not a row (anussukin)"]},
]


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def write_packed(path: Path, text: str) -> None:
    """A .gz file whose bytes depend on the text alone."""
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- links that the forms table cannot express

def permanent_ids(rows: Rows, keys: Collection[str], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID of these rows: the registered one, or for a row that no build has seen yet the one that a build
    will give. A build derives a new ID from the Entry_Key and the row's place in the file."""
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in Cdial.read(repository / "data/form-identities.csv")
             if row["Source_Key"] in keys and row["Status"] == "active"}
    for index, row in enumerate(rows.forms):
        if (key := row["Entry_Key"]) in keys and key not in known:
            known[key] = mint_id(fingerprint({}, key), f"{stem}-{index}", set())
    return known


def links(rows: Rows, stem: str, repository: Path) -> list[dict]:
    """The etymology sidecar: words that belong to more than one CDIAL entry."""
    ids, forms, out = permanent_ids(rows, rows.sidecar, stem, repository), {row["Entry_Key"]: row for row in rows.forms}, []
    linker = rows.linker
    for key, link in rows.sidecar.items():
        row = forms[key]
        printed = {word.parent for word in linker.cdial.words.get((linker.cdial.language, spelling(linker.convert(row["Form"]))), ())}
        for rank, (parent, kind) in enumerate([(link.parent, link.kind), *link.others], 1):
            by_cdial = parent in printed
            out.append(dict(zip(LINK_FIELDS, (
                ids[key], parent, kind, rank, "accepted", f"CDIAL[{linker.root(parent)}]" if by_cdial else row["Source"],
                "CDIAL lists the word under this entry too" if by_cdial and rank > 1 else "", ""))))
    return out


# ---------------------------------------------------------------- the record of every article

def status(article: Article) -> str:
    return article.relation.kind


def shown(link) -> dict:
    out = {"parent": link.parent, "kind": link.kind, "rule": link.rule, "others": [parent for parent, _ in link.others],
           "parts": [" ".join(filter(None, (one.key, link.through.get(one.key)))) for one in link.formed], "rejected": link.rejected, "remarks": link.remarks}
    return {name: value for name, value in out.items() if value}


def record(article: Article, rows: Rows) -> dict:
    relation = article.relation
    out = {
        "entry": f"{article.page}.{article.number}", "headword": article.shown, "html": article.raw, "corrections": article.corrections,
        "status": status(article), "of": [one.key for one in relation.targets], "label": relation.label, "rows": article.keys,
        "remarks": [markup.plain(text) for text in article.remarks], "link": shown(article.link) if article.link else {},
        "links of its forms": {word: shown(link) for (key, word), link in rows.apart.items() if key == article.key},
    }
    return {name: value for name, value in out.items() if value not in ("", [], {})}


def write_audit(path: Path, rows: Rows) -> None:
    write_packed(path, "".join(json.dumps(record(article, rows), ensure_ascii=False) + "\n" for article in rows.book.articles))


def write_citations(path: Path, passages: list[dict]) -> None:
    text = io.StringIO()
    writer = csv.DictWriter(text, citations.FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(passages)
    write_packed(path, text.getvalue())


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int = 20) -> list[dict]:
    """Articles in the order of a hash of the seed: their text, what was made of them and the reviewer's verdict."""
    drawn = sorted(rows.book.articles, key=lambda article: hashlib.sha256(f"{seed}:{article.key}".encode()).hexdigest())[:size]
    texts, made, out = {}, {row["Entry_Key"]: row for row in rows.forms}, []
    for text in rows.texts:
        texts.setdefault(text["Entry_Key"], []).append(text["Content"])
    for article in drawn:
        unit = f"{article.page}.{article.number}"
        kept = [{name: value for name, value in made[key].items() if value and name not in ("Language_ID", "Etymology")} for key in article.keys]
        out.append({
            "Unit_ID": unit, "Raw_Text": article.html, "Rows": json.dumps(kept, ensure_ascii=False),
            "Texts": "\n".join(text for key in article.keys for text in texts.get(key, [])),
            "Link": json.dumps(shown(article.link) if article.link else {}, ensure_ascii=False),
            **{name: verdicts.get(unit, {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, sidecar: list[dict], passages: list[dict]) -> dict:
    def kind(row: dict) -> str:
        parts = len([part for part in row["Derivation_Parent_Keys"].split("|") if part])
        if row["Entry_Key"] in rows.sidecar:
            return "several CDIAL entries, in the etymology sidecar"
        return ("form or spelling of another row" if row["Variant_Of_Key"] else "under a CDIAL entry" if row["Parameter_ID"]
                else "borrowed from a CDIAL headword" if row["Borrowed_From_Key"] else "no link" if not parts
                else "derived from another word" if parts == 1 else "compound of other words")

    articles = rows.book.articles
    return {
        "articles": len(articles), "article_status": dict(Counter(status(one).split(":")[0] for one in articles).most_common()),
        "left_out": dict(Counter(status(one).split(": ")[1] for one in articles if status(one).startswith("left out")).most_common()),
        "rows": len(rows.forms), "row_kinds": dict(Counter((row["Entry_Key"].split(":")[3:] or ["article"])[0] for row in rows.forms).most_common()),
        "row_links": dict(Counter(map(kind, rows.forms)).most_common()), "sidecar_links": len(sidecar),
        "entry_texts": dict(Counter(text["Kind"] for text in rows.texts)), "without_gloss": sum(not row["Gloss"] for row in rows.forms),
        "citations": dict(Counter(line["Role"] or "of the word itself" for line in passages).most_common()),
        "corrections": sum(len(one.corrections) for one in articles), "decisions": len(rows.book.decisions),
    }


def manifest(root: Path, outputs: dict[str, Path], counts: dict, drawn: list[dict]) -> dict:
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago", "url": "https://dsal.uchicago.edu/dictionaries/pali/",
            "pages": extract.PAGES, "page_url": extract.URL.format("<n>"), "copied": "2026-12-31", "archive": "pages.tar.xz",
            "archive_sha256": extract.ARCHIVE_SHA256, "redistributed": False, "permission": "used with permission via the SARVA project",
            "licence": "the Pali Text Society put the dictionary under CC BY-NC 3.0 on 10 May 2013, "
                       "https://palitextsociety.org/copyright-information/",
        },
        "print": {"checked_against": "the first edition, 1921-1925", "scan": "https://archive.org/details/palitextsocietys00pali"},
        "scope": {
            "included": f"all {extract.ARTICLES:,} articles of DSAL's text (pages 1-{extract.PAGES}), which has the book's "
                        f"Additions and Corrections worked in",
            "excluded": ["preface, lists of abbreviations and afterword", "articles that are no words (counts.left_out): audit only"],
        },
        "links_made_with": {name: digest(root / "cldf" / name) for name in ("forms.csv", "edges.csv")},
        "outputs": {name: str(path.relative_to(root)) for name, path in outputs.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"] if REVIEWS else "", "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn), "unreviewed": sum(not row["Material_Error"] for row in drawn),
        },
    }
