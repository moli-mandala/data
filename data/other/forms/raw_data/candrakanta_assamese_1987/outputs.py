"""Write what the import produces: the installed tables, the audit, the review sample and the manifest."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from match import Cdial
from rows import KEY, Rows, Unit
from text import Article, Fragment

ARCHIVE_SHA256 = "0b9591bd1dc9839561b2cceaa2a30b5ab17ab81e19377f94d0a23bf43fc061ca"
LINK_FIELDS = "Form_ID Etymon_ID Kind Rank Status Source Notes Pos".split()
SAMPLE_FIELDS = "Unit_ID Raw_Text Rows Text Words Material_Error Review_Note".split()
BIBLIOGRAPHY = ("Candrakānta Abhidhāna: A Comprehensive Dictionary of the Assamese Language. 3rd edition, chief editor "
                "Maheswar Neog, editor Upendranath Goswami. Guwahati: Gauhati University, 1987.")
REVIEWS = [                                              # rounds of the review, the last one in sample-review.csv; each class was searched in the whole book
    {"seed": f"candrakanta-r{number}", "size": size, "material_errors": len(classes), "classes": classes} for number, size, classes in (
        (1, 20, []),
        (2, 40, ["a wrong translation: the definition names a word that has two meanings"]),
        (3, 40, ["a typing slip in the English that makes another word (abated for bathed)"]),
        (4, 40, []),
        (5, 20, ["the numbered meanings behind a derived word that go on with the headword"]),
        (6, 20, []),
        (7, 20, ["a reshaped loan from Sanskrit counted as inherited"]),
        (8, 20, ["words that the bracket labels Old Assamese, called Sanskrit"]),
        (9, 20, ["a wrong translation: the article only names a word that has its own article in another spelling"]),
        (10, 20, ["a loan from Sanskrit that keeps a single p between vowels counted as inherited"]),
        (11, 20, []),
        (12, 20, ["a cross-reference that led to the wrong one of two words of nearly the same spelling"]),
        (13, 20, ["a word of the definition typed in bold, which hid the feminine form before it"]),
        (14, 20, []),
        (15, 20, []),
        (16, 20, []),
        (17, 20, ["an origin that the book marks with a question mark given as certain"]),
        (18, 20, ["a word-class label typed into the headword"]),
        (19, 20, []),
        (20, 20, ["a typing slip in the English that makes another word (or for of)"]),
        (21, 20, ["a dot lost under a letter of the headword"]),
        (22, 20, []),
        (23, 20, []),
        (24, 20, ["a typing slip in the English that makes another word (to bundle for a bundle)",
                  "a further word left out because the word before it stands in bold twice"]),
        (25, 20, []),
        (26, 20, []),
        (27, 20, []))]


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

    A build derives a new ID from the Entry_Key and the row's place in the file.
    """
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in Cdial.read(repository / "data/form-identities.csv")
             if row["Source_Key"] in wanted and row["Status"] == "active"}
    for index, row in enumerate(forms):
        key = row["Entry_Key"]
        if key in wanted and key not in known:
            assert not (row["Parameter_ID"] or row["Variant_Of_Key"]), key
            known[key] = mint_id(fingerprint({}, key), f"{stem}-{index}", set())
    return known


def links(rows: Rows, stem: str, repository: Path) -> list[dict]:
    """The etymology sidecar: parents that are words of a modern language, and words that belong to more than one entry."""
    units = [unit for unit in rows.units if unit.key and unit.link and unit.link.sidecar]
    ids = permanent_ids(rows.forms, {unit.key for unit in units}, stem, repository)
    parents = {parent for unit in units for parent in (unit.link.parent, *(p for p, _ in unit.link.others))}
    names = {row["ID"]: row["Name"] for row in Cdial.read(repository / "cldf/languages.csv")}
    lender = {row["ID"]: f"{names[row['Language_ID']]} {row['Original'] or row['Form']}"
              for row in Cdial.read(repository / "cldf/forms.csv") if row["ID"] in parents and row["ID"].startswith("f_")}
    out = []
    for unit in units:
        link = unit.link
        for rank, (parent, kind) in enumerate([(link.parent, link.kind), *link.others], 1):
            by_cdial, entry = link.by == "CDIAL" or parent not in lender, rows.linker.root(rows.linker.entry(parent))
            assert entry, f"{unit.key}: no entry of CDIAL has {parent}, the word of a language that link.DONORS lacks"
            if parent in lender:
                note = f"{'CDIAL' if by_cdial else 'the dictionary'} derives the word from {lender[parent]}"
            else:
                note = "CDIAL lists the word under this entry too" if rank > 1 else ""
            out.append(dict(zip(LINK_FIELDS, (
                ids[unit.key], parent, kind, rank, "accepted",
                f"CDIAL[{entry}]" if by_cdial else source(unit.article), note, ""))))
    return out


def with_later_links(own: list[dict], rows: Rows, path: Path, stem: str, repository: Path) -> list[dict]:
    """The links made here, then those that the file has got since for words that this import leaves without one, or for a
    word that Turner lists himself in another entry."""
    from etymology_assignments import TURNERS_WORD, with_later_rows

    kept = with_later_rows(own, path)
    free = {row["Entry_Key"] for row in rows.forms if not (row["Parameter_ID"] or row["Borrowed_From_Key"] or row["Variant_Of_Key"])}
    ids = set(permanent_ids(rows.forms, free, stem, repository).values())
    lost = sorted({row["Form_ID"] for row in kept[len(own):] if not row["Notes"].startswith(TURNERS_WORD)} - ids)
    if lost:
        raise SystemExit(f"{path.name}: the links of {len(lost)} IDs, such as {lost[0]}, fit no word that this import leaves "
                         "without a link. Take them out by hand")
    return kept


def source(article: Article) -> str:
    return f"{KEY}[p. {article.page}, s.v. {article.heads[0]}]"


# ---------------------------------------------------------------- the record of every article

def filled(record: dict) -> dict:
    return {name: value for name, value in record.items() if value not in ("", [], {}, None)}


def word(unit: Unit) -> dict:
    """A headword or a word in bold: what kind of thing it is, its rows, and the links that were considered."""
    link, target = unit.link, unit.target
    return filled({
        "word": ", ".join(unit.heads), "kind": unit.kind, "rows": unit.keys, "remarks": unit.remarks,
        "same_as" if "article" in unit.kind or "headword" in unit.kind else "refers_to": target and f"{target.article.key} {target.native}",
        "origin": "; ".join(unit.brackets),
        "link": filled({
            "parent": link.parent, "kind": link.kind if link.parent else "", "rule": link.rule, "by": link.by, "others": [p for p, _ in link.others],
            "formed_from": link.formed, "another_meaning": link.doubt, "not_taken": link.rejected}) if link else {},
    })


def changes(item: Article | Fragment) -> list[str]:
    return [f"{row['typed']} → {row['corrected']} ({row['reason']})" for row in item.changes]


def record(article: Article, units: list[Unit]) -> dict:
    kept = any(unit.keys for unit in units)
    return filled({
        "entry": f"{article.page}.{article.number}{article.part}", "status": "imported" if kept else "left out: the name of a letter",
        "typed": article.typed, "html": article.raw, "headwords": article.heads, "evidence": article.evidence, "corrections": changes(article),
        "words": [word(unit) for unit in units],
    })


def audit(rows: Rows, fragments: list[Fragment]) -> list[dict]:
    """One record for every entry of DSAL's pages, and for every headword that was typed into the entry before it."""
    records = [((a.page, a.number, a.part), record(a, rows.of[a.key])) for a in rows.articles]
    records += [((f.page, f.number, ""), filled({
        "entry": f"{f.page}.{f.number}", "status": f.status, "typed": f.typed, "html": f.raw, "evidence": f.evidence, "corrections": changes(f),
    })) for f in fragments]
    return [found for _, found in sorted(records, key=lambda pair: pair[0])]


def write_audit(path: Path, records: list[dict]) -> None:
    text = "".join(json.dumps(found, ensure_ascii=False) + "\n" for found in records)
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def sample(rows: Rows, verdicts: dict[str, dict[str, str]], seed: str, size: int = 20) -> list[dict]:
    """Articles in the order of a hash of the seed: their raw text, what was made of them and the reviewer's verdict."""
    drawn = sorted(rows.articles, key=lambda a: hashlib.sha256(f"{seed}:{a.key}".encode()).hexdigest())[:size]
    texts = {text["Entry_Key"]: text["Content"] for text in rows.texts}
    made = {row["Entry_Key"]: row for row in rows.forms}
    out = []
    for article in drawn:
        units, unit_id = rows.of[article.key], f"{article.page}.{article.number}{article.part}"
        keys = [key for unit in units for key in unit.keys]
        shown = [{k: v for k, v in made[key].items() if v and k != "Source"} for key in keys]
        out.append({
            "Unit_ID": unit_id, "Raw_Text": re.sub(r"\s+", " ", f"{article.typed} {article.raw}").strip(),
            "Rows": json.dumps(shown, ensure_ascii=False), "Text": next((texts[key] for key in keys if key in texts), ""),
            "Words": json.dumps([word(unit) for unit in units], ensure_ascii=False),
            **{name: verdicts.get(unit_id, {}).get(name, "") for name in ("Material_Error", "Review_Note")}})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, fragments: list[Fragment], sidecar: list[dict], cited: list[dict]) -> dict:
    linked = {unit.key for unit in rows.units if unit.key and unit.link and unit.link.sidecar}

    def kind(row: dict) -> str:
        if row["Variant_Of_Key"]:
            return "variant of another row"
        if row["Borrowed_From_Key"]:
            return "borrowed from a CDIAL headword"
        if row["Parameter_ID"]:
            return "under a CDIAL entry"
        if row["Entry_Key"] in linked:
            return "linked in the etymology sidecar"
        if row["Derivation_Parent_Keys"]:
            return "derived from other words of the dictionary"
        return "loan without a link" if "loanword" in row["Tags"].split() else "no link"

    parts = Counter(bool(article.part) for article in rows.articles)
    return {
        "entries_of_dsal": parts[False] + len(fragments), "not_articles": dict(Counter(f.status.split(" with ")[0] for f in fragments)),
        "headwords_typed_into_the_article_before": parts[True], "articles": len(rows.articles),
        "articles_without_a_row": sum(not any(unit.keys for unit in rows.of[a.key]) for a in rows.articles),
        "words_by_kind": dict(Counter(unit.kind for unit in rows.units).most_common()),
        "rows": len(rows.forms),
        "rows_by_key": dict(Counter((row["Entry_Key"].split(":")[3:4] or ["headword"])[0] for row in rows.forms).most_common()),
        "rows_by_link": dict(Counter(map(kind, rows.forms)).most_common()), "sidecar_links": len(sidecar),
        "rows_without_a_meaning": sum(not row["Gloss"] for row in rows.forms),
        "meanings_translated_for_jambu": len(rows.translations), "entry_texts": len(rows.texts),
        "citations_of_old_texts": len(cited), "rows_with_a_citation": len({row["Entry_Key"] for row in cited if not row["Role"]}),
        "corrections": sum(len(item.changes) for item in (*rows.articles, *fragments)),
    }


def manifest(repository: Path, outputs: dict[str, Path], tables: dict[str, int], counts: dict, drawn: list[dict]) -> dict:
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/candrakanta/", "pages": 922,
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/candrakanta_query.py?page=<n>",
            "copied": "2026-12-31", "archive": "pages.tar.xz", "archive_sha256": ARCHIVE_SHA256, "redistributed": False,
            "edition_named_by_dsal": "Second edition, 1962", "rights_line_of_dsal": "Copyright 1962 by Assam Sahitya Sabha",
            "permission": "used with permission via the SARVA project",
        },
        "scope": {
            "included": "the whole dictionary, pages 1-922",
            "excluded": ["front matter", "articles that only name a letter of the alphabet: audit only"],
        },
        "links_made_with": {name: digest(repository / "cldf" / name) for name in ("forms.csv", "edges.csv")},
        "tables_made_by_hand": tables,
        "outputs": {name: str(path.relative_to(repository)) for name, path in outputs.items()},
        "counts": counts, "seeded_sample_history": REVIEWS,
        "seeded_sample": {
            "seed": REVIEWS[-1]["seed"], "size": len(drawn), "unit_ids": [row["Unit_ID"] for row in drawn],
            "material_errors": sum(row["Material_Error"] == "yes" for row in drawn),
            "unreviewed": sum(not row["Material_Error"] for row in drawn),
        } if REVIEWS else {},
    }
