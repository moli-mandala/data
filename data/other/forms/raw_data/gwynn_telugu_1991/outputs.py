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
import link
import spelling
from book import KEY, Word
from rows import FORM_FIELDS, Rows

LACKING = "borrowed from a source that CDIAL lacks"
LINK_FIELDS = ["Form_ID", "Etymon_ID", "Kind", "Rank", "Status", "Source", "Notes", "Pos"]
SAMPLE_FIELDS = ["Entry", "Printed_Page", "Raw_Text", "Rows", "Texts", "Origin"]
BIBLIOGRAPHY = ("Gwynn, J. P. L., assisted by J. Venkateswara Sastry. 1991. A Telugu-English Dictionary. "
                "Delhi: Oxford University Press.")
REVIEWS = [                                                         # random samples read against the printed page
    {"seed": "gwynn-telugu-r1", "size": 20, "material_errors": 1, "classes": [
        "a printed dash that DSAL types as two hyphens (141.2): now one dash everywhere"]},
    {"seed": "gwynn-telugu-r2", "size": 30, "material_errors": 0, "classes": []},
    {"seed": "gwynn-telugu-r3", "size": 30, "material_errors": 0, "classes": []},
    {"seed": "gwynn-telugu-r4", "size": 24, "material_errors": 0, "classes": []},
    {"seed": "gwynn-telugu-r5", "size": 30, "material_errors": 1, "classes": [
        "DSAL's Telugu script repeats a misprint of the book's roman spelling, although the printed script is right (515.41): "
        "all headwords searched for it, 16 corrected"]},
    {"seed": "gwynn-telugu-r6", "size": 30, "material_errors": 0, "classes": []},                      # sample-review.csv
]


def write_csv(path: Path, fields: list[str], rows: list[dict], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


def read_forms(path: Path) -> list[dict[str, str]]:
    """The installed rows; the file has no header."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, FORM_FIELDS))


def read_audit(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- links that the forms table cannot express

def permanent_ids(forms: list[dict], wanted: set[str], stem: str, repository: Path) -> dict[str, str]:
    """Entry_Key → f_… ID: the registered one, or for a row that no build has seen yet the one that a build will give.

    A build derives a new ID from the Entry_Key and the row's place in the file, but only for a row without a
    ``Parameter_ID``.
    """
    from assign_form_ids import fingerprint, mint_id

    known = {row["Source_Key"]: row["Form_ID"] for row in link.read(repository / "data/form-identities.csv")
             if row["Source_Key"] in wanted and row["Status"] == "active"}
    for index, row in enumerate(forms):
        key = row["Entry_Key"]
        if key in wanted and key not in known:
            if row["Parameter_ID"]:
                raise SystemExit(f"{key} has a Parameter_ID and a line in the sidecar")
            known[key] = mint_id(fingerprint({}, key), f"{stem}-{index}", set())
    return known


def sidecar_words(rows: Rows) -> list[Word]:
    """Articles with several origins or one that only one meaning has, and those that lead to a numbered section of CDIAL, to a word
    that another dictionary brought in, or to a Dravidian lender."""
    return [word for word in rows.book.words
            if (word.link and (len(word.link.parents) > 1 or word.link.lender)) or (word.loan and not word.loan.plain)]


def cited(parent: str, linker: link.Dravidian) -> str:
    """Where DEDR or DBIA prints an entry."""
    if parent.startswith("dbia"):
        return next(word.source for word in linker.under[parent])
    return f"dedr[{'appendix ' * parent.startswith('da')}entry {parent.lstrip('da')}]"


def loan_links(word: Word) -> list[tuple]:
    """The lines of the sidecar for a loan. The notes have the words to compare; Turner's asterisk marks a word that no text has."""
    loan, out = word.loan, []
    for source, named, cited, through, sense in zip(loan.sources, loan.words, loan.cited, loan.through, loan.senses):
        note = f"{'Indo-Aryan' if named.startswith('*') else 'Sanskrit'} {named}" if loan.in_turner else named
        out.append((source, "borrowed", cited, note + (f", as in {through}" if through else "") + (f", in the meaning '{sense}'" if sense else "")))
    return out


def main_meaning(gloss: str, sense: str) -> bool:
    """Whether a loan that only a part of an article has is its first meaning: bandu 'bond', then 'vulture', which is Dravidian."""
    return sense.split("; ")[0] in re.split(r"; \((?:2|II)\) ", gloss)[0]


def links(rows: Rows, stem: str, repository: Path) -> list[dict]:
    """The etymology sidecar. The entry of the main meaning comes first; the notes tell which meaning each entry has."""
    words = sidecar_words(rows)
    ids = permanent_ids(rows.forms, {word.key for word in words}, stem, repository)
    out = []
    for word in words:
        found = []
        for parent, named in zip(word.link.parents, word.link.words):
            if not rows.linker.entries[parent]:
                raise SystemExit(f"{word.key}: {parent} has no ID before the next build, so the sidecar cannot name it")
            if word.link.lender:
                found.append((word.link.lender[0], "borrowed", cited(parent, rows.linker), word.link.lender[1]))
                continue
            named = named.removeprefix(parent).strip()
            book = "DBIA" if parent.startswith("dbia") else "DEDR"
            found.append((rows.linker.entries[parent], "reflex", cited(parent, rows.linker), f"{book} has {named} here" if named else ""))
        if word.loan:
            found = [*loan_links(word), *found] if main_meaning(rows.gloss(word), word.loan.senses[0]) else [*found, *loan_links(word)]
        for rank, (parent, kind, source, note) in enumerate(found, 1):
            out.append(dict(zip(LINK_FIELDS, (ids[word.key], parent, kind, rank, "accepted", source, note, ""))))
    return out


# ---------------------------------------------------------------- the record of every article

def origin(word: Word) -> dict:
    """What a word was linked to, and what was considered."""
    out = {}
    if word.link:
        out["dravidian"] = {"parents": word.link.parents, "borrowed_from": word.link.lender and word.link.lender[1], "rule": word.link.rule,
                            "words": word.link.words, "rejected": word.link.rejected}
    if loan := word.loan:
        name, sources = ("sanskrit", "cdial") if loan.in_turner else ("donor", "source")
        out[name] = {sources: loan.sources, "words": loan.words, "basis": loan.basis, "senses": [sense for sense in loan.senses if sense],
                     "through": [other for other in loan.through if other], "as": loan.form if loan.form != spelling.house(word.main) else ""}
    out = {name: {field: value for field, value in found.items() if value} for name, found in out.items()}
    if word.parts:
        out["compound"] = [part.key for part in word.parts]
    return {name: found for name, found in out.items() if found}


def record(word: Word, decisions: dict[tuple, dict[str, str]]) -> dict:
    """An article: ``others`` are the further words of its heading, ``elsewhere`` those that have their row in another article."""
    out = {
        "entry": f"{word.place[0]}.{word.place[1]}", "printed_page": extract.printed_page(*word.place), "script": word.article.script,
        "html": word.raw, "repairs": word.repairs, "decisions": decisions.get(word.place, {}), "status": word.status, "rows": word.keys,
        "remarks": word.remarks, **origin(word),
        "others": [{"word": spelling.house(other.main), "status": other.status, "rows": other.keys, **origin(other)} for other in word.others],
        "elsewhere": {spelling.house(form): place for form, place in word.elsewhere.items()},
    }
    return {name: value for name, value in out.items() if value not in ("", [], {})}


def decisions(rows: Rows) -> dict[tuple, dict[str, str]]:
    found: dict[tuple, dict[str, str]] = {}
    for (page, entry, field), value in rows.book.editorial.items():
        found.setdefault((page, entry), {})[field] = value
    return found


def write_audit(path: Path, rows: Rows) -> None:
    by_place = decisions(rows)
    words = sorted([*rows.book.by_place.values(), *rows.book.left_out], key=lambda word: word.place)
    text = "".join(json.dumps(record(word, by_place), ensure_ascii=False) + "\n" for word in words)
    with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
        packed.write(text.encode("utf-8"))


def sample(rows: Rows, seed: str, size: int) -> list[dict]:
    """Articles in the order of a hash of the seed, with their raw text beside what was made of them."""
    drawn = sorted(rows.book.by_place.values(), key=lambda word: hashlib.sha256(f"{seed}:{word.key}".encode()).hexdigest())[:size]
    texts = {text["Entry_Key"]: text["Content"] for text in rows.texts}
    made = {row["Entry_Key"]: row for row in rows.forms}
    out = []
    for word in drawn:
        keys = list(dict.fromkeys(key for one in word.family for key in one.keys))
        shown = [{name: value for name, value in made[key].items() if value and name != "Language_ID"} for key in keys]
        origins = {spelling.house(one.main): found for one in word.family if (found := origin(one))}
        out.append({
            "Entry": f"{word.place[0]}.{word.place[1]}", "Printed_Page": extract.printed_page(*word.place), "Raw_Text": word.raw,
            "Rows": json.dumps(shown, ensure_ascii=False), "Texts": "\n".join(texts[key] for key in keys if key in texts),
            "Origin": json.dumps(origins, ensure_ascii=False)})
    return out


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, sidecar: list[dict]) -> dict:
    def kind(row: dict) -> str:
        if row["Variant_Of_Key"]:
            return "other form of a word"
        if row["Parameter_ID"]:
            return "under an entry of DBIA or of DEDR's appendix of loans" if re.match("dbia|da", row["Parameter_ID"]) else "under an entry of DEDR"
        if row["Borrowed_From_Key"]:
            return "borrowed from a CDIAL headword" if re.fullmatch(r"id:\d.*", row["Borrowed_From_Key"]) else LACKING
        if row["Entry_Key"] in linked:
            return f"in the etymology sidecar: {linked[row['Entry_Key']]}"
        if "|" in row["Derivation_Parent_Keys"]:
            return "compound of two words of the dictionary"
        return "derived from another word of the dictionary" if row["Derivation_Parent_Keys"] else "no link"

    linked = {word.key: ("borrowed from Indo-Aryan" if word.loan.in_turner else LACKING) if word.loan else
              "borrowed from Tamil, Kannada or Tulu" if word.link.lender else "under several Dravidian entries" for word in sidecar_words(rows)}
    words = [*rows.book.by_place.values(), *rows.book.left_out]
    return {
        "articles": len(words), "article_status": dict(Counter(word.status for word in words).most_common()),
        "further_words_of_headings": sum(len(word.others) for word in words), "rows": len(rows.forms), "row_links": dict(Counter(map(kind, rows.forms)).most_common()),
        "sidecar_links": len(sidecar), "usage_texts": len(rows.texts),
        "rows_without_script": sum(not row["Native"] for row in rows.forms), "rows_without_gloss": sum(not row["Gloss"] for row in rows.forms),
        "repairs": sum(len(word.repairs) for word in words), "decisions": len(rows.book.editorial),
    }


def manifest(root: Path, outputs: dict[str, Path], counts: dict) -> dict:
    return {
        "source_id": KEY, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/gwynn/", "pages": extract.PAGES,
            "page_url": "https://dsal.uchicago.edu/cgi-bin/app/gwynn_query.py?page=<n>",
            "copied": "2026-12-31", "archive": "pages.tar.xz", "archive_sha256": extract.ARCHIVE_SHA256, "redistributed": False,
            "permission": "used with permission via the SARVA project",
        },
        "print": {"checked_against": "DSAL's images of the 574 printed pages"},
        "scope": {
            "included": "the whole dictionary, printed pages 1-574 (27,674 headwords on DSAL)",
            "excluded": ["introduction, acknowledgements and the lists of abbreviations, symbols and books (pages ix-xxiii)",
                         "two headings on page 471 that repeat the running head of the page: audit only"],
        },
        "links_made_with": {name: digest(root / name) for name in ("cldf/forms.csv", "cldf/edges.csv", "data/dbia/forms.csv")},
        "outputs": {name: str(path.relative_to(root)) for name, path in outputs.items()},
        "counts": counts, "seeded_samples": REVIEWS,
    }
