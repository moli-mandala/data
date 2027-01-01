"""Write what the import makes: the installed tables, the audit and the manifest. Also shows a sample for the review."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import extract
import repair
from link import Link
from parse import Article
from rows import SOURCE, Rows

TEXT_FIELDS = ["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"]
BIBLIOGRAPHY = ("Biswas, Sailendra. 2000. Samsad Bengali-English Dictionary. 3rd edition, revised and enlarged by Subhas "
                "Bhattacharya with Ramen Bhattacharya. Calcutta: Sahitya Samsad.")


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]], header: bool = True) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        if header:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------- the record of every article

class Audit:
    """What became of each article. The text itself is not redistributed; its checksum stands for it."""

    def __init__(self, rows: Rows, raw: dict[tuple[int, int], str], links: list[Link], candidates: list[dict[str, str]]):
        self.rows, self.raw = rows, raw
        self.corrections = repair.read_corrections()
        self.row_keys, self.links, self.left_out = defaultdict(list), defaultdict(list), defaultdict(list)
        place = {}
        for row in rows.rows:
            place[row.key] = row.word.article
            self.row_keys[row.word.article].append(row.key)
        for link in links:
            self.links[place[link.key]].append({name: value for name, value in vars(link).items() if value})
        for candidate in candidates:
            self.left_out[place[candidate["key"]]].append(candidate)

    def status(self, article: Article) -> str:
        """``entry``: with a meaning; ``reference``: only names another word; ``variant``: linked to one; ``merged``: has its row there"""
        word = self.rows.words.of[article][0]
        if word.row_of:
            return "merged"
        if self.rows.main[word].variant_of:
            return "variant"
        return "reference" if self.rows.words.only_refers(word) else "entry"

    def record(self, article: Article) -> dict:
        place = article.page, article.number
        found = {
            "entry": f"p{article.page}:e{article.number}", "headword": article.items[0].forms[0].text, "status": self.status(article),
            "sha256": hashlib.sha256(self.raw[place].encode("utf-8")).hexdigest(),
            "corrections": [f"{row['find']} → {row['replace']}" for row in self.corrections.get(place, ())],
            "rows": self.row_keys[article], "remarks": self.rows.words.remarks.get(article, []),
            "links": self.links[article], "not_linked": self.left_out[article],
        }
        return {name: value for name, value in found.items() if value}

    def write(self, path: Path) -> None:
        text = "".join(json.dumps(self.record(a), ensure_ascii=False) + "\n" for a in self.rows.book.articles)
        with path.open("wb") as handle, gzip.GzipFile("", "wb", 9, handle, mtime=0) as packed:
            packed.write(text.encode("utf-8"))

    def show(self, seed: str, size: int) -> str:
        """Articles in the order of a hash of the seed, each with DSAL's text, for a reviewer."""
        def order(article: Article) -> str:
            return hashlib.sha256(f"{seed}:p{article.page}:e{article.number}".encode()).hexdigest()

        texts, out = {text["Entry_Key"]: text["Content"] for text in self.rows.texts()}, []
        for article in sorted(self.rows.book.articles, key=order)[:size]:
            out.append(f"\n=== p{article.page}:e{article.number}\n{self.raw[article.page, article.number]}")
            record = self.record(article)
            out += [f"  correction: {text}" for text in record.get("corrections", [])] + [f"  remark: {text}" for text in record.get("remarks", [])]
            for key in self.row_keys[article]:
                row = self.rows.by_key[key].fields()
                out.append(f"  {key}: " + " | ".join(value for name, value in row.items() if value and name not in ("Language_ID", "Entry_Key")))
                out += [f"      {line}" for line in texts.get(row["Entry_Key"], "").splitlines()]
            out += [f"  link: {link}" for link in self.links[article]] + [f"  not linked: {link}" for link in self.left_out[article]]
        return "\n".join(out)


# ---------------------------------------------------------------- counts and manifest

def statistics(rows: Rows, audit: Audit, links: list[Link], sidecar: list[dict[str, str]]) -> dict:
    def kind(key: str) -> str:
        parts = key.split(":")[2:]
        return "word inside an article" if parts[:1] == ["sub"] and len(parts) == 2 else parts[-2] if parts else "headword"

    return {
        "articles": dict(Counter(map(audit.status, rows.book.articles)).most_common()),
        "corrections": sum(map(len, audit.corrections.values())),
        "rows": len(rows.rows),
        "row_kinds": dict(Counter(kind(row.key) for row in rows.rows).most_common()),
        "row_relations": dict(Counter(
            "variant" if row.variant_of else "derived" if row.derived_from else "none" for row in rows.rows).most_common()),
        "without_gloss": sum(not row.gloss for row in rows.rows),
        "entry_texts": len(rows.texts()),
        "linked_words": len(links),
        "links": dict(Counter(f"{link.relation}{' from ' + link.lender if link.lender else ''}, {link.basis}" for link in links).most_common()),
        "sidecar_links": len(sidecar),
        "words_compared_and_not_linked": dict(Counter(row["status"] for rows_ in audit.left_out.values() for row in rows_)),
    }


def manifest(root: Path, outputs: dict[str, Path], counts: dict, reviews: list[dict[str, str]]) -> dict:
    rounds = defaultdict(list)
    for row in reviews:
        rounds[row["Seed"]].append(row)
    return {
        "source_id": SOURCE, "bibliography": BIBLIOGRAPHY,
        "source": {
            "name": "Digital Dictionaries of South Asia (DSAL), University of Chicago",
            "url": "https://dsal.uchicago.edu/dictionaries/biswas-bengali/", "pages": extract.PAGES, "page_url": extract.URL.format("<n>"),
            "copied": "2026-12-31", "archive": "pages.tar.xz", "archive_sha256": extract.ARCHIVE_SHA256, "redistributed": False,
            "rights": "Copyright 2000 by Shishu Sahitya Samsad, all rights reserved (DSAL's start page)",
            "permission": "used by permission via the SARVA project",
        },
        "compared_with": {
            "edition": "2nd edition (1982), printing of 1995; DSAL has no page images of the 3rd",
            "scan": "https://archive.org/details/dli.scoerat.13403samsadbangali-englishdictionary",
        },
        "outputs": {name: str(path.relative_to(root)) for name, path in outputs.items()},
        "counts": counts,
        "review_samples": [{"seed": seed, "size": len(found), "material_errors": sum(row["Material_Error"] == "yes" for row in found)}
                           for seed, found in rounds.items()],
    }
