"""Turn DSAL's pages into records, one per entry, without the quotations from literature.

``records.jsonl.gz`` holds what the text says, so that the rows can be rebuilt without the pages: headword, meanings,
equations, origins, comparisons, participles, labels and run-on compounds. ``layout.tsv.gz`` holds what only the page
images show: the printed page and column of each entry and the size of its type (see README.md).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
import tarfile
from collections import defaultdict
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

import parse

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.jsonl.gz"
LAYOUT = HERE / "layout.tsv.gz"
READINGS = HERE / "readings.json"                                # entries read by eye: these fields replace the parser's
ARCHIVE_SHA256 = "463120173a917bbc4b2e798a8f208363d4de19f8bf5984ae948364a0d7588575"      # pages.tar.xz
PAGES = 1781
FIRST_ENTRY, LAST_ENTRY = "rounded shadow px-4 py-3", "container mb-3 roboto_slab_regular"
NEW_ENTRY = re.compile(r'<span class="new_p">\s*\*')             # marks the entries that the revised edition added


def table(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def entries(page: int, html: str) -> list[tuple[str, str, str, str]]:
    """[(entry id, what stands before the entry, headword, body)] of one page."""
    start = html.index(FIRST_ENTRY) + len(FIRST_ENTRY) + 2
    body = html[start : html.index(LAST_ENTRY, start)]
    before, *parts = re.split("(?=<hw>)", body)
    out = []
    for number, part in enumerate(parts, 1):
        head, text = re.match(r"<hw>(.*?)</hw>(.*)$", part, re.S).groups()
        text, _, after = text.partition("</div>")
        out.append((f"p{page}:e{number}", before, head, text.strip()))
        before = after
    return out


def _parse(entry: tuple[str, str, str, str]) -> dict:
    return parse.parse(entry[0], *entry[2:])


def _short(reference: list) -> list:
    """A reference without the empty items at its end; the word and the homonym number always stay."""
    while len(reference) > 2 and not reference[-1]:
        reference = reference[:-1]
    return reference


def _compact(record: dict) -> dict:
    """Without empty fields, and with the words that explain a meaning only where there is no English."""
    senses = record.get("senses", [])
    explained = {str(k): v for k, v in record.get("explained_by", {}).items() if not any(senses)}
    record = record | {"explained_by": explained, "equals_in": {str(k): v for k, v in record.get("equals_in", {}).items()}}
    record["see"] = [value if isinstance(value, str) else ", ".join(value).replace(",", "", 1) for value in record["see"]]
    for field in ("equals", "tadbhava_of", "from", "participle_of"):
        record[field] = [_short(reference) for reference in record[field]]
    record["equals_in"] = {sense: [_short(word) for word in words] for sense, words in record["equals_in"].items()}
    if "compounds" in record:
        record["compounds"] = [_compact(compound) for compound in record["compounds"]]
    return {field: value for field, value in record.items() if value and value != [""]}


def read(archive: Path) -> list[dict]:
    """Parse DSAL's pages from ``pages.tar.xz``."""
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise SystemExit(f"{archive} is not the archive of pages that was parsed (SHA-256 {ARCHIVE_SHA256})")
    found, count = [], 0
    with tarfile.open(archive) as pages:
        for member in sorted((m for m in pages if m.name.endswith(".html")), key=lambda m: m.name):
            found += entries(int(re.search(r"(\d+)\.html$", member.name)[1]), pages.extractfile(member).read().decode())
            count += 1
    if count != PAGES:
        raise SystemExit(f"{archive} has {count} pages, not {PAGES}")
    with Pool(4) as pool:
        records = pool.map(_parse, found, chunksize=500)
    readings = json.loads(READINGS.read_text(encoding="utf-8"))
    inner = defaultdict(list)                                    # "p7:e8/2" is the second compound of p7:e8
    for key in [key for key in readings if "/" in key]:
        inner[key.partition("/")[0]].append((int(key.partition("/")[2]), readings.pop(key)))
    out = []
    for (ident, before, _, _), record in zip(found, records):
        record["added"] = record["native"].startswith("*") or bool(NEW_ENTRY.search(before))
        record |= readings.pop(ident, {})
        for number, fields in inner.pop(ident, []):
            record["compounds"][number - 1] |= fields
        out.append({"id": ident} | _compact(record))
    if readings or inner:
        raise SystemExit(f"readings.json names entries that do not exist: {sorted([*readings, *inner])}")
    return out


def dump(records: list[dict]) -> bytes:
    lines = "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records)
    return gzip.compress(lines.encode(), 0, mtime=0)                         # not compressed: see packed() in import_source.py


def spelling_corrections() -> Callable[[str, str], str]:
    """A function that corrects the words of slips.tsv in the English of an entry: correct("p9:e50", "strait, affiction")."""
    everywhere, only = {}, defaultdict(dict)
    for row in table("slips.tsv"):
        (only[row["Entry"]] if row["Entry"] else everywhere)[row["Typed"]] = row["Read"]

    def pattern(words: dict[str, str]) -> re.Pattern:
        return re.compile(r"(?<!\w)(?:%s)(?!\w)" % "|".join(map(re.escape, sorted(words, key=len, reverse=True))))

    general, special = pattern(everywhere), {entry: pattern(words) for entry, words in only.items()}

    def correct(entry: str, text: str) -> str:
        if entry in special:
            text = special[entry].sub(lambda word: only[entry][word[0]], text)
        return general.sub(lambda word: everywhere[word[0]], text)

    return correct


ENGLISH = ("senses", "derived", "cognates", "remarks", "relations", "note")      # the fields that hold English


def load() -> list[dict]:
    """The records, with the misspelled words of slips.tsv corrected."""
    correct = spelling_corrections()

    def corrected(entry: str, value):
        return [corrected(entry, item) for item in value] if isinstance(value, list) else correct(entry, value)

    with gzip.open(RECORDS, "rt", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle]
    for record in records:
        inside = [(f"{record['id']}:sub:{number}", compound) for number, compound in enumerate(record.get("compounds", []), 1)]
        for entry, part in [(record["id"], record), *inside]:
            for field in ENGLISH:
                if field in part:
                    part[field] = corrected(entry, part[field])
    return records


def layout() -> dict[str, tuple[int, int, str]]:
    """{entry: (printed page, column, "native" or "loan")}"""
    with gzip.open(LAYOUT, "rt", encoding="utf-8", newline="") as handle:
        return {row["Entry"]: (int(row["Page"]), int(row["Column"]), row["Type"]) for row in csv.DictReader(handle, delimiter="\t")}
