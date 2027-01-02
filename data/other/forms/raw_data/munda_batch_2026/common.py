"""Shared output helpers for the Munda sources installed on 2026-12-31.

Every importer of this batch builds rows with :func:`row` and one audit item per source record,
then hands both to :func:`finish`, which checks the rich-schema invariants and writes the source
CSV, the audit, the manifest and the seeded review sample.  Nothing here touches ``cldf/``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
FORMS = ROOT / "data/other/forms"
RAW = FORMS / "raw_data"
WIDTH = 15
FIELDS = [
    "Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source",
    "Cognateset", "Etymology", "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key",
    "Derivation_Parent_Keys", "Tags",
]
SAMPLE_SIZE = 20
ETYMA = (ROOT / "data/munda/params.csv", ROOT / "data/other/params/20260828-munda-proto-kherwarian.csv")


def nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value.replace("\xa0", " ")).strip()


def squeeze(value: str) -> str:
    return re.sub(r"\s+", " ", nfc(value))


def close_up(form: str) -> str:
    """``unɟi- kuɽi`` and ``mona' = Ggom``: no space beside the mark that divides a word."""
    return re.sub(r"(?<=\S) *(?<![-=])([-=])(?![-=]) *(?=\S)", r"\1", form)


def spaced(text: str) -> str:
    """A space after every comma between two words, and "etc." with its point, unless the text quotes the print."""
    if text.startswith("Printed “"):
        return text
    return re.sub(r"\betc\b(?!\.)", "etc.", re.sub(r"(?<=[^\W\d_?]),(?=[^\W\d_])", ", ", text))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def row(language: str, form: str, gloss: str, source: str, key: str, *, native: str = "",
        phonemic: str = "", notes: str = "", etymology: str = "", variant_of: str = "",
        borrowed_from: str = "", parents=(), tags=(), link_source: str | None = None) -> list[str]:
    """One line of the rich import schema; only :func:`link` fills Parameter_ID.

    A source whose ``link_source`` is not None has the 16th column, which says who made a link."""
    return [
        language, "", close_up(squeeze(form)), spaced(squeeze(gloss)), nfc(native), nfc(phonemic), spaced(squeeze(notes)),
        source, "", spaced(squeeze(etymology)), key, variant_of, borrowed_from, "|".join(parents),
        " ".join(dict.fromkeys(tag for tag in tags if tag)),
        *([] if link_source is None else [link_source]),
    ]


def split_top_level(text: str, separators: str) -> list[str]:
    """Split on separators that stand outside round and square brackets."""
    pieces, start, depth = [], 0, 0
    for index, char in enumerate(text):
        if char in "([":
            depth += 1
        elif char in ")]":
            depth = max(depth - 1, 0)
        elif char in separators and not depth:
            pieces.append(text[start:index])
            start = index + 1
    pieces.append(text[start:])
    return [piece.strip() for piece in pieces if piece.strip()]


def optional(form: str) -> list[str]:
    """``aleŋ(ga)`` stands for aleŋga and aleŋ; the longer spelling comes first."""
    match = re.search(r"\(([^()]*)\)", form)
    if not match:
        return [squeeze(form)]
    before, after = form[: match.start()], form[match.end():]
    readings = [item for part in (before + match.group(1) + after, before + after) for item in optional(part)]
    return list(dict.fromkeys(readings))


def read_links() -> dict[str, dict]:
    with (Path(__file__).with_name("links.tsv")).open(encoding="utf-8", newline="") as stream:
        return {item["Entry_Key"]: item for item in csv.DictReader(stream, delimiter="\t")}


def add_news(known: list[str], text: str) -> list[str]:
    """Add a remark, or put it in the place of one that it repeats with more words; most copies differ in a comma."""
    words = set(re.findall(r"\w+", text))
    for number, earlier in enumerate(known):
        had = set(re.findall(r"\w+", earlier))
        if words <= had:
            return known
        if len(words & had) > len(words) / 2:
            return [*known[:number], max(earlier, text, key=len), *known[number + 1:]]
    return [*known, text]


def fold(rows: list[list[str]], audit: list[dict]) -> int:
    """One row for a word that a source lists again with the same meanings; it cites both places.

    The two entries that share the word become one: the first of them, or the one that has an
    etymon, keeps its headword, and the other forms are its variants.
    """
    links, entry_of = read_links(), {item[10]: item[11] or item[10] for item in rows}
    linked = {entry_of[key] for key in links if key in entry_of}
    order = {key: (key not in linked, number) for number, key in enumerate(entry_of)}
    joined = {key: key for key in entry_of.values()}

    def entry(key: str) -> str:
        while joined[key] != key:
            key = joined[key]
        return key

    def identity(item: list[str]) -> tuple | None:
        senses = {re.sub(r"\W", "", sense.lower()) for sense in re.split(r"[;,]", item[3])} - {""}
        dialects = {tag for tag in item[14].split() if tag.startswith("dialect:")}
        return (item[0], item[2], item[4], item[5], frozenset(senses), frozenset(dialects)) if senses else None

    first: dict[tuple, str] = {}
    again = set()
    for item in rows:
        if (same := identity(item)) is None or (earlier := first.setdefault(same, item[10])) == item[10]:
            continue
        pair = sorted({entry(entry_of[item[10]]), entry(entry_of[earlier])}, key=order.get)
        joined[pair[-1]] = pair[0]
        again.add(pair[0])
    grown = {entry(key) for key in again}
    kept: dict[tuple, list[str]] = {}
    moved: dict[str, str] = {}
    parents: dict[str, list[str]] = {}
    for item in sorted(rows, key=lambda item: item[10] != entry(entry_of[item[10]])):  # headwords first
        base = entry(entry_of[item[10]])
        if base not in grown:
            continue
        parents.setdefault(base, []).extend(filter(None, item[13].split("|")))
        item[13] = ""
        item[11] = "" if item[10] == base else base
        same = kept.setdefault((base, identity(item) or item[10]), item)
        if same is item:
            continue
        moved[item[10]] = same[10]
        same[7] = ";".join(dict.fromkeys([*same[7].split(";"), *item[7].split(";")]))
        notes = list(filter(None, same[6].split("; ")))
        for text in filter(None, item[6].split("; ")):
            notes = add_news(notes, text)
        same[6] = "; ".join(notes)
        same[9] = "; ".join(add_news([same[9]] if same[9] else [], item[9]) if item[9] else [same[9]])
        same[12] = same[12] or item[12]
        same[14] = " ".join(dict.fromkeys(f"{same[14]} {item[14]}".split()))
    rows[:] = [item for item in rows if item[10] not in moved]
    for item in rows:
        item[12] = moved.get(item[12], item[12])
        found = [*item[13].split("|"), *parents.get(item[10], [])]
        item[13] = "|".join(dict.fromkeys(key for key in (moved.get(key, key) for key in found) if key not in ("", item[10])))
    for item in audit:
        if gone := {key: moved[key] for key in item.get("keys", []) if key in moved}:
            item["keys"] = [key for key in item["keys"] if key not in gone]
            item["repeats"] = gone
            if not item["keys"]:
                item["status"] = "repeat"
    return len(moved)


def link(rows: list[list[str]]) -> int:
    """Give the rows named in ``links.tsv``, and their variants, the etymon that a source ties them to.

    ``rau``: Rau 2019 cites this very word under a Proto-Munda etymon.  ``pinnow``: Osada names a
    set of Pinnow 1959 that Rau's table has under that etymon.  ``munda1968``: Osada names the page
    of Munda 1968 that has this Proto-Kherwarian reconstruction.
    """
    etyma = {item[0]: item for path in ETYMA for item in read_rows(path)}
    links = read_links()
    packages = {item[10].split(":")[0] for item in rows}
    waiting = {key for key in links if key.split(":")[0] in packages}
    linked = 0
    for item in rows:
        found = links.get(item[10]) or links.get(item[11])
        if not found:
            continue
        waiting.discard(item[10])
        etymon = etyma[found["Parameter_ID"]]
        form, gloss = [text for text in etymon[1:4] if text and text != "PKher"][:2]
        form = form if "*" in form else f"*{form}"
        gloss = re.sub(r"\s*\((?:v|vt|vi|n/vi)\)", "", gloss).replace("additive.particle", "additive particle")
        reason = {"rau": f"Rau 2019 cites it under Proto-Munda {form} ‘{gloss}’.",
                  "pinnow": f"Rau 2019 has Pinnow’s set {found['Evidence']} under Proto-Munda {form} ‘{gloss}’.",
                  "munda1968": f"Linked to Munda’s Proto-Kherwarian {form} ‘{gloss}’."}[found["Route"]]
        before = item[9] + ("." if item[9] and item[9][-1] not in ".?!" else "")
        item[1], item[9] = etymon[0], f"{before} {reason}".strip()
        item[13] = ""  # a word has one parent: the etymon, not the headword that lists it
        linked += 1
    if waiting:
        raise ValueError(f"links to missing rows: {sorted(waiting)}")
    return linked


def check_rows(rows: list[list[str]], audit: list[dict], elsewhere=frozenset()) -> None:
    """``elsewhere``: keys of another source whose words these rows may name."""
    keys = [item[10] for item in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"repeated Entry_Key: {[k for k, n in Counter(keys).items() if n > 1][:5]}")
    known = set(keys) | elsewhere
    if {len(item) for item in rows} not in ({WIDTH}, {WIDTH + 1}):  # with or without Link_Source
        raise ValueError(f"expected {WIDTH} or {WIDTH + 1} columns in every row")
    for item in rows:
        if not item[0] or not item[2] or not item[7] or not item[10]:
            raise ValueError(f"missing language, form, source or key: {item}")
        for column in (2, 3, 4, 5, 6, 9):
            if any(unicodedata.category(char) == "Cc" for char in item[column]) or "\ufffd" in item[column]:
                raise ValueError(f"control or replacement character: {item}")
        for parent in filter(None, [item[11], item[12], *item[13].split("|")]):
            if parent not in known:
                raise ValueError(f"unknown parent key {parent!r} in {item}")
    emitted = [key for item in audit for key in item.get("keys", [])]
    if sorted(emitted) != sorted(keys):
        raise ValueError("audit keys and installed keys differ")


def sample(rows: list[list[str]], audit: list[dict], seed: int) -> list[dict]:
    """A reproducible 20-row review sample, printed beside its exact source record."""
    by_key = {key: item for item in audit for key in item.get("keys", [])}
    picked = random.Random(seed).sample(range(len(rows)), min(SAMPLE_SIZE, len(rows)))
    return [
        {"entry_key": rows[i][10], "language": rows[i][0], "form": rows[i][2], "gloss": rows[i][3],
         "phonemic": rows[i][5], "notes": rows[i][6], "etymology": rows[i][9], "tags": rows[i][14],
         "variant_of": rows[i][11], "source_record": by_key[rows[i][10]].get("_text") or by_key[rows[i][10]]["raw"]}
        for i in sorted(picked)
    ]


def write_jsonl(path: Path, items) -> None:
    """One JSON object to a line; keys that start with ``_`` are for the review sample only."""
    with path.open("w", encoding="utf-8") as stream:
        for item in items:
            item = {key: value for key, value in item.items() if not key.startswith("_")}
            stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def finish(stem: str, here: Path, name: str, rows: list[list[str]], audit: list[dict], *,
           seed: int, inputs: dict, install: bool, elsewhere=frozenset()) -> dict:
    """Validate, then write ``<stem>.csv`` plus ``<name>-{audit.jsonl,manifest.json,sample.json}``."""
    repeats = fold(rows, audit)
    linked = link(rows)
    check_rows(rows, audit, elsewhere)
    summary = {
        "stem": stem,
        "inputs": inputs,
        "source_records": len(audit),
        "installed_rows": len(rows),
        "record_status": dict(sorted(Counter(item["status"] for item in audit).items())),
        "rows_by_language": dict(sorted(Counter(item[0] for item in rows).items())),
        "rows_by_source": dict(sorted(Counter(item[7].split("[", 1)[0] for item in rows).items())),
        "linked_rows": linked,
        "repeated_words": repeats,
        "variant_rows": sum(bool(item[11]) for item in rows),
        "uncertain_rows": sum("uncertain" in item[14].split() for item in rows),
        "sample_seed": seed,
    }
    if install:
        with (FORMS / f"{stem}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)
        write_jsonl(here / f"{name}-audit.jsonl", audit)
        (here / f"{name}-manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        (here / f"{name}-sample.json").write_text(
            json.dumps(sample(rows, audit, seed), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return summary


def arguments(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--install", action="store_true",
                        help="write the canonical source CSV, audit, manifest and sample")
    return parser.parse_args()
