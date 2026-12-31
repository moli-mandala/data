"""Turn the PDF into records: one per printed entry, without the quoted verses and the commentary.

The records are committed (``records.jsonl.gz``) so that the rows can be rebuilt without the PDF. They
hold the headwords, brackets, labels, short definitions, and the address of every citation.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import gloss
import layout
import parse

HERE = Path(__file__).resolve().parent
RECORDS = HERE / "records.jsonl.gz"
PDF_SHA256 = "8010c6fcc59906cd22f7baf616eb131c449f078229a9eb13c9127565533034a2"
# "[Turner 2720: kanthā]", the only place where the dictionary cites an entry of Turner's
TURNER = re.compile(r"\bTurner \d+")
QUOTATION = re.compile("“[^”]{60,}”?")                        # another scholar's prose inside a bracket


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def table(name: str) -> list[dict[str, str]]:
    with open(HERE / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))


def address(entry: dict) -> str:
    return f"p{entry['page']:04d}:c{entry['column']}:e{entry['number']:02d}"


def join_lists(entries: list[dict]) -> list[dict]:
    """A list of headwords that runs over several lines ("गोबिंदं; गोबिंद; …;") is one entry."""
    out: list[dict] = []
    for entry in entries:
        if out and re.fullmatch(rf"(?:{layout.HEAD}[^{layout.HEAD_END}]+{layout.HEAD_END};\s*)+",
                                layout.marked(out[-1])):
            out[-1]["runs"] += entry["runs"]
        else:
            out.append(entry)
    return out


def split(text: str) -> list[tuple[str, str, list[dict], str]]:
    """[(head, kind, senses, homonym number of the next head)] for an entry."""
    out = []
    for head, content in parse.segments(parse.lex(text)):
        number, end = "", len(content)
        while end and content[end - 1][0] == "txt" and not content[end - 1][1].strip():
            end -= 1
        if end and content[end - 1][0] == "sup":
            number, content = content[end - 1][1], content[:end - 1]
        out.append(("".join(t[1] for t in head), head[0][0] if head else "", parse.senses(content), number))
    return out


def record(job: tuple[dict, list[tuple[str, str]]]) -> dict:
    entry, changes = job
    name, text = address(entry), layout.marked(entry)
    raw = layout.visible(text)
    for printed, read_as in changes:
        if text.count(layout.hidden(printed)) != 1:
            raise ValueError(f"{name}: correction does not apply exactly once: {printed}")
        text = text.replace(layout.hidden(printed), layout.hidden(read_as))
    text, notes = parse.repair(text)
    first, *forms = split(text)
    turner = TURNER.search(raw)
    return {
        "id": name, "chapter": entry["chapter"], "homonym": first[3], "note": turner.group() if turner else "",
        "sha256": hashlib.sha256(raw.encode()).hexdigest()[:16],
        "repairs": notes + ["corrected by hand"] * len(changes),
        "forms": [{"head": head.strip(), "kind": kind, "senses": [
            {"number": s["number"], "brackets": [QUOTATION.sub("“…”", b) for b in s["brackets"]],
             "pieces": gloss.read(s["text"], s["implicit"], "-" in head.strip("-")),
             "cites": s["cites"], "counts": s["counts"]} for s in senses]} for head, kind, senses, _ in forms]}


def records(entries: list[dict], processes: int = 4) -> list[dict]:
    changes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in table("corrections.tsv"):
        changes[row["Entry"]].append((row["Printed"], row["Read_As"]))
    entries = join_lists(entries)
    unknown = set(changes) - {address(e) for e in entries}
    if unknown:
        raise ValueError(f"corrections for entries that do not exist: {sorted(unknown)}")
    with Pool(processes) as pool:
        return pool.map(record, [(e, changes.get(address(e), [])) for e in entries], chunksize=200)


def read(path: Path, processes: int = 4) -> list[dict]:
    digest = sha256(path)
    if digest != PDF_SHA256:
        raise SystemExit(f"unexpected PDF SHA-256 {digest} for {path}")
    return records(layout.entries(layout.read_pages(path, processes=processes)), processes)


def _swap(records_: list[dict], change) -> list[dict]:
    """Style markers are readable tags in the file and private-use characters in memory."""
    return [r | {"forms": [f | {"senses": [s | {"brackets": [change(b) for b in s["brackets"]]}
                                           for s in f["senses"]]} for f in r["forms"]]} for r in records_]


def dump(records_: list[dict]) -> bytes:
    lines = (json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in _swap(records_, layout.visible))
    return gzip.compress(("\n".join(lines) + "\n").encode(), 9, mtime=0)


def load(path: Path = RECORDS) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return _swap([json.loads(line) for line in handle], layout.hidden)
