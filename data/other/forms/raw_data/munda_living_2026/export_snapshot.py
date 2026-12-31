#!/usr/bin/env python3
"""Cut the lexical fields of one Living Dictionary out of its public SQLite snapshot.

    python3 -I export_snapshot.py <name> <dictionary.db.gz> <entries.jsonl.gz>

The snapshots come from https://snapshots.livingdictionaries.app/dictionaries/<name>.db.gz.  Only
the fields the importer reads are kept; sentences, speakers, media and administrative columns stay
behind.  Every entry of these dictionaries has exactly one sense, so the entry ID identifies both.
The output is byte-for-byte reproducible from the same snapshot.
"""

from __future__ import annotations

import gzip
import json
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ENTRY = ("phonetic", "interlinearization", "morphology")
ENTRY_JSON = ("lexeme", "notes", "scientific_names")
SENSE_JSON = ("glosses", "parts_of_speech", "semantic_domains", "write_in_semantic_domains")


def export(name: str, snapshot: Path) -> list[dict]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "dictionary.sqlite"
        path.write_bytes(gzip.decompress(snapshot.read_bytes()))
        database = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        database.row_factory = sqlite3.Row
        if database.execute("select value from db_metadata where key = 'dictionary_id'").fetchone()[0] != name:
            raise ValueError(f"{snapshot} is not the {name} dictionary")
        dialects = {row["id"]: json.loads(row["name"])["default"] for row in database.execute("select * from dialects")}
        spoken = defaultdict(list)
        for row in database.execute("select * from entry_dialects order by entry_id, dialect_id"):
            spoken[row["entry_id"]].append(dialects[row["dialect_id"]])
        items = []
        for row in database.execute("select e.*, s.glosses, s.parts_of_speech, s.semantic_domains, "
                                    "s.write_in_semantic_domains from entries e join senses s on s.entry_id = e.id "
                                    "order by e.id"):
            item = {"id": row["id"]}
            item.update({field: json.loads(row[field]) for field in ENTRY_JSON + SENSE_JSON if row[field]})
            item.update({field: row[field] for field in ENTRY if row[field]})
            item["dialects"] = spoken.get(row["id"], [])
            items.append({key: value for key, value in item.items() if value not in ([], {}, "")})
        database.close()
    if len({item["id"] for item in items}) != len(items):
        raise ValueError(f"{name}: an entry has more than one sense")
    return items


if __name__ == "__main__":
    dictionary, source, target = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    lines = "".join(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                    for item in export(dictionary, source))
    with target.open("wb") as stream, gzip.GzipFile("", "wb", 9, stream, mtime=0) as packed:
        packed.write(lines.encode())
    print(f"{dictionary}: {lines.count(chr(10))} entries, {target.stat().st_size} bytes")
