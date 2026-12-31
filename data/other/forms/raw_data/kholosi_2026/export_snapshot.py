"""Copy the words of the Kholosi Living Dictionary out of its public SQLite snapshot.

    python3 -I export_snapshot.py kholosi.db.gz living-dictionary.csv

The snapshot comes from https://snapshots.livingdictionaries.app/dictionaries/kholosi.db.gz.
Every entry has one sense, so the entry ID identifies both. The speaker's record and the
administrative columns stay behind.
"""

from __future__ import annotations

import csv
import gzip
import json
import sqlite3
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HEAD = ["Entry", "Lexeme", "Phonetic", "English", "Persian", "Part_Of_Speech", "Noun_Class", "Plural",
        "Morphology", "Interlinear", "Notes", "Labels", "Sentence", "Sentence_English"]


def text(value: str | None, *names: str) -> str:
    """The value of a JSON field in the first of these languages that it has."""
    value = json.loads(value) if value else {}
    return next((value[name] for name in names if value.get(name)), "")


def export(snapshot: Path) -> list[list[str]]:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "dictionary.sqlite"
        path.write_bytes(gzip.decompress(snapshot.read_bytes()))
        database = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        database.row_factory = sqlite3.Row
        if database.execute("select value from db_metadata where key = 'dictionary_id'").fetchone()[0] != "kholosi":
            raise ValueError(f"{snapshot} is not the Kholosi dictionary")
        labels, sentences = defaultdict(list), defaultdict(list)
        for row in database.execute("select entry_id, name from entry_dialects join dialects "
                                    "on dialects.id = dialect_id order by entry_id, name"):
            labels[row["entry_id"]].append(text(row["name"], "default"))
        for row in database.execute("select sense_id, text, translation from senses_in_sentences "
                                    "join sentences on sentences.id = sentence_id order by sentence_id"):
            sentences[row["sense_id"]].append((text(row["text"], "default"), text(row["translation"], "en")))
        rows = []
        for row in database.execute("select entries.*, senses.id as sense, glosses, parts_of_speech, noun_class, "
                                    "plural_form from entries join senses on entry_id = entries.id order by entries.id"):
            examples = sentences[row["sense"]] or [("", "")]
            if len(examples) > 1:
                raise ValueError(f"{row['id']}: more than one sentence")
            rows.append([row["id"], text(row["lexeme"], "default"), row["phonetic"] or "", text(row["glosses"], "en"),
                         text(row["glosses"], "fa"), " ".join(json.loads(row["parts_of_speech"] or "[]")),
                         row["noun_class"] or "", text(row["plural_form"], "default"), row["morphology"] or "",
                         row["interlinearization"] or "", text(row["notes"], "default"),
                         "; ".join(labels[row["id"]]), *examples[0]])
        database.close()
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("an entry has more than one sense")
    return rows


if __name__ == "__main__":
    table = export(Path(sys.argv[1]))
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([HEAD, *table])
    print(len(table), "entries")
