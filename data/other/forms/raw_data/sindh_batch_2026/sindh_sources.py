"""Shared helpers for the sources on Sindhi and its neighbours installed on 2026-12-31.

They are those of the Munda batch (``../munda_batch_2026/common.py``) with one addition: the origin
of the words.  ``links.csv`` beside each importer names the entry of Turner's Comparative Dictionary
(CDIAL) that holds a word, with the word that shows it; for a loan it names the lender and the reason:

Entry_Key       the word
Parameter_ID    address of the entry, with "?" where the link is uncertain; for a loan the entry of
                the source word, or nothing where Jambu has none
Same_Word       the word there, or in another dictionary, that shows it
Borrowed_From   the lender of a loan, with "?" where it is only probable
Why_Borrowed    the reason

A variant takes the origin of its main form and has no line of its own.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "munda_batch_2026"))

from common import (  # noqa: E402, F401
    FORMS, ROOT, arguments, check_rows, fold, read_jsonl, row, sample, sha256, squeeze, write_jsonl,
)

LINK_FIELDS = ["Entry_Key", "Parameter_ID", "Same_Word", "Borrowed_From", "Why_Borrowed"]


def table(path: Path, **options) -> list[dict]:
    """A comma-separated file with a header; no line may have too many or too few cells."""
    with path.open(encoding="utf-8", newline="") as stream:
        lines = list(csv.DictReader(stream, **options))
    if broken := [item for item in lines if None in item or None in item.values()]:
        raise ValueError(f"{path.name}: too many or too few columns in {broken[0]}")
    return lines


def tabbed(path: Path) -> list[dict]:
    """The same for a file with tabs, in which quotation marks are ordinary signs."""
    return table(path, delimiter="\t", quoting=csv.QUOTE_NONE)


def addresses() -> set[str]:
    """Every entry that a link may name: Turner's, those of DEDR, and those that other sources gave Jambu."""
    found: set[str] = set()
    for path in [ROOT / "data/cdial/params.csv", ROOT / "data/dedr/params.csv",
                 *sorted((ROOT / "data/other/params").glob("*.csv"))]:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            found |= {line[0] for line in csv.reader(handle) if line}
    return found


def origins(rows: list[list[str]], links: list[dict]) -> Counter:
    """Give each word its entry of Turner's dictionary, or its lender.

    An inherited word takes Turner's number, with the section where he has
    several forms (4147-3), or an entry of another work (d1159 is number 1159
    of the Dravidian Etymological Dictionary). A loan has its lender in
    Borrowed_From, with "?" if that is only probable, and takes the main number
    of an entry, the address of a source word (e50, n311) or nothing.
    """
    by_key = {item[10]: item for item in rows}
    known = addresses()
    count: Counter = Counter()
    for link in links:
        item, entry, lender = by_key.get(link["Entry_Key"]), link["Parameter_ID"], link["Borrowed_From"]
        if item is None or item[11] or item[1] or item[12]:
            raise ValueError(f"links.csv: no such word, a variant, or a second origin: {link}")
        doubt = (lender or entry).endswith("?")
        entry, lender = entry.removesuffix("?"), lender.removesuffix("?")
        number = re.fullmatch(r"(\d+[a-z]?)(-\d+[a-z]?)?", entry)
        if lender and number and number[2]:
            raise ValueError(f"links.csv: a loan takes the main number of an entry, not a section: {link}")
        if (number[1] if number else entry) not in known and (entry or not lender):
            raise ValueError(f"links.csv: no such entry: {link}")
        tags = item[14].split()
        if lender:
            item[12] = f"id:{entry}" if entry else ""
            tags += ["loanword", f"loan:{lender}"]
            item[9] = link["Why_Borrowed"] if not item[9] else f"{item[9]}; {link['Why_Borrowed']}"
        else:
            item[1] = entry
        item[14] = " ".join(dict.fromkeys(tags + ["uncertain"] * doubt))
        count["borrowed" if lender else "inherited"] += 1
    return count


def finish(stem: str, here: Path, name: str, rows: list[list[str]], audit: list[dict], *,
           seed: int, inputs: dict, install: bool) -> dict:
    """Validate, then write ``<stem>.csv`` plus ``<name>-{audit.jsonl,manifest.json,sample.json}``."""
    repeats = fold(rows, audit)
    check_rows(rows, audit)
    origin = origins(rows, table(here / "links.csv") if (here / "links.csv").exists() else [])
    summary = {
        "stem": stem,
        "inputs": inputs,
        "source_records": len(audit),
        "installed_rows": len(rows),
        "record_status": dict(sorted(Counter(item["status"] for item in audit).items())),
        "rows_by_language": dict(sorted(Counter(item[0] for item in rows).items())),
        "inherited": origin["inherited"],
        "borrowed": origin["borrowed"],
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
