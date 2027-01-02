#!/usr/bin/env python3
"""Jambu's own cognate sets: words that belong together and that no entry of Turner's dictionary or of the DEDR covers.

``data/cognate-sets/README.md`` has the rules, and explains the two files of each batch: ``<batch>.csv`` has one row for
each set, ``<batch>-words.csv`` the links of its words.  The build reads both as they are:

* ``unify_cldf.py`` makes an entry of each set, under its number (``entries``);
* ``make_cldf.py`` puts the reason for the set on the page of the entry (``texts``);
* ``etymology_assignments.py`` reads the links together with those in the other sidecars (``word_files``);
* ``assign_form_ids.py`` leads the number of a merged set to the entry that its words went to (``merged``).

The links may also lead to the older sets outside Turner and the DEDR, which have an address (``f_…``) and no number.

    uv run python cognate_sets.py      # are the files sound?
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "data/cognate-sets"
WORDS = "-words.csv"
FIELDS = ["ID", "Language_ID", "Word", "Word_Language", "Form", "Decision", "Gloss", "Source", "Reason", "Merged_Into"]
NUMBER = re.compile(r"j[1-9]\d*")
STAR = re.compile(r"(?<!\\)\*")
DECISIONS = {"", "accepted", "rejected"}
LANGUAGES = {"Indo-Aryan", "PDr"}
SANSKRIT = "Sk"
# Tags of the headword. The app and the sound laws take every other head for an old form.
OLD_FORM = "jambu-reconstruction"
CITED_WORD = "not-reconstructed"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def word_files() -> list[Path]:
    return sorted(FOLDER.glob(f"*{WORDS}"))


def sets() -> list[dict]:
    """All sets by their numbers, also those whose words went to another entry."""
    rows = [row for path in sorted(FOLDER.glob("*.csv")) if not path.name.endswith(WORDS) for row in read(path)]
    return sorted(rows, key=lambda row: int(row["ID"][1:]))


def merged() -> dict[str, str]:
    """The entry that the words of a set went to, by the number of the set."""
    return {row["ID"]: row["Merged_Into"] for row in sets() if row["Merged_Into"]}


def live() -> list[dict]:
    return [row for row in sets() if not row["Merged_Into"]]


def entries() -> list[dict]:
    """The sets as rows of cldf/parameters.csv, with the tag that says what kind of word the head is."""
    rows = []
    for row in live():
        old = row["Decision"] == "accepted"
        rows.append({
            "ID": row["ID"], "Name": row["Form"] if old else row["Word"], "Language_ID": row["Language_ID"],
            "Description": row["Gloss"], "Source": row["Source"],
            "Tags": OLD_FORM if old else "" if row["Word_Language"] == SANSKRIT else CITED_WORD,
        })
    return rows


def texts() -> list[list]:
    """What the page of each set says about it, as rows of cldf/entry-texts.csv."""
    return [[row["ID"], 0, "etymology", "markdown", reason(row), row["Source"]] for row in live()]


def reason(row: dict) -> str:
    proposal = f"Proposed old form: *\\{row['Form']}*. " if row["Form"] and not row["Decision"] else ""
    return proposal + row["Reason"]


# ------------------------------------------------------------------------------------- the check


def table(name: str, ids: set[str]) -> list[dict]:
    """The rows of a table of cldf/ that begin with one of these. The tables are too long to take every row apart."""
    with (ROOT / "cldf" / name).open(encoding="utf-8", newline="") as handle:
        fields = next(csv.reader(handle))
        return [dict(zip(fields, next(csv.reader([line])))) for line in handle if line.partition(",")[0] in ids]


def replaced() -> list[str]:
    """Words whose link to something else ends with the next build. Often that is their base word, and should stay."""
    from etymology_assignments import ACCEPTED, read_assignments

    sets_of = {link["Form_ID"]: link["Etymon_ID"] for link in read_assignments(word_files())
               if link["Rank"] == "1" and link["Status"] in ACCEPTED}
    return [f"{edge['Child_ID']} leaves {edge['Parent_ID']} ({edge['Kind']}) for {sets_of[edge['Child_ID']]}"
            for edge in table("edges.csv", set(sets_of))
            if edge["Rank"] == "1" and edge["Parent_ID"] != sets_of[edge["Child_ID"]]]


def problems() -> list[str]:
    """Everything that is wrong with the files. The build would stop at some of it and pass over the rest."""
    from etymology_assignments import ACCEPTED, FIELDS as LINK_FIELDS, read_assignments

    found = []
    for path in sorted(FOLDER.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            columns = next(csv.reader(handle), [])
        is_words = path.name.endswith(WORDS)
        if columns != (LINK_FIELDS if is_words else FIELDS):
            return [f"{path.name}: the columns are {columns}"]
        other = path.with_name(path.name.removesuffix(WORDS) + ".csv" if is_words else path.stem + WORDS)
        if not other.exists():
            found.append(f"{path.name}: {other.name} is missing")

    bib = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))

    def unknown(source: str) -> list[str]:
        return [part for part in source.split(";") if part.partition("[")[0] not in bib]

    rows = sets()
    numbers = Counter(row["ID"] for row in rows)
    found += [f"{number}: given {count} times" for number, count in numbers.items() if count > 1]
    for row in rows:
        checks = {
            "no number like j12": not NUMBER.fullmatch(row["ID"]),
            "Language_ID is neither Indo-Aryan nor PDr": row["Language_ID"] not in LANGUAGES,
            "Word, Word_Language, Gloss, Source or Reason is empty":
                not all(row[column] for column in ("Word", "Word_Language", "Gloss", "Source", "Reason")),
            "the old form has no star": bool(row["Form"]) and not row["Form"].startswith("*"),
            f"no such decision: {row['Decision']}": row["Decision"] not in DECISIONS,
            "a decision without an old form": bool(row["Decision"]) and not row["Form"],
            f"not in cldf/sources.bib: {unknown(row['Source'])}": bool(unknown(row["Source"])),
            "a star * of the markdown in Reason has no partner": bool(len(STAR.findall(row["Reason"])) % 2),
            "merged into a set that is merged itself": row["Merged_Into"] in merged(),
        }
        found += [f"{row['ID']}: {text}" for text, wrong in checks.items() if wrong]

    links = read_assignments(word_files())
    targets = {row["Merged_Into"] or row["ID"] for row in rows}
    older = {link["Etymon_ID"] for link in links if link["Etymon_ID"].startswith("f_")}
    words = {row["ID"]: row for row in table("forms.csv", {link["Form_ID"] for link in links} | older)}
    targets |= {address for address in older if words.get(address, {}).get("Status") == "entry"}
    members = defaultdict(list)
    for link in links:
        word = words.get(link["Form_ID"])
        name = f"{link['Etymon_ID']}: {link['Form_ID']}"
        if link["Etymon_ID"] not in targets:
            found.append(f"{name} names no set")
        if not word:
            found.append(f"{name} is no word of the tables")
            continue
        label = f"{word['Language_ID']} {word['Original'] or word['Form']}"
        if not (link["Notes"] + " ").startswith(label + " "):
            found.append(f"{name} is {label}, and the note says {link['Notes']!r}")
        if unknown(link["Source"]) or not link["Source"]:
            found.append(f"{name}: not in cldf/sources.bib: {link['Source']!r}")
        if link["Rank"] == "1" and link["Status"] in ACCEPTED:
            members[link["Etymon_ID"]].append(word)

    here = {link["Form_ID"] for link in links}
    origins = Counter(link["Form_ID"] for link in read_assignments()
                      if link["Form_ID"] in here and link["Rank"] == "1" and link["Status"] in ACCEPTED
                      and link["Kind"] != "component")
    found += [f"{word}: {count} links of rank 1, and only the last one would count"
              for word, count in origins.items() if count > 1]

    for row in rows:
        if row["Merged_Into"]:
            continue
        languages = {word["Language_ID"] for word in members[row["ID"]]}
        if len(languages) < 2:
            found.append(f"{row['ID']}: words of {len(languages)} language(s)")
        if row["Word_Language"] != SANSKRIT and not any(
                (word["Language_ID"], word["Form"]) == (row["Word_Language"], row["Word"])
                for word in members[row["ID"]]):
            found.append(f"{row['ID']}: {row['Word_Language']} {row['Word']} heads the set and is none of its words")
    return found


def main() -> int:
    found = problems()
    print("\n".join(found) or f"{len(live())} sets, {sum(len(read(path)) for path in word_files())} words, all sound")
    for line in replaced():
        print(f"to look at: {line}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
