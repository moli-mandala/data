#!/usr/bin/env python3
"""Jambu's own cognate sets: words that belong together and that no entry of Turner's dictionary or of the DEDR covers.

``data/cognate-sets/README.md`` has the rules, and explains the two files of each batch: ``<batch>.csv`` has one row for
each set, ``<batch>-words.csv`` the links of its words.  The build reads both as they are:

* ``unify_cldf.py`` makes an entry of each set, under its number (``entries``);
* ``make_cldf.py`` puts the reason for the set on the page of the entry (``texts``);
* ``etymology_assignments.py`` reads the links together with those in the other sidecars (``word_files``), and they
  count before those;
* ``assign_form_ids.py`` leads the number of a merged set to the entry that its words went to (``merged``).

The links may also lead to the older sets outside Turner and the DEDR, which have an address (``f_…``) and no number.

``moved-words.csv`` belongs to no batch. It has the words that Jambu puts somewhere else than their source does: into
another entry of Turner or the DEDR, or to the word that was lent.

    uv run python cognate_sets.py      # are the files sound?
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent
FOLDER = ROOT / "data/cognate-sets"
WORDS = "-words.csv"
MOVED = "moved-words.csv"
FIELDS = ["ID", "Language_ID", "Word", "Word_Language", "Form", "Stage", "Decision", "Gloss", "Source", "Reason",
          "Merged_Into"]
NUMBER = re.compile(r"j[1-9]\d*")
STAR = re.compile(r"(?<!\\)\*")
DECISIONS = {"", "accepted", "rejected"}
LANGUAGES = {"Indo-Aryan", "PDr"}
STAGES = {"OIA": "Old Indo-Aryan", "MIA": "Middle Indo-Aryan"}
# Languages whose words can be the ancestor of a set as they are: the name and the stage.
OLD_LANGUAGES = {"Sk": ("Sanskrit", "OIA"), "Pa": ("Pali", "MIA"), "Pk": ("Prakrit", "MIA")}
SANSKRIT = "Sk"
# The letters of an Indo-Aryan ancestor, as in the headwords from Turner: ŋ, ḣ and r̩ are Jambu's ṅ, ḥ and r̥.
ANCESTOR = re.compile("[*]?(?:[aāiīuūēōïüáíúḗṓ]\u0301?|[rŕ]̩̄?|l̩|[kgcjṭḍtdpblmnṇ]ʰ?|[ŋñyrḷvśṣshḣṁ])+")
# Tags of the headword. The app and the sound laws take every other head for an old form.
RECONSTRUCTION = "jambu-reconstruction"
CITED_WORD = "not-reconstructed"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def word_files() -> list[Path]:
    """Every file of links: the words of the sets, and the words that move."""
    return sorted(FOLDER.glob(f"*{WORDS}"))


def set_files() -> list[Path]:
    return [path for path in word_files() if path.name != MOVED]


def sets() -> list[dict]:
    """All sets by their numbers, also those whose words went to another entry."""
    rows = [row for path in sorted(FOLDER.glob("*.csv")) if not path.name.endswith(WORDS) for row in read(path)]
    return sorted(rows, key=lambda row: int(row["ID"][1:]))


def merged() -> dict[str, str]:
    """The entry that the words of a set went to, by the number of the set."""
    return {row["ID"]: row["Merged_Into"] for row in sets() if row["Merged_Into"]}


def live() -> list[dict]:
    return [row for row in sets() if not row["Merged_Into"]]


def has_ancestor(row: dict) -> bool:
    return bool(row["Form"]) and row["Decision"] != "rejected"


def head(row: dict) -> tuple[str, str]:
    """The headword of a set, and the tag that says what kind of word it is."""
    if has_ancestor(row):
        return row["Form"], RECONSTRUCTION if row["Form"].startswith("*") else ""
    return row["Word"], CITED_WORD


def entries() -> list[dict]:
    """The sets as rows of cldf/parameters.csv."""
    return [{"ID": row["ID"], "Name": head(row)[0], "Language_ID": row["Language_ID"],
             "Description": row["Gloss"], "Source": row["Source"], "Tags": head(row)[1]} for row in live()]


def texts() -> list[list]:
    """What the page of each set says about it, as rows of cldf/entry-texts.csv."""
    return [[row["ID"], 0, "etymology", "markdown", reason(row), row["Source"]] for row in live()]


def reason(row: dict) -> str:
    """The reason for the set, which begins with the stage of its ancestor."""
    if not has_ancestor(row) or not row["Stage"]:
        return row["Reason"]
    if row["Form"].startswith("*"):
        return f"Reconstructed for {STAGES[row['Stage']]} with Jambu's sound laws. {row['Reason']}"
    return f"Attested in {OLD_LANGUAGES[row['Word_Language']][0]}. {row['Reason']}"


# ------------------------------------------------------------------------------------- the check


def table(name: str, ids: set[str]) -> list[dict]:
    """The rows of a table of cldf/ that begin with one of these. The tables are too long to take every row apart."""
    with (ROOT / "cldf" / name).open(encoding="utf-8", newline="") as handle:
        fields = next(csv.reader(handle))
        return [dict(zip(fields, next(csv.reader([line])))) for line in handle if line.partition(",")[0] in ids]


def label(word: dict) -> str:
    """A word as the note of its link names it."""
    return f"{word['Language_ID']} {word['Original'] or word['Form']}"


def in_the_sources(ids: set[str]) -> dict[str, dict]:
    """These words as the files of their sources have them now. The tables lack what came in or was corrected since the last rebuild.

    The registry has the key of every word of the tables. The address of a new word follows from its key and its row, and
    that of a new source word of a loan from its name and content (``assign_form_ids.py``). A word without a key that was
    respelled is in the lists of respellings. Jambu's spelling of a word comes from the build, so ``Form`` is empty.
    """
    from assign_form_ids import RESPELLINGS, fingerprint, mint_id
    from source_files import legacy_prefix_files

    with (ROOT / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        fields = next(csv.reader(handle))
        known = [dict(zip(fields, next(csv.reader([line])))) for line in handle if line.partition(",")[0] in ids]
    address_of = {row["Source_Key"]: row["Form_ID"] for row in known if row["Source_Key"]}
    found = {}

    def add(address: str, language: str, original: str) -> None:
        if address in ids:
            found[address] = {"ID": address, "Language_ID": language, "Form": "", "Original": original, "Status": ""}

    language_of = {row["Form_ID"]: row["Language_ID"] for row in known}
    for path in RESPELLINGS:
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["Original"]:
                    add(row["Form_ID"], row.get("Language_ID") or language_of.get(row["Form_ID"], ""), row["Original"])
    for path in sorted((ROOT / "data/other/params").glob("*-donors.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for name, language, original, gloss, source in (row[:5] for row in csv.reader(handle) if len(row) > 4):
                content = {"Source": source, "Language_ID": language, "Form": original, "Gloss": gloss}
                add(mint_id(fingerprint(content), name, set()), language, original)
    prefix_of = {file: prefix for prefix, file in legacy_prefix_files(ROOT).items()}
    for path in sorted((ROOT / "data/other/forms").glob("*.csv"), reverse=True):  # the newest first
        if len(found) == len(ids):
            break
        prefix = prefix_of.get(path.relative_to(ROOT).as_posix(), path.stem)
        with path.open(encoding="utf-8", newline="") as handle:
            for number, row in enumerate(csv.reader(handle)):
                key = row[10] if len(row) > 10 else ""
                if key:
                    add(address_of.get(key) or mint_id(fingerprint({}, key), f"{prefix}-{number}", set()), row[0], row[2])
    return found


def spellings(words: set[str]) -> dict[str, list[dict]]:
    """The spelling variants of these words. They hang on their word, and not on the set."""
    with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
        links = (line.split(",", 3)[:3] for line in handle)
        word_of = {child: word for child, word, kind in links if kind == "variant" and word in words}
    found = defaultdict(list)
    for variant in table("forms.csv", set(word_of)):
        found[word_of[variant["ID"]]].append(variant)
    return found


def leads(row: dict, words: list[dict]) -> bool:
    """Is the word that the row of a set names among these? One that no build has seen yet has to have its language alone."""
    return any(word["Language_ID"] == row["Word_Language"] and word["Form"] in (row["Word"], "") for word in words)


def named(text: str) -> str:
    """The word that a note names, without accents and other marks and without further spellings after a semicolon.

    A source may correct those, and the note still names its word."""
    letters = unicodedata.normalize("NFD", text.partition(";")[0].strip())
    return "".join(letter for letter in letters if not unicodedata.combining(letter)) + " "


def replaced() -> list[str]:
    """Words whose link to something else ends with the next build. Often that is their base word, and should stay."""
    from etymology_assignments import ACCEPTED, read_assignments

    sets_of = {link["Form_ID"]: link["Etymon_ID"] for link in read_assignments(set_files())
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
        if path.name != MOVED and not other.exists():
            found.append(f"{path.name}: {other.name} is missing")

    bib = set(re.findall(r"^@\w+\{([^,]+),", (ROOT / "cldf/sources.bib").read_text(encoding="utf-8"), re.M))

    def unknown(source: str) -> list[str]:
        return [part for part in source.split(";") if part.partition("[")[0] not in bib]

    rows = sets()
    numbers = Counter(row["ID"] for row in rows)
    found += [f"{number}: given {count} times" for number, count in numbers.items() if count > 1]
    for row in rows:
        starred = row["Form"].startswith("*")
        attested = OLD_LANGUAGES.get(row["Word_Language"], ("", ""))[1]
        indo_aryan = row["Language_ID"] == "Indo-Aryan"
        checks = {
            "no number like j12": not NUMBER.fullmatch(row["ID"]),
            "Language_ID is neither Indo-Aryan nor PDr": row["Language_ID"] not in LANGUAGES,
            "Word, Word_Language, Gloss, Source or Reason is empty":
                not all(row[column] for column in ("Word", "Word_Language", "Gloss", "Source", "Reason")),
            "Form without a star is no attested word, as Word and Word_Language name it":
                bool(row["Form"]) and not starred and not (row["Form"] == row["Word"] and row["Stage"] == attested),
            "Stage is OIA or MIA exactly where an Indo-Aryan set has a Form":
                row["Stage"] not in (STAGES if row["Form"] and indo_aryan else {""}),
            f"letters that Jambu does not use: {row['Form']}": indo_aryan and bool(row["Form"])
                and not ANCESTOR.fullmatch(unicodedata.normalize("NFC", row["Form"])),
            f"no such decision: {row['Decision']}": row["Decision"] not in DECISIONS,
            "a decision without a Form": bool(row["Decision"]) and not row["Form"],
            f"not in cldf/sources.bib: {unknown(row['Source'])}": bool(unknown(row["Source"])),
            "a star * of the markdown in Reason has no partner": bool(len(STAR.findall(row["Reason"])) % 2),
            "merged into a set that is merged itself": row["Merged_Into"] in merged(),
        }
        found += [f"{row['ID']}: {text}" for text, wrong in checks.items() if wrong]

    links = read_assignments(set_files())
    targets = {row["Merged_Into"] or row["ID"] for row in rows}
    older = {link["Etymon_ID"] for link in links if link["Etymon_ID"].startswith("f_")}
    words = {row["ID"]: row for row in table("forms.csv", {link["Form_ID"] for link in links} | older)}
    targets |= {address for address in older if words.get(address, {}).get("Status") == "entry"}

    def says(link: dict, word: dict | None) -> bool:
        return bool(word) and named(link["Notes"]).startswith(named(label(word)))

    doubtful = {link["Form_ID"] for link in links if not says(link, words.get(link["Form_ID"]))}
    later = in_the_sources(doubtful) if doubtful else {}
    members = defaultdict(list)
    for link in links:
        versions = [rows[link["Form_ID"]] for rows in (words, later) if link["Form_ID"] in rows]
        name = f"{link['Etymon_ID']}: {link['Form_ID']}"
        if link["Etymon_ID"] not in targets:
            found.append(f"{name} names no set")
        if not versions:
            found.append(f"{name} is no word of the tables")
            continue
        if not any(says(link, word) for word in versions):
            found.append(f"{name} is {label(versions[-1])}, and the note says {link['Notes']!r}")
        if unknown(link["Source"]) or not link["Source"]:
            found.append(f"{name}: not in cldf/sources.bib: {link['Source']!r}")
        if link["Rank"] == "1" and link["Status"] in ACCEPTED:
            members[link["Etymon_ID"]] += versions

    found += moved_problems(unknown)
    origins = Counter(link["Form_ID"] for link in read_assignments(word_files())
                      if link["Rank"] == "1" and link["Kind"] != "component")
    found += [f"{word}: {count} links of rank 1, and only the last one would count"
              for word, count in origins.items() if count > 1]

    for row in live():
        languages = {word["Language_ID"] for word in members[row["ID"]]}
        if len(languages) < 2:
            found.append(f"{row['ID']}: words of {len(languages)} language(s)")
    strangers = [row for row in live() if row["Word_Language"] != SANSKRIT and not leads(row, members[row["ID"]])]
    variants = spellings({word["ID"] for row in strangers for word in members[row["ID"]]}) if strangers else {}
    found += [f"{row['ID']}: {row['Word_Language']} {row['Word']} is none of the words of the set" for row in strangers
              if not any(leads(row, variants.get(word["ID"], [])) for word in members[row["ID"]])]
    return found


def moved_problems(unknown: Callable[[str], list[str]]) -> list[str]:
    """What is wrong with the file of the words that move.

    The note of each link names the word, in the spelling of its source or of Jambu. A word that came in after the last
    rebuild is not in the tables yet, and the next build stops if there is none under its address.
    """
    from etymology_assignments import read_assignments

    links = read_assignments([FOLDER / MOVED])
    words = {row["ID"]: row for row in table("forms.csv", {link["Form_ID"] for link in links})}
    settled = {link["Form_ID"] for link in read_assignments(word_files()) if link["Rank"] == "1"}
    found = []
    for link in links:
        name = f"{link['Form_ID']} to {link['Etymon_ID']}"
        if word := words.get(link["Form_ID"]):
            spellings_of = [f"{word['Language_ID']} {word[column]}" for column in ("Form", "Original") if word[column]]
            if not any(named(link["Notes"]).startswith(named(spelling)) for spelling in spellings_of):
                found.append(f"{name}: this is {spellings_of[0]}, and the note says {link['Notes']!r}")
        if unknown(link["Source"]) or not link["Source"]:
            found.append(f"{name}: not in cldf/sources.bib: {link['Source']!r}")
        if link["Form_ID"] not in settled:
            found.append(f"{name}: a second origin, and no file here names the first one")
    return found


def main() -> int:
    found = problems()
    words, moved = (len({row["Form_ID"] for path in files for row in read(path)})
                    for files in (set_files(), FOLDER.glob(MOVED)))
    print("\n".join(found) or f"{len(live())} sets of {words} words, and {moved} words that move, all sound")
    for line in replaced():
        print(f"to look at: {line}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
