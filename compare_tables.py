#!/usr/bin/env python3
"""Say in a few lines of Markdown what a rebuild changed in the compiled tables.

    uv run python compare_tables.py OLD_CLDF NEW_CLDF

The largest tables are in Git LFS, so GitHub shows no differences for them. The workflow
rebuild-tables.yml puts this text into its pull request instead.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter
from pathlib import Path

LINKS = {"reflex": "Inherited from an older word", "borrowed": "Borrowed from another word",
         "variant": "Variant of another word", "derived": "Derived from another word",
         "component": "Part of a compound"}
SHOWN = 40


def rows(path: Path):
    csv.field_size_limit(10**9)
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def language_names(cldf: Path) -> dict[str, str]:
    return {row["ID"]: row["Name"] for row in rows(cldf / "languages.csv")}


def read(cldf: Path):
    words, languages, sources, links = {}, Counter(), Counter(), Counter()
    for row in rows(cldf / "forms.csv"):
        words[row["ID"]] = (row["Language_ID"], row["Form"], row["Gloss"], row["Source"])
        languages[row["Language_ID"]] += 1
        cited = re.sub(r"\[.*?\]", "", row["Source"]).split(";")
        sources.update({source.strip() for source in cited} - {""})
    for row in rows(cldf / "edges.csv"):
        if row["Rank"] == "1":
            links[row["Kind"]] += 1
    return words, languages, sources, links


def changes(title: str, old: Counter, new: Counter, names: dict[str, str]) -> list[str]:
    """A table of the counts that differ, largest difference first."""
    changed = sorted((key for key in old | new if old[key] != new[key]),
                     key=lambda key: (-abs(new[key] - old[key]), key))
    if not changed:
        return []
    lines = ["", f"| {title} | Before | Now |", "|---|---:|---:|"]
    lines += [f"| {names.get(key, key)}{'' if old[key] else ' (new)'} | {old[key]:,} | {new[key]:,} |"
              for key in changed[:SHOWN]]
    if len(changed) > SHOWN:
        lines.append(f"| … and {len(changed) - SHOWN:,} more | | |")
    return lines


def listed(ids: set[str], words: dict[str, tuple], names: dict[str, str]) -> str:
    """Language, form and ID of these words, the first of them if there are many."""
    texts = sorted(f"{names.get(words[key][0], words[key][0])} {words[key][1]} `{key}`".replace("*", "\\*")
                   for key in ids)
    return ", ".join(texts[:SHOWN]) + (" …" if len(texts) > SHOWN else "")


def report(before: Path, after: Path) -> str:
    old_words, old_languages, old_sources, old_links = read(before)
    new_words, new_languages, new_sources, new_links = read(after)
    names = language_names(before) | language_names(after)
    lines = ["| | Before | Now |", "|---|---:|---:|",
             f"| Words and entries | {len(old_words):,} | {len(new_words):,} |",
             f"| Languages | {len(old_languages):,} | {len(new_languages):,} |",
             f"| Cited sources | {len(old_sources):,} | {len(new_sources):,} |"]
    lines += [f"| {LINKS.get(kind, kind)} | {old_links[kind]:,} | {new_links[kind]:,} |"
              for kind in sorted(old_links | new_links, key=lambda kind: -new_links[kind])]
    lines += changes("Words by source", old_sources, new_sources, {})
    lines += changes("Words by language", old_languages, new_languages, names)

    # A link to a word of the site keeps working if its ID still exists or is an alias of another.
    lost = old_words.keys() - new_words.keys() - {row["Legacy_ID"] for row in rows(after / "form-id-aliases.csv")}
    if lost:
        lines += ["", f"**Words whose ID is gone, so that links to them break ({len(lost):,}):** "
                  + listed(lost, old_words, names)]
    else:
        lines += ["", "Every ID that existed before still leads to a word."]

    # An ID must not pass from one word to another: links to it would silently show the wrong word.
    arrived = {word for key, word in new_words.items() if old_words.get(key) != word}
    moved = {key for key, word in old_words.items() if new_words.get(key, word) != word and word in arrived}
    if moved:
        lines += ["", f"**Words whose ID now belongs to another word ({len(moved):,}):** "
                  + listed(moved, old_words, names)]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(report(Path(sys.argv[1]), Path(sys.argv[2])), end="")
