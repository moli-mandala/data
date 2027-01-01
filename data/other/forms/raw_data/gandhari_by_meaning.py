#!/usr/bin/env python3
"""Install the articles of the Gandhari dictionary that its importer leaves out although Turner has the word.

``gandhari_org.py`` links an article only if its Sanskrit word is spelled like exactly one headword of the CDIAL.
So it leaves out homonyms, every word with Sanskrit e or o (deva, eka, loka), because Turner writes ē and ō, and words
that he has under another form: gauḥ under gṓ, and participles, gerundives, passives and causatives under their verb.
``20270101-gandhari-by-meaning-choices.csv`` names Turner's entry for each such article, chosen by meaning, or says
why the article stays out. Everything else in a row comes from the audit file of the pinned snapshot.

    uv run python data/other/forms/raw_data/gandhari_by_meaning.py --install
"""

from __future__ import annotations

import argparse
import csv
import io
import re
from pathlib import Path

RAW = Path(__file__).resolve().parent
AUDIT = RAW / "20260805-gandhari-org-audit.csv"
CHOICES = RAW / "20270101-gandhari-by-meaning-choices.csv"
OUTPUT = RAW.parent / "20270101-gandhari-by-meaning.csv"

SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
#: The one article without a printed word class.
TAGS = {"7199": "verb"}


def table(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def etymology(text: str, articles: dict[str, dict[str, str]]) -> str:
    """Writes out the words that an article refers to by number: ``#435`` is the article ``eka``.

    Numbers of the site's bibliography (``bib:688: 769``) are left out, because the snapshot has no titles."""
    def word(match: re.Match[str]) -> str:
        article = articles[match[1]]
        return article["Homograph"].translate(SUPERSCRIPT) + article["Lemma"]

    return re.sub(r"#(\d+)", word, re.sub(r"; bib:[^;)]*", "", text))


def rows() -> list[list[str]]:
    articles = {article["Gandhari_ID"]: article for article in table(AUDIT)}
    installed = []
    for choice in table(CHOICES):
        article = articles[choice["Gandhari_ID"]]
        if article["Lemma"] != choice["Lemma"] or article["Status"] == "matched":
            raise ValueError(f"article {choice['Gandhari_ID']} is not the left-out {choice['Lemma']}")
        if choice["CDIAL_ID"]:
            installed.append([
                "Dhp", choice["CDIAL_ID"], article["Lemma"], article["Gloss"], article["Native"], article["Phonetic"],
                "", article["Source_Citation"], "", etymology(article["Etymology_Raw"], articles), article["Entry_Key"],
                "", "", "", article["Tags"] or TAGS[article["Gandhari_ID"]],
            ])
    return installed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install", action="store_true", help=f"write {OUTPUT.name}")
    args = parser.parse_args()
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows())
    if args.install:
        OUTPUT.write_text(text.getvalue(), encoding="utf-8")
    elif OUTPUT.read_text(encoding="utf-8") != text.getvalue():
        raise SystemExit(f"{OUTPUT.name} differs from what this script makes; run it with --install")


if __name__ == "__main__":
    main()
