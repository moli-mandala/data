"""What the books on the dialects of Sindhi share: words typed from the page, each with a reading.

``words.tsv`` beside an importer has one line for each form:

Number       page and place on it, the end of the word's key
Variant_Of   Number of the main form, for a second form of the same word
Page         the pages that have the word
Printed      the word as the book spells it
Reading      the word in Latin letters; every nasal before a stop is still written n
Vowels       "guessed" where the book leaves out short vowels that no other source supplies
Meaning      a short rendering in English
Class        word class, gender and number with the tags of cldf/tags.csv, or "phrase"
Speakers     whom the book names as the speakers, separated by commas
Note         a remark
"""

from __future__ import annotations

import re
from pathlib import Path

from sindh_sources import row, tabbed

GUESSED = "The book does not show the short vowels, so they are a guess."
# Sindhi writes every nasal before a stop with the letter n; it is spoken at the place of that stop.
# An h after l, ṛ, n or m is the breath of that sound, as in the one Sindhi letter for bʰ.
PLACES = (("k g ɠ", "ŋ"), ("c j ʄ", "ñ"), ("ṭ ḍ ᶑ", "ṇ"), ("p b ɓ", "m"))


def spoken(reading: str) -> str:
    for stops, nasal in PLACES:
        reading = re.sub(f"n(?=[{stops.replace(' ', '')}])", nasal, reading)
    return re.sub(r"(?<=[lṛnm])h", "ʰ", reading)


def typed_words(path: Path, source: str, people: dict[str, tuple[str, str, str]]) -> tuple[list[list[str]], list[dict]]:
    """The rows of a book, and what became of each of its words.

    ``people`` gives for each name in Speakers its language in Jambu, the tag of its dialect, and
    what neither of them says.
    """
    rows: list[list[str]] = []
    audit: dict[str, dict] = {}
    words = {line["Number"]: line for line in tabbed(path)}
    for number, line in words.items():
        first = words.get(line["Variant_Of"], line)
        key = f"{source}:{number}"
        speakers = [people[name] for name in line["Speakers"].split(", ")]
        (language,) = {name for name, _, _ in speakers}
        classes = [] if line["Class"] == "phrase" else line["Class"].split()
        rows.append(row(
            language, spoken(line["Reading"]), line["Meaning"],
            ";".join(f"{source}[p. {page}]" for page in line["Page"].split()), key, native=line["Printed"],
            notes=" ".join(filter(None, [*(note for _, _, note in speakers), line["Note"], GUESSED * bool(line["Vowels"])])),
            variant_of=f"{source}:{line['Variant_Of']}" if line["Variant_Of"] else "",
            tags=[*classes, *["multiword-expression"] * (" " in line["Reading"]),
                  *dict.fromkeys(dialect for _, dialect, _ in speakers if dialect)]))
        item = audit.setdefault(first["Number"], {"record": f"{source}:{first['Number']}", "raw": "",
                                                  "status": "ingested", "keys": []})
        item["raw"] = " | ".join(filter(None, [item["raw"], line["Printed"], line["Reading"], line["Meaning"]]))
        item["keys"].append(key)
    return rows, list(audit.values())
