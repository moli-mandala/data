"""The word lists of the two theses on Kachchhi (Rohra 1966, Neela 1977), typed into tables of the same shape.

words.tsv    one line for each printed entry: Page, Number (its place on the page), Form, the printed meaning,
             and how it is read: Gloss, Tags, Note, or the reason in Not_Installed.  In Form, ", " stands
             between two words of one entry and " ~ " between two forms of one word; in Gloss and Tags,
             " // " stands between two words of the same form.
grammar.tsv  function words and forms that stand only in the chapters on grammar
"""

from __future__ import annotations

from pathlib import Path

from sindh_sources import row, tabbed


def thesis_words(here: Path, source: str, dialect: str, printed: tuple[str, ...]) -> tuple[list, list]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    for line in tabbed(here / "words.tsv"):
        key = f"{source}:{line['Page']}:{line['Number']}"
        record = {"record": key, "raw": " | ".join(line[name] for name in printed if line[name])}
        if line["Not_Installed"]:
            audit.append({**record, "status": "not installed: " + line["Not_Installed"].split(":")[0]})
            continue
        keys: list[str] = []
        words = list(zip(line["Gloss"].split(" // "), line["Tags"].split(" // "), strict=True))
        for forms in line["Form"].split(", "):
            first: dict[int, str] = {}
            for form in forms.split(" ~ "):
                for word, (gloss, kind) in enumerate(words):
                    keys.append(key + (f":{len(keys) + 1}" if keys else ""))
                    rows.append(row("kcch", form, gloss, f"{source}[p. {line['Page']}]", keys[-1],
                                    notes=line["Note"], variant_of=first.get(word, ""),
                                    tags=[*kind.split(), "multiword-expression" if " " in form else "", dialect]))
                    first.setdefault(word, keys[-1])
        audit.append({**record, "status": "ingested", "keys": keys})
    for number, line in enumerate(tabbed(here / "grammar.tsv"), 1):
        key = f"{source}:grammar:{number}"
        pages = "pp" if "–" in line["Page"] else "p"
        rows.append(row("kcch", line["Form"], line["Gloss"], f"{source}[{pages}. {line['Page']}]", key,
                        notes=line["Note"], tags=[*line["Tags"].split(), dialect]))
        audit.append({"record": key, "status": "ingested", "keys": [key], "raw": f"{line['Form']} | {line['Gloss']}"})
    return rows, audit
