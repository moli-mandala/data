"""The standard list of the Linguistic Survey of India: 241 words and sentences, numbered alike in every volume.

``survey-list.tsv`` holds the meaning and the grammar of each prompt, or why its answers are left out.
"""

from __future__ import annotations

import re
from pathlib import Path

from sindh_sources import row, tabbed

PROMPTS = {int(line["Item"]): line for line in tabbed(Path(__file__).with_name("survey-list.tsv"))}


def alternatives(item: int, printed: str) -> list[str]:
    """``Hū wayᵃ, ayᵃ, āhē`` gives three forms, each with its pronoun; a remark in braces is no form."""
    text = re.sub(r"\s*\{[^{}]*\}\s*", " ", printed).replace("(", "").replace(")", "").lower()
    forms = [form.strip() for form in re.split(r"[,;]", text) if form.strip()]
    if 156 <= item <= 167 or 179 <= item <= 216:
        subject = forms[0].split()[0]
        forms = [form if " " in form else f"{subject} {form}" for form in forms]
    return list(dict.fromkeys(forms))


def answers(item: int, lines: dict[int, dict], column: str) -> tuple[dict, list[str]]:
    """The forms of a cell with the prompt that explains them.

    Some prompts repeat an earlier one ("Mine" after "Of me"); of these only a form that the earlier one lacks counts.
    """
    prompt, forms = PROMPTS[item], alternatives(item, lines[item][column])
    if repeated := re.fullmatch(r"the same as item (\d+)", prompt["Not_Installed"]):
        first = int(repeated[1])
        known = alternatives(first, lines[first][column])
        if new := [form for form in forms if form not in known]:
            return PROMPTS[first], new
    return prompt, forms


def from_sentences(path: Path, varieties: dict, source: str, page, rows: list, audit: list) -> None:
    """Install the words that ``sentence-words.tsv`` takes out of the sentences; ``*`` marks the oblique case."""
    for line in tabbed(path):
        item = int(line["Item"])
        for variety, (language, dialect) in varieties.items():
            if not line[variety]:
                continue
            record = f"{source}:sentence:{item}:{line['Name']}:{variety.lower()}"
            keys = []
            for number, word in enumerate(line[variety].split("; "), 1):
                oblique = word.endswith("*")
                keys.append(record + (f":{number}" if number > 1 else ""))
                rows.append(row(language, word.rstrip("*"), line["Gloss"], f"{source}[p. {page(item, variety)}, item {item}]",
                                keys[-1], tags=[*line["Tags"].split(), "obl" if oblique else "", dialect]))
            audit.append({"record": record, "status": "ingested", "keys": keys, "raw": f"{line['Gloss']} | {line[variety]}"})
