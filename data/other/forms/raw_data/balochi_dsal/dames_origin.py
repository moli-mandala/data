"""What Dames says of the origin of a word, as a list of languages and words."""
from __future__ import annotations

import re

NAMES = {
    "P": "Persian", "Per": "Persian", "Persian": "Persian", "Si": "Sindhi", "Sī": "Sindhi", "S": "Sindhi", "Se": "Sindhi", "Sindhi": "Sindhi", "A": "Arabic", "Ar": "Arabic", "Panj": "Panjabi",
    "panj": "Panjabi", "Paj": "Panjabi", "Skr": "Sanskrit", "Sk": "Sanskrit", "Z": "Avestan", "Zend": "Avestan", "Pehl": "Middle Persian",
    "Pahl": "Middle Persian", "Pazand": "Pazand", "Pázand": "Pazand", "Pāzand": "Pazand", "pázand": "Pazand", "pāzand": "Pazand", "Pársí": "Parsi", "Pārsī": "Parsi",
    "Pashto": "Pashto", "Pashtu": "Pashto", "Pushto": "Pashto", "Br": "Brahui", "B": "Brahui", "Bi": "Brahui", "Brahoi": "Brahui", "Brahui": "Brahui", "H": "Hindi", "Hindi": "Hindi", "Hindí": "Hindi",
    "Hindī": "Hindi", "Hind": "Hindustani", "T": "Turkish", "Turki": "Turkish", "Turkish": "Turkish", "Portuguese": "Portuguese", "Port": "Portuguese",
    "Jatki": "Jatki", "Old Hindí": "Old Hindi", "Old Hindī": "Old Hindi", "Kurdish": "Kurdish", "Armenian": "Armenian", "Urdu": "Urdu", "Eng": "English",
}
LABEL = re.compile(r"(?<![^\W\d_.])(?P<cf>\(?\s*(?:Cff?|cf|Se|See|Comp)\.?,?\s*)?(?P<q>\?\s*)?(?P<name>" + "|".join(sorted(map(re.escape, NAMES), key=len, reverse=True))
                   + r")(?![^\W\d_])(?P<stop>\.,?|,|:)?\s*")
FULL = {"Pashto", "Pashtu", "Pushto", "Zend", "Sindhi", "Brahoi", "Brahui", "Hindi", "Hindí", "Hindī", "Portuguese", "Turkish", "Turki", "Kurdish", "Armenian", "Urdu", "Jatki", "Old Hindí", "Old Hindī", "Panj", "panj", "Skr", "Pehl", "Pahl",
        "Pázand", "Pāzand", "pázand", "pāzand", "Pazand", "Pársí", "Pārsī", "Persian", "Si"}


def origins(text: str):
    """[(language, word, meaning, whether it is only compared)]; the text that no label covers comes as language ''."""
    marks = [m for m in LABEL.finditer(text) if m.group("stop") or m.group("name") in FULL or m.end() == len(text)]
    out = []
    if not marks:
        return [("", text.strip(" ()."), "", False)]
    if marks[0].start() and text[:marks[0].start()].strip(" ()?."):
        out.append(("", text[:marks[0].start()].strip(" ()."), "", False))
    for m, after in zip(marks, [*marks[1:], None]):
        rest = text[m.end():after.start() if after else len(text)].strip(" ();.?")
        word, _, meaning = rest.partition(",")
        if re.match(r"(?:and|or) ", rest) or rest.lower().startswith("see "):
            word, meaning = rest, ""
        out.append((NAMES[m.group("name")], word.strip(" ."), meaning.strip(" .,"), bool(m.group("cf") or m.group("q"))))
    return out


def joined(new: str, old: str, union) -> list[tuple[str, str, str, bool]]:
    """The origins of both books: the words with the marks of both prints, and what only the older book names behind them."""
    a = origins(new) if new else []
    b = origins(old) if old else []
    out = []
    for lang, word, gloss, cf in a:
        for k, (l2, w2, g2, _) in enumerate(b):
            if l2 == lang:
                both = union(w2.lower(), word) if w2 and word else None
                out.append((lang, both or word or w2, gloss or (g2 if both or not word else ""), cf))
                b.pop(k)
                break
        else:
            out.append((lang, word, gloss, cf))
    return out + b
