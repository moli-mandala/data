"""Collett 1986, vocabulary: ``<hw>ārag, ārt (v)</hw> <i>to bring</i>``, word, word class and meaning; verbs have their past root."""
from __future__ import annotations

import re

from entry import Entry
from tables import rows_of

CLASSES = {"n": "n", "v": "verb", "a": "adj", "adv": "adv", "post": "postp", "i": "interj", "pro": "pron", "c": "conj", "part": "part",
           "prep": "prep", "d": "dem"}
TYPOS = rows_of("collett_typos.txt")


def mended(place: str, source: str) -> str:
    for where, old, new in TYPOS:
        if where == place:
            assert source.count(old) == 1, (place, old, source)
            source = source.replace(old, new)
    return source


def parse(page: str, number: int, source: str) -> Entry:
    place = f"{page}.{number}"
    entry = Entry("collett", page, number, source, place=place)
    source = mended(place, source)
    if see := re.search(r"<hw>(.*?)\s*\(see ([^()]*)\)", source):
        words = [x.strip() for x in see[1].split(",") if x.strip()]
        entry.form, entry.also, entry.see = words[0], words[1:], see[2].strip()
        return entry
    line = re.fullmatch(r'<span class="new_p">\s*<hw>(.*?)\s*\(([a-z; ]+)\)\s*</hw>\s*(.*?)\s*</span>', source)
    assert line, source
    entry.classes = [CLASSES[x.strip()] for x in line[2].split(";")]
    entry.gloss = re.sub(r"\s+", " ", re.sub(r"</?i>|<br/?>", " ", line[3])).strip(" .,;")
    words = [x.strip() for x in line[1].split(",") if x.strip()]
    entry.form = words[0]
    for word in words[1:]:
        last = words[-1].split()
        if "verb" in entry.classes and len(last) > 1 and len(words[0].split()) == 1:     # ‹āros, āroz kanag›: two forms of the noun before one verb
            entry.also.append(word)
            entry.form = " ".join([words[0], *last[1:]])
        elif "verb" in entry.classes and entry.form.endswith("ag") and not word.endswith("ag"):
            entry.stems.append(word)
        else:
            entry.also.append(word)
    if "..." in entry.form:                                       # ‹hich kas...na›
        entry.form = entry.form.replace("...", " ")
        entry.remarks.append("the rest of the clause stands between the two words" if entry.form.count(" ") == 1 else "the rest of the clause stands before the last word")
    if second := re.search(r" \((\w+)\)$", entry.form):            # ‹dapā nayāyīt (net)›
        entry.form = entry.form[:second.start()]
        entry.also.append(" ".join([*entry.form.split()[:-1], second[1]]))
    return entry
