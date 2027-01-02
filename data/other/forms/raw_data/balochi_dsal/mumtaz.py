"""Mumtaz Ahmad 1985: ``<hw><pa>سوزی</pa> <t>səwzi</t></hw> <pos>n.</pos> <def>vegetables</def>``, all parts marked."""
from __future__ import annotations

import re

from entry import Entry
from tables import rows_of

CLASSES = {"n": "n", "adj": "adj", "v": "verb", "pred adj": "predicative", "adv": "adv", "conj": "conj", "interj": "interj", "pron": "pron",
           "interrog adv": "interr", "prep": "prep", "comp prep": "prep", "postpos": "postp", "neg adv": "part", "part": "part", "demon": "dem", "n2": "n",
           "pron (special obj form)": "pron"}
TYPOS = rows_of("mumtaz_typos.txt")
FRICATIVES = {place: form for place, form in rows_of("mumtaz_fricatives.txt")}


def mended(place: str, source: str) -> str:
    """The text of the entry without the slips of DSAL's typing."""
    for where, old, new in TYPOS:
        if where == place:
            assert source.count(old) == 1, (place, old, source)
            source = source.replace(old, new)
    source = re.sub(r"^<hw>(?!<pa>)([^<]*)</pa>", r"<hw><pa>\1</pa>", source)          # page 6, no. 1 lacks the opening mark
    source = source.replace('""', '"').replace('"a spiritual', '" a spiritual')
    return re.sub(r"<t>.*?</t>", lambda m: m[0].replace("`", "ʻ").replace("'", "ʻ"), source)


def parse(page: str, number: int, source: str) -> Entry:
    place = f"{page}.{number}"
    entry = Entry("mumtaz", page, number, source, place=place)
    line = re.fullmatch(r"<hw>(.*?)</hw>\s*<pos>(.*?)</pos>\s*<def>(.*?)</def></span>", mended(place, source))
    assert line, source
    scripts, sounds = re.findall(r"<pa>(.*?)</pa>", line[1]), re.findall(r"<t>(.*?)</t>", line[1])
    assert scripts and sounds, source
    words = [x.strip() for x in sounds]
    if place in FRICATIVES:                                       # only the last of two forms can have them
        entry.remarks.append(f"written {words[-1]} in the book")
        words[-1] = FRICATIVES[place]
    natives = [x.strip(" \u200d") for x in scripts]
    if len(natives) == len(words):                                # the retroflex r was typed as ṭ and r
        natives = [n.replace("ٹر", "ڑ") if re.search("R", w) and "ڑ" not in n else n for n, w in zip(natives, words)]
    entry.form, entry.also = words[0], words[1:]
    if len(natives) == len(words):
        entry.native, entry.also_native = natives[0], natives[1:]
    else:
        entry.native = " / ".join(natives)
    for name in re.split(r",", re.sub(r"</?i>|\.", "", line[2])):
        kind = CLASSES[re.sub(r"\s+", " ", name).strip()]
        if kind not in entry.classes:
            entry.classes.append(kind)
    gloss = re.sub(r"\s+", " ", re.sub(r"<br/?>", " ", line[3]))
    if others := re.search(r"\s*\(also, ([^()]*)\)", gloss):      # ‹opium (also, əfim and əfin)›
        entry.also += re.split(r" and ", others[1])
        gloss = gloss.replace(others[0], "")
    if literal := re.search(r'\s*\(<i>\s*lit\s*</i>\.\s*(.*?)\)?$', gloss, re.I):
        entry.remarks.append("literally " + literal[1].strip(' "'))
        gloss = gloss.replace(literal[0], "")
    for note in re.findall(r"(?:\(<i>|<i>\()([^()<>]*)(?:</i>\)|\)</i>|</i>\.\))", gloss):
        if note not in ("adj.", "intrans"):
            entry.remarks.append(note)
            gloss = re.sub(r"\s*(?:\(<i>|<i>\()" + re.escape(note) + r"(?:</i>\)|\)</i>)", "", gloss, count=1)
    gloss = re.sub(r"</?i>", "", gloss).replace("(intrans.)", "(intransitive)").replace(" (adj.)", "")
    entry.gloss = re.sub(r"\s+([,;])", r"\1", gloss).strip(" .,;")
    assert "<" not in entry.gloss, entry.gloss
    return entry
