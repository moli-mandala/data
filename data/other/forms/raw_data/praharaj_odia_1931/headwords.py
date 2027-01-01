"""The headword line: its words, the words that only show how a phrase is used, and the printed romanisation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import labels
from odia import fold_printed, printed, settled
from parse import ODIA, SPACES, WORD, bracket, split_top, spelled_out

RUBBISH = re.compile(r"<\?>|</?[a-z]*>?|/(?:b|or)?>|[a-z/>]+$|dz|(?<=[\u0b01-\u0b6f])g(?=[\u0b01-\u0b6f])")
ETC = labels.pattern(r"[(\[]\s*(?:ଇ\(ଇତ୍ୟାଦି\)ତ୍ୟାଦି|ଇତ୍ୟାଦି|ଇତ୍ୟାତି|ଇଦ୍ୟାତି|ଇତ୍ୟାଜି|ଇତ୍ୟାଦୀ|ଇତ୍ଯାଦି|ଇତ୍ଯା[^)]{0,3})\s*[)\]]?")
ROOT = labels.pattern(r"\(\s*(?:ସଂ\.?\s*)?ଧାତୁ\s*\)|(?<=\S) ?ଧାତୁ$")
SUFFIX = labels.pattern(r"\(\s*(?:ପ୍ରତ୍ୟୟ|ଉପସର୍ଗ|ବିଭକ୍ତି)\s*\)")
WHAT = {labels.pattern(p): name for p, name in (
    (r"\(\s*(?:ପ୍ରବଚନ|ନ୍ୟାୟ|ଢଗ|ଢଗ ଢମାଳି)[^)]*\)", "proverb"), (r"\(\s*ଆଦରାର୍ଥେ?\s*\)", "honorific"),
    (r"\(\s*(?:ଅନାଦରାର୍ଥେ?|ଗାଳି)\s*\)", "pejorative"), (r"\(\s*(?:ବିଣ|ବିଶେଷଣ)\.?\s*\)", "adj"), (r"\(\s*(?:ବି|ବିଶେଷ୍ୟ)\.?\s*\)", "noun"))}


@dataclass(slots=True)
class Headword:
    words: list[str] = field(default_factory=list)                 # the headword, and other forms printed beside it
    context: list[str] = field(default_factory=list)               # (ତାକୁ) … of a phrase, (ଫଳ) of a verb
    marks: list[str] = field(default_factory=list)                 # etc, root, suffix, proverb …
    roman: str = ""                                                # as DSAL has it, for the first word


def alike(one: str, other: str) -> bool:
    """Two spellings of one word: they share most letters, or one only has another ending."""
    a, b = (re.sub(r"[^\w\u0300-\u036f]", "", printed(x)) for x in (one, other))
    return distance(a, b) <= max(2, 0.45 * max(len(a), len(b)))


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def read(text: str, roman: str) -> Headword:
    word = Headword()
    text = SPACES.sub(" ", settled(text)).strip()
    for expression, mark in ((ETC, "etc"), (ROOT, "root"), (SUFFIX, "suffix"), *WHAT.items()):
        if expression.search(text) and not (mark == "root" and not re.search(r"\(", text) and "root" not in roman.lower()):
            text = expression.sub(" ", text)
            word.marks.append(mark)
    text = RUBBISH.sub("", re.sub(r"[\s—–-]+$", "", text)).strip()
    text = re.sub(r"^[।'’\"‘]+|[।;,'’\"‘]+$", "", text).strip()
    text = re.sub(rf"(?<=[{ODIA}])\s*[—–-]\s*(?=[{ODIA}])", "-", text)
    text = re.sub(rf"(?<=[{ODIA}])\](?=[{ODIA}])", "", text)
    out, i = "", 0
    while i < len(text):                                           # brackets that hold a word of their own
        if text[i] in "([":
            end = bracket(text, i)
            inside = text[i + 1:end - 1] if end > 0 else text[i + 1:]
            attached = i > 0 and re.match(f"[{ODIA}]", text[i - 1]) and end > 0
            if attached or (end > 0 and i > 0 and re.match(f"[{ODIA}]", text[end:end + 1] or " ") and len(WORD.findall(inside)) == 1):
                out += text[i:end]
            else:
                word.context.append(inside.strip())
                out += " "
            i = end if end > 0 else len(text)
            continue
        out += text[i] if text[i] not in ")]" else ""
        i += 1
    text = SPACES.sub(" ", out).strip(" ,;—-")
    parts = split_top(text, ",;")
    if len(parts) > 1 and all(alike(parts[0], p) for p in parts[1:]):
        word.words = [f for p in parts for f in spelled_out(p)]
    else:
        word.words = spelled_out(text)
    word.words = list(dict.fromkeys(w.strip() for w in word.words if WORD.search(w)))
    word.roman = read_roman(roman)
    return word


def read_roman(text: str) -> str:
    """The romanisation of the first word alone: ``Nicheshṭa(shṭha)`` → ``Nicheshṭa``."""
    text = re.sub(r"<\?>|\((?:etc|&c|root|suffix|verbal root|word|and so on)[^)]*\)|\betc\.?$", "", SPACES.sub(" ", text), flags=re.I)
    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]|[()\[\]]", "", text)
    parts = [p.strip() for p in re.split(r"[,;]", text) if p.strip()]
    if len(parts) > 1 and distance(parts[0].lower(), parts[1].lower()) <= max(2, 0.45 * len(parts[0])):
        text = parts[0]
    return SPACES.sub(" ", text).strip(" .,;—–-'‘’\"")


def letters(text: str) -> str:
    return re.sub(r"[^\w\u0300-\u036f]", "", text)


def agrees(word: Headword) -> bool:
    return bool(word.words) and letters(printed(word.words[0])) == letters(fold_printed(word.roman))
