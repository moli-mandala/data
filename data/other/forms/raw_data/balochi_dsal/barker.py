"""Barker and Mengal 1969, appendix I: one entry a paragraph, its phrases in paragraphs of their own.

``<p1><pa></pa>&nbsp; <t>bəndəg</t> V-I-/<t>bəst</t>/ &nbsp; to tie, bind. IX. 9.802</p1> <p2>/…/&nbsp; …</p2>``:
the word in the authors' phonemic letters, its class (with verbs also the numbers of the two conjugations and an irregular
past stem), the meaning, and where the course introduces and discusses it (Roman and section numbers, which are not kept).
"""
from __future__ import annotations

import re
import unicodedata

from entry import Entry, Phrase
from tables import rows_of

CLASSES = {"N": "n", "A": "adj", "Adv": "adv", "V": "verb", "PA": "predicative", "Conj": "conj", "Interj": "interj", "Prep": "prep",
           "Interr": "interr", "D": "dem", "Part": "part", "P": "pron", "Ref P": "pron", "Indef": "pron", "Neg": "part"}
CLASS = r"(?:Ref P|Indef|Interj|Interr|Conj|Prep|Part|Adv|Neg|PA|N|A|D|P|V)"
SECTION = r"\d{1,2}\s?\.\s?\d{3,4}(?:\s?(?:ff|-\d{3,4}))?\.?(?:\s?\(\s?\d+(?:\s?,\s?\d+)*\s?\))?"
ROMAN = r"[IVX]{1,6}\.?"
REFERENCES = re.compile(rf"(?:[\s,;.]*(?:{SECTION}|(?<![\w/]){ROMAN}))+[\s.,]*$")

TYPOS = rows_of("barker_typos.txt")
HYPHENED = {"garland-breasted", "leather-goods", "same-secret", "same-language", "equivalent-revenge", "cloud-swift", "non-related", "sight-seeing",
            "pleasure-trip", "in-law"}                          # of the words broken at the end of a line


def mended(place: str, source: str) -> str:
    for where, old, new in TYPOS:
        if where == place:
            assert source.count(old) == 1, (place, old, source)
            source = source.replace(old, new)
    return re.sub(r"([A-Za-z]+)- ([a-z]+)", lambda m: f"{m[1]}-{m[2]}" if f"{m[1]}-{m[2]}" in HYPHENED else m[1] + m[2], source)


def spoken(text: str) -> str:
    """What stands between the phonemic brackets, as one word: ‹⟨bo⟩-⟨w⟩-⟨bwsan⟩› → ‹bo-w-bwsan›."""
    text = re.sub(r"[⟨⟩]", "", text)
    return re.sub(r"\s*-\s*", "-", re.sub(r"\s+", " ", text)).strip(" /.,")


def remark(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[⟨⟩]", "", text)).strip(" .")


def meaning(text: str) -> tuple[str, list[str]]:
    """The meaning, without the references behind it, and the remarks that stand in square brackets."""
    remarks = []
    text = text.strip()
    if re.match(r"I\.\s+[IVX]", text):                            # the pronoun ‹I›, not the first lesson
        return "I", []
    text = REFERENCES.sub("", text)
    while found := re.search(r"\s*\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\.?", text):
        if re.fullmatch(r"(?:sg|pl)\.|[a-z]{1,3}", found[1]):     # ‹May you [sg.] die!›, ‹word[s]›
            text = text[:found.start()] + text[found.start():found.end()].replace("[", "(").replace("]", ")") + text[found.end():]
            continue
        remarks.append(remark(found[1]))
        text = text[:found.start()] + " " + text[found.end():]
        text = REFERENCES.sub("", text.strip())
    text = re.sub(r"\s+([,;.:!?)])", r"\1", re.sub(r"\s+", " ", re.sub(r"[⟨⟩]", "", text))).strip(" .,;")
    text = re.sub(r"(?<=\w)\.\.\.", " ...", re.sub(r'(?<=\w)\."$', '"', text))
    return text + ("." if text.endswith("etc") else ""), remarks


def parse(page: str, number: int, source: str) -> Entry:
    source = mended(f"{int(page)}.{number}", unicodedata.normalize("NFC", source))
    first = re.match(r"<p1><pa></pa>\s*(.*?)</p1>(.*)$", source)
    assert first, source
    body, rest = (x.replace("<t>", "⟨").replace("</t>", "⟩") for x in first.groups())
    entry = Entry("barker", page, number, source)
    # the typists put the class or the past stem inside the brackets a few times
    body = re.sub(rf"^⟨([^⟨⟩]*?) ({CLASS})((?:-[IVX]+)*-?)(/?[^⟨⟩]*)⟩", r"⟨\1⟩ \2\3\4", body)
    body = re.sub(r"^⟨([^⟨⟩]*?)\. See (/[^⟨⟩]*/)⟩", r"⟨\1⟩. See \2", body)
    head = re.match(r"((?:⟨[^⟨⟩]*⟩-?)+)\s*", body)
    assert head, body
    entry.form = spoken(head[1])
    body = body[head.end():].lstrip(". ")
    if also := re.match(r"\[(?:also|or) ((?:/[^/]*/|[^\[\]/])*)\]\s*", body):
        entry.also = [spoken(x) for x in re.findall(r"/([^/]*)/", also[1])]
        if "literary" in also[1]:
            entry.remarks.append("literary")
        body = body[also.end():]
    while label := re.match(r"\[([^\[\]/]*)\]\s*\.?\s*", body):
        entry.remarks.append(remark(label[1]))
        body = body[label.end():]
    if see := re.match(r"See (under )?/([^/]*)/?[\w.]*/?\.?$", body):
        entry.see, entry.see_under = spoken(see[2]), bool(see[1])
        assert "<p2>" not in rest, source
        return entry
    if re.match(r"(?:Only in|In):$", body):                       # the word occurs only in the phrase below
        entry.only_in_phrase = True
        body = ""
    elif kinds := re.match(rf"((?:,?\s*{CLASS}(?![a-z])(?:-[IVX]+)*(?:-?/[^/]*/(?: \(/[^()]*/\))?)?(?:,? [IVX]+-[IVX]+)?(?:, II(?=\s\s))?)+)\s*", body):
        for name in re.findall(rf"(?<![\w-]){CLASS}(?![a-z])", re.sub(r"/[^/]*/", " ", kinds[1])):
            if CLASSES[name] not in entry.classes:
                entry.classes.append(CLASSES[name])
        entry.stems = [spoken(x) for x in re.findall(r"/([^/]*)/", kinds[1])]
        body = body[kinds.end():]
    entry.gloss, remarks = meaning(body)
    entry.remarks += remarks
    for raw in re.findall(r"<p2>(.*?)</p2>", rest):
        raw = re.sub(r"^/([^/]*?)</? ", r"/\1/ ", raw)           # ‹/čap-w-šing buəg</›
        words = re.match(r"((?:/[^/]*/(?:,? |, or )?)+)\s*(.*)$", raw)
        assert words, raw
        said = [spoken(x) for x in re.findall(r"/([^/]*)/", words[1])]
        kinds = re.match(rf"({CLASS})(?:, ({CLASS}))?\s+(?=[a-z(])", words[2])
        gloss, remarks = meaning(words[2][kinds.end():] if kinds else words[2])
        entry.phrases.append(Phrase(said[0], gloss, remarks, said[1:], [CLASSES[x] for x in kinds.groups() if x] if kinds else []))
    return entry
