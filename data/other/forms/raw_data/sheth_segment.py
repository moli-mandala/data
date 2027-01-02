#!/usr/bin/env python3
"""Read the articles of Sheth's Prakrit dictionary.

An article reads::

    headword POS [Sanskrit] 1 gloss (works). 2 POS. gloss; 'quotation' (works).
    finite forms (works). वकृ. participle (works). ... °compound POS [°Sanskrit] ...

DDSA's ``<definition>`` tags only mark where a numeral stands, so the parser follows the
dictionary's own running order.  This module turns the frozen markup into one token stream
and walks it once.  Every token receives a role, so text that fits no rule is reported in
``unresolved`` and never dropped in silence.

The module also holds what was corrected after the printed book: ``REPAIRS`` for single
places in the markup, and the word lists in ``sheth_2026/``.  ``sheth_rows.py`` makes the
rows from it.
"""
from __future__ import annotations

import collections
import csv
import dataclasses
import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

DEV = "\u0900-\u0963\u0971-\u097f\u200c\u200d"

# Printed sanketa-suci (frontmatter PDF p. 2), with the misreadings DDSA has of each label.
POS = {
    "noun m": "पुं पुँ पु पृं पूं पिं पं र्पु पू पुं°",
    "noun n": "न ण ने न'",
    "noun f": "स्त्री स्री स्त्त्री स्त्रो स्त्रौ स्ंत्री स्त्र स्ती",
    "noun mn": "पुंन पुन पु्ंन पंन पुंने पुंब पुंनं पुनं पुंत",
    "noun mf": "पुंस्त्री पंस्त्री पुस्त्री पु्ंस्त्री पृंस्त्री",
    "noun fn": "स्त्रीन स्रीन",
    "adj": "वि बि विं वी व नि त्रि ति",
    "indecl": "अ",
    "adv": "क्रिवि किवि क्रिबि",
    "pron": "स",
    "verb tr": "सक तक",
    "verb intr": "अक अख",
    "verb tr intr": "उभ",
    "verb": "क्रि",
    "pl": "ब",
}
POS = {label: tags for tags, labels in POS.items() for label in labels.split()}
# Verb-form labels, their canonical tags and their names in the row's Etymology text.
PARADIGM_LABELS = {
    "वकृ": ("participle pres", "present participle", "बकृ वकृ़ वक्र चकृ वंकृ वकु वक वक-ृ"),
    "कवकृ": ("participle pres pass", "present passive participle", "कबकृ ववकृ कवकृ़ कवकसृ"),
    "संकृ": ("conjunctive-participle", "absolutive", "संक सकृ सँकृ"),
    "कृ": ("participle fut pass", "gerundive", "कृ़"),
    "हेकृ": ("inf", "infinitive", "हकृ हेक हक हेंकृ ङेकृ"),
    "कर्म": ("verb pass", "passive", "कर्मं"),
    "भवि": ("verb fut", "future", "भबि"),
    "भूका": ("verb pret", "preterite", "भुका भऊका"),
    "प्रयो": ("verb caus", "causative", ""),
    "भूकृ": ("participle pp", "past participle", ""),
    "भकृ": ("participle fut", "future participle", ""),
}
PARADIGM = {spelling: label for label, (_, _, misread) in PARADIGM_LABELS.items()
            for spelling in [label, *misread.split()]}
# Without its full stop only an unmistakable abbreviation is a paradigm label.
UNDOTTED = {"वकृ", "संकृ", "कवकृ", "हेकृ", "बकृ", "कबकृ", "भूकृ"}
LECTS = {"अप", "अशो", "शौ", "मा", "पै", "चूपै"}
SEE = {"देखो", "देख", "देखिये", "दखो", "दोखो", "देखा", "देको", "देलो",
       "देंखो", "देथो", "देखषो"}
SEE_BEFORE = {"ऊपर", "नीचे", "आगे", "पीछे", "उपर", "नीच", "निचे"}

TOKEN = re.compile(
    rf"""
    (?P<SUB>°[।{DEV}][{DEV}°'\-]*)
   |(?P<DEG>°)
   |(?P<NUM>[०-९0-9]+)
   |(?P<DAN>[।॥|]+)
   |(?P<SEM>;)|(?P<COM>,)|(?P<COL>:)|(?P<DOT>\.+)
   |(?P<QUO>['‘’“”"]+)
   |(?P<PAR>\([^()]*\))
   |(?P<BRA>\[[^\[\]]*\])
   |(?P<EQ>=)
   |(?P<ILL>/\s*\?\s*/)
   |(?P<DASH>[—–]+|(?<=[\s.,;।ृ०-९0-9])-+(?=[\s०-९0-9‘'])|--+)
   |(?P<WRD>(?:क?वकृ|हेकृ|सं?कृ|कृ)(?=-\s*[‘'{DEV}])|[{DEV}][{DEV}\-]*)
   |(?P<OTH>\S)
    """,
    re.X,
)


@dataclass
class Token:
    kind: str
    text: str
    start: int
    end: int
    role: str = ""
    remark: bool = False


@dataclass
class Form:
    native: str
    tags: str  # "" for an unlabelled finite form
    label: str = ""
    lects: list = field(default_factory=list)
    references: list = field(default_factory=list)
    quotes: list = field(default_factory=list)
    gloss: list = field(default_factory=list)  # only a feminine with a meaning of its own has one
    printed: str = ""
    sense: int = 0  # index of the sense it is printed in
    doubt: str = ""  # "reading": the digital text is garbled; "print": Sheth himself queries the form


@dataclass
class Sense:
    number: str = ""
    tags: list = field(default_factory=list)
    lects: list = field(default_factory=list)
    etyma: list = field(default_factory=list)
    gloss: list = field(default_factory=list)
    quotes: list = field(default_factory=list)
    crossreferences: list = field(default_factory=list)
    references: list = field(default_factory=list)
    enumeration: list = field(default_factory=list)
    cuts: list = field(default_factory=list)  # where a sentence began, in case its numeral was lost


@dataclass
class Entry:
    kind: str  # head, compound, article
    natives: list = field(default_factory=list)
    printed: list = field(default_factory=list)
    tags: list = field(default_factory=list)
    lects: list = field(default_factory=list)
    labels: dict = field(default_factory=dict)  # native -> lects, for spellings labelled one by one
    etyma: list = field(default_factory=list)
    intro: str = ""  # "इन अर्थों का सूचक अव्यय —", said of every sense of a particle
    lead: str = ""  # "यान-विशेष — १ …; २ …", a definition its numbered senses narrow down
    crossreferences: list = field(default_factory=list)
    senses: list = field(default_factory=list)
    forms: list = field(default_factory=list)
    issues: list = field(default_factory=list)


def nfc(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text))


# ---------------------------------------------------------------- transliteration

CONSONANTS = dict(zip(
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
    "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h ḷ".split()))
VOWELS = dict(zip("अआइईउऊऋॠएऐओऔ", "a ā i ī u ū ṛ ṝ ē ai ō au".split()))
MATRAS = dict(zip("ािीुूृॄेैोौ", "ā i ī u ū ṛ ṝ ē ai ō au".split()))
NASALS = {c: n for group, n in (("कखगघङ", "ṅ"), ("चछजझञ", "ñ"), ("टठडढण", "ṇ"),
                                ("तथदधन", "n"), ("पफबभम", "m")) for c in group}


def romanize(native):
    """DDSA's own romanization of the headwords, applied to forms it prints in Devanagari only.

    Checked against all 43,814 printed headword pairs: 99.90% are reproduced exactly and the
    45 others are damaged on one side or the other.
    """
    text = unicodedata.normalize("NFC", native)
    out, i = [], 0
    while i < len(text):
        char = text[i]
        if char in CONSONANTS:
            i += 1
            nukta = text[i:i + 1] == "\u093c"
            i += nukta
            base = "ẏ" if nukta and char == "य" else CONSONANTS[char]
            following = text[i:i + 1]
            if following == "्":
                out.append(base)
                i += 1
            elif following in MATRAS and following:
                out.append(base + MATRAS[following])
                i += 1
            else:
                out.append(base + "a")
            continue
        if char in VOWELS:
            out.append(VOWELS[char])
        elif char == "ं":
            following = text[i + 1:i + 2]
            if following in NASALS:
                out.append(NASALS[following])
            else:
                out.append("m" if not following or following in VOWELS or following == " " else "ṃ")
        elif char == "ँ":
            out.append("m̐")
        elif char == "ः":
            out.append("ḥ")
        elif char == "ऽ":
            out.append("'")
        else:
            out.append(char)
        i += 1
    return unicodedata.normalize("NFC", "".join(out))


def similarity(word, head):
    word, head = romanize(word), romanize(head)
    prefix = 0
    for a, b in zip(word, head):
        if a != b:
            break
        prefix += 1
    ratio = difflib.SequenceMatcher(None, word, head, autojunk=False).ratio()
    return max(ratio, min(1.0, prefix / max(1, min(4, len(head)))) if prefix > 1 else 0)


# --------------------------------------------------------------------- token stream

LECT = re.compile(r"\((?:%s)\)" % "|".join(sorted(LECTS, key=len, reverse=True)))
LABELLED = re.compile(rf"<b>([^<]+)</b> <b>[^<]+</b> (?={LECT.pattern})\(([^)]+)\)")  # "य्चिश (मा), य्चिश्त (पै)"


PREVERBS = "आ|प्र|प्रति|अभि|समभि"  # "[समभि = द्रु]" is a slip for "+", "देखो भू = भुव = भू" is none


def equivalent_text(text):
    """A Sanskrit equivalent as printed, without the breaks and misreadings of DDSA's copy."""
    text = re.sub(rf"(?<=[{DEV}])- (?=[{DEV}])", "", nfc(text).strip())
    text = re.sub(r"(?<=[्ः]) (?=[क-ह])", "", text)
    text = re.sub(r"° (?=[क-ह])", "°", text)
    if "+" not in text:
        text = re.sub(rf"(?<![{DEV}])({PREVERBS}) = (?=[क-हअ-औ])", r"\1 + ", text)
    text = re.sub(r"^दो\. ", "दे. ", text)
    text = unicodedata.normalize("NFD", text).replace("\u093c", "")  # the nukta belongs to Hindi
    for pattern, right in MISREAD_SANSKRIT:
        text = re.sub(pattern, right, text)
    return unicodedata.normalize("NFC", without_false_anusvara(text))


# Letters that DDSA confuses in Sanskrit words, where only one reading is possible.
MISREAD_SANSKRIT = [
    (r"(?<!^स)ं(?=[नणमञङ]्)|(?<=्)ं", ""),  # but संन्यास is right
    (r"(?<!ृ)द्द(?=[शष])", "दृ"),
    (r"म्व", "म्ब"),
    (r"(?<=°)ध्न", "घ्न"),
    (r"(?<![क-ह])(वि(?=शति)|त्रि(?=श(?:त्)?(?![\u0900-\u0963]))|चत्वारि(?=श)|सि(?=ह(?!्)))", r"\1ं"),
    (r"विशंति|विंसति", "विंशति"),
    (r"र्([क-ह])ँ", r"र्\1"),
    (r"(ङ्[कग])ं", r"\1"),
    (r"(सह|तमि|चतुर)स्त्र", r"\1स्र"),
    (r"(^|[ ,+])((?:[क-हअ-औ]\S*)?(?:[उु][तद]|निर|दुर|सम|प्रोत))(?= ?\+)", r"\1\2्"),  # preverbs
]
# The repha of धर्म is printed so far to the right that DDSA often reads an anusvara beside it: धर्मं.
FALSE_ANUSVARA = re.compile(rf"(?<!्)(र्(?:[क-ह]्)*[क-ह](?:[ािीुूृ]?(?=ं)|[ेैोौ]?(?=ं[{DEV}])))ं")
TRUE_ANUSVARA = re.compile(r"तीर्थंकर|तिर्यंच|पर्यंक|पर्यंत|निर्वंश|निर्बंध|दुर्गंध|दुर्लं[घध]|मार्तंड|निर्यंत्र|निर्मांस")


def without_false_anusvara(text):
    def fix(match):
        word, start = match.group(), 0
        keep = [m.span() for m in TRUE_ANUSVARA.finditer(word)]
        return FALSE_ANUSVARA.sub(lambda m: m.group() if any(a < m.end() <= b for a, b in keep)
                                  else m.group(1), word)

    return re.sub(rf"[{DEV}]+", fix, text)


class Citations:
    """Finds references whose brackets, or one of them, DDSA's copy lost."""

    def __init__(self, works, hindi):
        digits = "०-९0-9"
        part = r"(?:टीका|टी|टि|भा|पत्र|पृ|नि|चू|गा|सू)"
        locator = (rf"(?:{part}[\s.]*)?[{digits}][{digits}\s,.—–-]*"
                   rf"(?:{part}(?![{DEV}])[\s.,]*(?:[{digits}][{digits}\s,.—–-]*)?)*")

        def words(names):
            return "(?:" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + rf")(?![{DEV}])"

        plain = words(w for w in works if hindi.get(w, 0) < 4)
        common = words(w for w in works if hindi.get(w, 0) >= 4)
        work = rf"(?:(?:नाट\s*[—–-]*\s*-?)?{plain}°?[\s.,—–-]*(?:{locator})?|{common}\s+{locator})"
        tail = rf"(?:\s*[;,]\s*(?:{work}|{common}|{locator}))*"
        self.listed = re.compile(work + tail)
        self.numbered = re.compile(
            rf"(?<![{DEV}(])(?:{plain}\s+(?={part}|[{digits}])|{common}\s+(?=[{digits}]+, [{digits}]))" + locator + tail)

    def restore(self, text):
        out, position = [], 0
        # brackets that open or close nothing
        opened = None
        chars = list(text)
        for i, char in enumerate(text):
            if char == "(":
                if opened is not None:
                    self.close(text, chars, opened, i)
                opened = i
            elif char == ")":
                if opened is None:
                    self.open(text, chars, position, i)
                opened, position = None, i + 1
        if opened is not None:
            self.close(text, chars, opened, len(text))
        text = "".join(chars)
        # references printed with no bracket at all
        for piece in re.split(r"(\([^()]*\))", text):
            if not piece.startswith("("):
                piece = self.numbered.sub(lambda m: "(" + m.group().rstrip(" ,;.—–-") + ")" + (
                    "" if m.group()[-1:] in "०१२३४५६७८९" else " "), piece)
            out.append(piece)
        return "".join(out)

    def open(self, text, chars, start, end):
        for match in re.finditer(rf"(?<![{DEV}])[{DEV}]", text[start:end]):
            at = start + match.start()
            if self.listed.fullmatch(text[at:end].strip()):
                chars[at] = "(" + chars[at]
                return
        chars[end] = " "

    def close(self, text, chars, start, end):
        found = self.listed.match(text, start + 1, end)
        if found:
            stop = start + 1 + len(found.group().rstrip(" ,;.—–-"))
        else:
            stop = next((i for i in range(start + 1, end) if text[i] in ";।'‘’"), end)
            if stop == end or stop - start > 30:
                chars[start] = " "
                return
        chars[stop - 1] += ")"


# Rare words in brackets that explain a definition or complete a quotation, and name no work.
BRACKETED = set("""
उत्सवादि अन्वीयमान गृध्रादि रयणागरसागरं कामभोगा सर्पादि आयुष्य लोच मुणीहिं उत्तराधिकारी करिणो सूबा न्ना
इअ लज्जं चोरधाडी कं न्न ए
""".split())
POSTPOSITIONS = {"का", "की", "के", "को", "से", "में", "ने", "पर", "जो", "हो"}


def tokenize(markup, works=frozenset(), hindi=None, citations=None):
    """One flat token list; DDSA's element names only decide a token's kind."""
    hindi = hindi or {}
    node = BeautifulSoup(markup, "html.parser")
    tokens, buffer = [], []
    length = 0

    def add(kind, text):
        nonlocal length
        tokens.append(Token(kind, text, length, length + len(text)))
        buffer.append(text + " ")
        length += len(text) + 1

    def running(text):
        nonlocal length
        text = citations.restore(text) if citations else text
        for match in TOKEN.finditer(text):
            kind, body = match.lastgroup, match.group()
            lects = re.findall(rf"[{DEV}]+", body) if kind == "PAR" else ()
            if lects and all(word in LECTS for word in lects):
                tokens.extend(Token("LECT", word, length + match.start(), length + match.end()) for word in lects)
                continue
            tokens.append(Token(kind, body, length + match.start(), length + match.end()))
        buffer.append(text)
        length += len(text)

    def reference(text):
        # DDSA encodes some language labels as references, with or without brackets, and tags
        # every other bracket as a reference: a gloss "(साधु)", an emendation "(? णी)".
        text = re.sub(r"प्राप्त(?=\s*[;)])", "प्राप्र", text)  # Prākṛtaprakāśa, misread as the Hindi word
        bare = text.strip("() ")
        first = re.match(rf"[{DEV}]+", bare)
        word = first.group() if first else ""
        if "\u093c" in text and word.replace("\u093c", "") in works:
            # "(गउड़; भवि)": no abbreviation has a dot below
            return reference(text.replace("\u093c", ""))
        double = re.fullmatch(r"(\([^()]*\)) (\([^()]*\))", text)
        if double:
            reference(double.group(1))
            reference(double.group(2))
        elif word in LECTS and not re.match(r"\s*[०-९;]", bare[first.end():]):
            add("LECT", word)
            bare = bare[first.end():].strip(";, ")
            if bare:
                reference("(" + bare + ")")
        elif re.match(r"\(?\s*\?", text):
            running(" " + text + " ")
        elif word not in works and not re.search(r"[०-९]|^[^ ]+° ", bare) and (
                hindi.get(word, 0) > 1 or not word or " " in bare or bare in BRACKETED):
            add("PAR", text)
        elif bare:
            add("REF", text)

    def equivalent(text):
        """The bracket of a Sanskrit equivalent, or what else DDSA took for one."""
        text = re.sub(r"\s*\+\s*;|\s;", " +", text)
        text = equivalent_text(text).rstrip("'’ ")
        inner = re.fullmatch(rf"(°[{DEV}]+) ([{DEV}]+) (°[{DEV}]+)", text)
        if text.startswith("?"):
            add("PAR", "(" + text + ")")
        elif inner and inner.group(2) in POS:
            running(inner.group(1) + " " + inner.group(2) + " ")
            add("ETY", inner.group(3))
        else:
            add("ETY", text)

    def category(text):
        lect = LECT.match(text) or re.match(r"\((?:शौ|अप)\s", text)
        if lect:
            add("LECT", re.sub(r"[()\s]", "", lect.group()))
            text = text[lect.end():].strip()
        labels = re.findall(r"[^.\s]+", text)
        if labels and all(label in POS for label in labels):
            add("CAT", " ".join(labels))
        elif text in PARADIGM:
            add("CAT", text)
        elif text.rstrip(".") in PARADIGM and all(t.kind == "HW" or t.text == "}" for t in tokens):
            add("CAT", text.rstrip("."))  # "अविहिंत वकृ. [अविघ्नत्]": the headword itself is the participle
        elif text in LECTS:
            add("LECT", text)
        elif text:
            running(text + " ")

    def cited_before(string, following):
        """"अवयरमाण पउम <reference>८२, ६३; सुपा १८१)": the work named just outside its element."""
        if getattr(following, "name", None) != "reference":
            return string, ""
        inside = nfc(following.get_text(" ")).strip("() ")
        match = re.search(rf"(?:^|\s)\(?([{DEV}]+)(;?)\s*$", string)
        if match and match.group(1) in works and (
                re.match("[०-९]", inside) if not match.group(2) else True):
            return string[:match.start()] + " ", match.group(1) + match.group(2) + " "
        return string, ""

    def walk(parent):
        carried = ""
        for child in parent.children:
            if isinstance(child, NavigableString):
                string, carried = cited_before(nfc(str(child)), child.next_sibling)
                running(string)
                continue
            text = nfc(child.get_text(" ")).strip()
            if carried:
                text, carried = "(" + carried + text.lstrip("( "), ""
            if child.name == "hw":
                add("HW", text)
            elif child.name == "category":
                category(text)
            elif child.name == "etymology":
                equivalent(text)
            elif child.name == "remark":  # only in REPAIRS: a word of the definition that also names a work
                add("PAR", text)
                tokens[-1].remark = True
            elif child.name == "work":  # only in REPAIRS: a cited work whose title begins with a Hindi word
                add("REF", text)
            elif child.name == "reference":
                following = re.findall(r"\S+", child.next_sibling) if isinstance(
                    child.next_sibling, NavigableString) else ()
                if following and following[0] in POSTPOSITIONS and not re.search("[०-९]", text):
                    add("PAR", "(" + text.strip("()") + ")")
                else:
                    reference(text)
            elif child.name in ("definition", "meaning"):
                add("D[", "")
                walk(child)
                add("]D", "")
            elif child.name == "var":
                walk(child)
                add("BRK", "")
            else:
                walk(child)

    walk(node)
    return repair_stream(tokens, "".join(buffer)), "".join(buffer)


BROKEN_CLUSTER = re.compile(r"(?:[टड]् [टठडढ]|[हङञछ]् [क-ह]|द् ध)")


def repair_stream(tokens, text):
    """Join what the page broke: a hyphen at the line end, ° or ā set apart from its word."""
    out = []
    kinds = [t.kind if t.text or t.kind not in ("D[", "]D", "BRK") else "" for t in tokens]

    def grammar(i):
        return i < len(tokens) and (kinds[i] in ("CAT", "ETY") or
                                    kinds[i] == "WRD" and tokens[i].text in POS)

    for i, token in enumerate(tokens):
        opening = not out or out[-1].kind in ("DAN", "REF", "D[", "]D", "BRK")
        if token.kind == "DEG" and kinds[i + 1:i + 2] == ["ETY"]:
            continue  # "पुं ° {हर्ष}": the mark belongs to the Sanskrit
        if token.kind == "DEG" and i + 1 < len(tokens) and token.end != tokens[i + 1].start:
            if opening and kinds[i + 1] == "WRD" and grammar(i + 2):
                tokens[i + 1] = Token("SUB", "°" + tokens[i + 1].text, token.start, tokens[i + 1].end)
                continue  # "। ° राइय वि"
        if token.kind == "DEG" and out and out[-1].kind == "WRD" and out[-1].end == token.start \
                and grammar(i + 1) and (len(out) < 2 or out[-2].kind in ("DAN", "REF")):
            out[-1] = Token("SUB", "°" + out[-1].text, out[-1].start, token.end)
            continue  # "। मुही° स्त्री"
        feminine = len(out) > 1 and out[-1].kind in ("DOT", "DASH") and POS.get(out[-2].text) == "noun f"
        if feminine and i + 1 < len(tokens) and {token.kind, kinds[i + 1]} == {"DEG", "WRD"}:
            word = token if token.kind == "WRD" else tokens[i + 1]
            tokens[i + 1] = Token("SUB", "°" + word.text, token.start, tokens[i + 1].end)
            kinds[i + 1] = "SUB"
            continue  # "स्त्री. री°", "स्त्री. ° की"
        if token.kind == "DEG" and out and out[-1].kind == "WRD" and out[-1].end == token.start \
                and len(out) > 1 and out[-2].kind in ("DAN", "REF") \
                and any(t.text in SEE for t in tokens[i + 1:i + 3]):
            out[-1] = Token("WRD", out[-1].text + "°", out[-1].start, token.end)
            continue  # "। भेच्छ° देखो भिंद"
        if token.kind == "ETY" and opening and grammar(i + 1) and kinds[i + 2:i + 3] == ["ETY"]:
            out.append(Token("SUB", "°" + token.text.lstrip("°"), token.start, token.end))
            continue  # "। {°कील} न {°कील}"
        if token.kind == "SUB" and token.text in ("°।", "°|") and \
                (i + 1 == len(tokens) or tokens[i + 1].text != "स्त्री"):  # "°ा स्त्री": कविल, कविला
            out += [Token("DEG", "°", token.start, token.start + 1),
                    Token("DAN", "।", token.start + 1, token.end)]
            continue
        if out and token.kind == "WRD":
            last = out[-1]
            if last.kind == "DEG" and last.end == token.start:
                out[-1] = Token("SUB", "°" + token.text, last.start, token.end)
                continue
            if last.kind in ("WRD", "SUB") and BROKEN_CLUSTER.search(last.text + " " + token.text):
                out[-1] = Token(last.kind, last.text + token.text, last.start, token.end)
                continue  # "दट् ठुं", but not "भगवान् पार्श्वनाथ"
            if last.kind in ("WRD", "SUB") and last.text.endswith("-") and last.end < token.start \
                    and not text[last.end:token.start].strip():
                glue = "" if last.kind == "SUB" else " "
                body = last.text[:-1] if last.kind == "SUB" else last.text
                out[-1] = Token(last.kind, body + glue + token.text, last.start, token.end)
                continue
        out.append(token)
    return out


def number(text):
    return int("".join(str("०१२३४५६७८९".index(c)) if c in "०१२३४५६७८९" else c for c in text))


def unbroken(word):
    """A verb form or headword: a hyphen at the line end is never part of the word."""
    return word.replace("- ", "")


# ---------------------------------------------------------------------- headwords

ROMAN = re.compile(r"[a-zāīūēōṛṟḷṅñṇṭḍśṣḥṃẏ\u0310°'\-]+\Z")
# Damage that no general rule can undo, each case read from its own article: the Sanskrit
# equivalent, a cited form, the quotation or the alphabetical place. (old, new) pairs are applied
# to the frozen markup with its white space collapsed; every one must still be found there.
REPAIRS = {
    # labels read as words of the definition
    "p635:e21": [("३ नय बिम्बीफल", "३ न. बिम्बीफल")],
    "p510:e12": [("दातृ-कर्तृ क दान", "दातृ-कर्तृक दान")],
    "p645:e45": [("प्रोय, वकृ.", "प्रयो. वकृ.")],
    "p663:e10": [("१३ पुंय नरकावास", "१३ पुं. नरकावास")],
    "p58:e21": [("२ न मन", "२ न. मन")],
    "p68:e29": [("३ न कुण्णटक", "३ न. कुण्णटक")],
    "p88:e46": [("५ न सांख्य", "५ न. सांख्य")],
    "p233:e22": [("२ न कृष्णाण्ड", "२ न. कृष्णाण्ड")],
    "p297:e32": [("२ न एकान्त", "२ न. एकान्त")],
    "p327:e17": [("३ न विलम्ब", "३ न. विलम्ब")],
    "p501:e11": [("३ न मेरु", "३ न. मेरु")],
    "p722:e41": [("३ न वल्ली", "३ न. वल्ली")],
    "p91:e12": [("स्त्री द्धी", "स्त्री. °द्धी")],
    "p309:e33": [("७ न देव", "७ न. देव")],
    "p556:e32": [("भाव. परि- णिव्वाहिंति", "भवि. परिणिव्वाहिंति")],
    "p565:e4": [("२ न वास", "२ न. वास")],
    "p933:e41": [("२ न, शाक", "२ न. शाक")],
    "p181:e42": [("२ न, उपहास", "२ न. उपहास")],
    "p188:e30": [("२ न, आच्छादन", "२ न. आच्छादन")],
    "p337:e5": [("<var>स्त्रीन, ऊपर देखो</var>", "<category>स्त्रीन</category> <var>ऊपर देखो</var>")],
    # a word of the cross-reference read as the definition
    "p812:e32": [("<var>देखो वि = अपि, </var> वि;", "<var>देखो वि = अपि, वि</var>;")],
    # a stray vowel sign, a word broken without a hyphen, a lost or false quotation mark
    "p488:e13": [("निका-ृ लना", "निकालना")],
    "p662:e6": [("दुरित-ॉ नाश", "दुरित-नाश")],
    "p900:e1": [("छन्द-ृ विशेष", "छन्द-विशेष"), ("लड्\u200eडु", "लड्डु")],
    "p8:e17": [("ज्ञाताध र्मकथा", "ज्ञाताधर्मकथा")],
    "p505:e12": [("मनुष्य-जातियाँ; अट्ठारस", "मनुष्य-जातियाँ; ‘अट्ठारस")],
    "p865:e7": [("सर्वंत; 'चारों तरफ", "सर्वतः, चारों तरफ")],
    "p885:e15": [("दत्नवाला/?/ कमल", "दलवाला कमल")],
    "p196:e1": [("समविसमणि-ृ क्खुडाणि", "समविसमणिक्खुडाणि")],
    "p45:e7": [("अ नुभव", "अनुभव")],
    "p45:e50": [("(आटा)", "(आचा)")],
    "p54:e44": [("छठ.वाँ", "छठवाँ")],
    "p122:e38": [("वि कथा-विशेष", "विकथा-विशेष")],
    "p306:e33": [("अरणिकट्ठं' अग्गी", "अरणिकट्ठं अग्गी")],
    "p587:e13": [("नि श्वास", "निःश्वास")],
    "p778:e1": [("धात की", "धातकी")],
    "p826:e3": [("भूँ कना", "भूँकना")],
    "p75:e17": [("'ୱ- गणत'", "'अव- गणंत'")],
    # numbers: a digit misread, lost or doubled, a sense number without the stop before it
    "p5:e14": [("उनसाठ, १९", "उनसाठ, ५९")],
    "p26:e25": [("आठ, ९८", "आठ, ५८")],
    "p51:e18": [("शिव, १ महादेव", "शिव, महादेव")],
    "p143:e8": [("उनहत्तर, ६६", "उनहत्तर, ६९")],
    "p319:e5": [("१८७ घोड़े", "२१८७ घोड़े")],
    "p499:e1": [("पंचानबे, ६५", "पंचानबे, ९५"), ("गाय के पाँच", "गाय के ये पाँच")],
    "p319:e6": [("थैला २ एक", "थैला। २ एक")],
    "p431:e17": [("चतुर २ पुं.", "चतुर। २ पुं.")],
    "p787:e2": [("धीर ३ नागर", "धीर। ३ नागर")],
    "p627:e13": [("४ पुंन मलिन", "५ पुंन. मलिन")],  # printed ४ for the second time
    "p881:e22": [("वासुदेव।</definition> <definition>९ प्रति", "वासुदेव, ९ प्रति")],
    "p214:e8": [("</etymology> स्वनाम", "</etymology> १ स्वनाम")],
    "p312:e44": [("<definition>२ अति क्रोधी", "<definition>३ अति क्रोधी")],
    "p491:e13": [("<definition>६ न. मुक्ति", "<definition>९ न. मुक्ति")],
    "p548:e16": [("<definition>७ संयम", "<definition>६ संयम")],
    "p657:e1": [("<definition>१३ वृक्ष", "<definition>१६ वृक्ष")],
    "p688:e1": [("<definition>२ बैशाख", "<definition>३ वैशाख")],
    "p702:e23": [("<definition>१ हिलना", "<definition>२ हिलना")],
    "p744:e35": [("<definition>४ छाते", "<definition>३ छाते")],
    "p764:e1": [("<definition>४ शाकटिक", "<definition>५ शाकटिक")],
    "p886:e27": [("<definition>३ सातिशय", "<definition>४ सातिशय")],
    "p898:e25": [("<definition>४ लवङ्ग", "<definition>३ लवङ्ग")],
    # words, or a whole printed line, that DDSA's copy left out
    "p48:e23": [("जी १; ६५; गउड", "जी १; प्रासू ९५; गउड")],
    "p53:e58": [("</var> = <", " = अज्ञान</var> <")],
    "p126:e41": [("'आसी दाढा प्रासू १२०))।", "'आसी दाढा तग्गयविसासीविसा मुणेयव्वा' <reference>(जीव १ टी; प्रासू १२०)</reference>।")],
    "p142:e21": [("करना। उक्खल-", "करना। संकृ. उक्खल-")],
    "p194:e18": [("<definition>२ तुल्यता", "<definition>२ सादृश्य, तुल्यता")],
    "p210:e36": [("वृक्ष का वह भाग", "वृक्ष का वह एक भाग")],
    "p213:e1": [("<definition>४ पीने का", "<definition>४ जल पीने का")],
    "p255:e12": [("गोत्र-देवता <reference>(सुपा ५९७)", "गोत्र-देवता <reference>(काल)</reference>। °देवया स्त्री "
                  "<etymology>°देवता</etymology> गोत्र-देवता <reference>(सुपा ५९७)")],
    "p324:e21": [("चिंतेमि <reference>(कुमा; उव;", "चिंतेमि <reference>(उव; कुमा)</reference>। वकृ. चिंतंत, चिंतेंत, "
                  "चिंतिंत, चिंतयंत, चिंतयमाण, चिंतेमाण <reference>(कुमा; उव;")],
    "p331:e1": [("६२; १३; द्र ६५", "६२; सुपा १३; द्र ६५"), ("‘अर्हंन्मन्दिर", "अर्हंन्मन्दिर")],
    "p431:e40": [("</reference> ताव", "</reference> देखो ताव")],
    "p512:e10": [("(हे ४, २; ६, २९, कुमा)", "(हे ४, २; दे ६, २९, कुमा)")],
    "p530:e13": [("पूर के होने", "पूर के खतम होने"),
                 ("देखो पणय <reference>(दे)</reference>", "<var>देखो पणय = (दे)</var>")],
    "p544:e9": [("वृत्त पत्राकार", "वृत्त पत्राकार आभूषण-विशेष, एक प्रकार का गहना")],
    "p596:e37": [("<definition>५ देह का देश", "<definition>५ देह का एक देश")],
    "p623:e16": [("<definition>५ स्पर्शं इन्द्रिय", "<definition>४ शब्द आदि विषय <reference>(उत्त ४, ११)</reference>"
                  "</definition> <definition>५ स्पर्शं इन्द्रिय")],
    "p628:e14": [("पार्श्वं नाथ का एक दणधर प्रमुख नाथ", "पार्श्वनाथ का एक दणधर — प्रमुख मुनि")],
    "p657:e79": [("(धात्वा १४८; ३७)", "(धात्वा १४८; संक्षि ३७)")],
    "p722:e28": [("'संघाइयाण लद्धीइ", "'संघाइयाण कज्जे चुण्णिज्जा चक्कवट्टिमवि जीए। तीए लद्धीइ")],
    "p729:e20": [("१४; हे १, १८०; कुमा जी", "१४; भग; हे १, १८०; कुमा; जी")],
    "p832:e22": [("१ टी; १ टी", "१ टी; जीव १ टी")],
    "p857:e37": [("'सच्चापरक्कमे' <reference>(उत्त ४९", "'सच्चपरक्कमे' <reference>(उत्त १८, ४९")],
    "p860:e30": [("दिया जाता वह", "दिया जाता हो वह")],
    # a phrase broken off, doubled or run into its bracket
    "p47:e33": [("संघ)</reference>। का", "संघ)</reference> का")],
    "p218:e17": [("(आटा)</reference>। की", "(आटा)</reference> की")],
    "p95:e1": [("अर्थँ का सूचक अव्यय-<definition>-१", "अर्थों का सूचक अव्यय — <definition>१")],
    "p378:e18": [("वाचा- वाचा-शक्ति", "वाचा-शक्ति")],
    "p414:e17": [("(आच)", "(आचा)")],
    "p143:e21": [("निर्माण करना। करना।", "निर्माण करना।")],
    "p202:e48": [("ओवग्गिवि करना।", "ओवग्गिवि <reference>(भवि)</reference>।")],
    "p359:e40": [("</etymology> की एक जाति", "</etymology> मत्स्य की एक जाति")],  # printed "[°मत्स्य] की एक जाति"
    "p632:e13": [("नामक °पुत्तिआ की एक", "नामक यक्षेन्द्र की एक")],
    "p413:e29": [("त्यक्त १, १६)।", "त्यक्त <reference>(१, १६)</reference>।")],  # printed without the work
    "p715:e28": [("[णाया <reference>२", "<reference>(णाया २")],
    "p10:e16": [("<reference>(°राग)</reference>", "<etymology>°राग</etymology>")],
    "p10:e37": [("<reference>(°वृष्णि)</reference>", "<etymology>°वृष्णि</etymology>")],
    "p217:e16": [("कडिल्ल</var> <reference>(दे)</reference> का दूसरा अर्थ", "कडिल्ल (दे) का दूसरा अर्थ</var>")],
    # punctuation
    "p47:e5": [("अण्णिज्जमाण; <", "अण्णिज्जमाण <")],
    "p44:e40": [("भारत.-आदि", "भारत-आदि")],
    "p233:e36": [("कर्म.-पुद्रल", "कर्म-पुद्रल")],
    "p351:e28": [("अघ्ययन. प्रकरण", "अघ्ययन, प्रकरण")],
    "p535:e1": [("कर्मं.-विशेष", "कर्म-विशेष")],
    "p570:e38": [("कर्मं. कर्मं- पुद्गल", "कर्म, कर्म-पुद्गल")],
    "p600:e46": [("पुरुषार्थं, में", "पुरुषार्थ में")],
    "p627:e30": [("कर्मं.-संयोग", "कर्म-संयोग")],
    "p686:e4": [("शाट्य. धोखा", "शाट्य, धोखा")],
    "p689:e11": [("अनार्य, मनुष्य", "अनार्य मनुष्य")],
    "p758:e1": [("कर्मं.-विशेष", "कर्म-विशेष")],
    "p886:e23": [("कर्मं.-विशेष", "कर्म-विशेष")],
    "p90:e9": [("संयोग[- रहित", "संयोग-रहित")],
    "p234:e26": [("क्यों. किस", "क्यों, किस")],
    "p263:e16": [("संख्या, विशेष", "संख्या विशेष")],
    "p330:e23": [("संख्या, विशेष", "संख्या विशेष")],
    "p593:e43": [("वक्र, होना", "वक्र होना")],
    "p664:e23": [("केवलि. समुद्धात", "केवलि-समुद्घात")],
    "p683:e35": [("कर्ता, , सत्य", "कर्ता, सत्य")],
    "p736:e52": [("°खूँखारना", "खूँखारना")],
    "p605:e13": [("पाँचवी; दसवीं", "पाँचवी, दसवीं")],
    "p750:e49": [("बहाना। छल", "बहाना, छल")],
    # quotations
    "p591:e48": [("; 'पालेवि", "; पालेवि")],
    "p723:e41": [("महा)</reference>। लहेप्पि", "महा)</reference> लहेप्पि"),
                  ("(अप; पि ५८८)", "(अप)</reference> <reference>(पि ५८८)")],
    "p81:e23": [("'फु'कारपव", "'फुंकारपव")],
    "p132:e11": [("'सुचिरं' पि", "'सुचिरं पि")],
    "p161:e24": [("वकृ. पइनगरं", "वकृ. 'पइनगरं"), ("उद्धरिंतो[", "उद्धरंतो'")],
    "p156:e17": [("मच्छरुत्तिणणों", "मच्छरुत्तिण्णो'"), ("अतिक्रान्त'", "अतिक्रान्त")],
    "p282:e4": [("वंश के थे'", "वंश के थे")],
    "p425:e13": [("ज्जइ'", "ज्जइ")],
    "p470:e20": [("दो पक्ष'", "दो पक्ष")],
    "p165:e26": [("उप्फि-<reference>(ण्फे)</reference>- डइ", "उप्फि-(प्फे)-डइ")],
    "p173:e12": [("उवक्कमिज्जंति' से", "उवक्कमिज्जंति से"), ("करना। प्रारम्भ", "करना, प्रारम्भ")],
    "p198:e49": [("ओउट्टिमउक्किन्नं ओणणे' <reference>(? णे)</reference> ज्जं", "आउट्टिमउक्किन्नं ओण्णे (? णे)ज्जं")],
    "p207:e12": [("ओहीरंतं ट सीअंत'", "'ओहीरंतं च सीअंत'")],
    "p299:e29": [("उज्जडो 'गेहो'", "उज्जडो गेहो'")],
    "p405:e41": [("णिरणु कपो", "णिराणुकंपो'")],
    "p649:e19": [("नियमारं ठवित्तु नियपुत्तें'", "नियभारं ठवित्तु नियपुत्तें,")],
    "p659:e11": [("बहुविहाइं' भोगाइं'", "बहुविहाइं भोगाइं'")],
    "p753:e23": [("रमंति' ऱाय", "रमंति राय")],
    "p812:e24": [("विहेड' <reference>(? ट्ठ)</reference> यंता", "विहेड (? ट्ठ) यंता")],
    "p837:e29": [("अवसिट्ठे", "अविसिट्ठे"), ("संजुअ <reference>( ज्ज)</reference>", "संजुअ (? ज्ज)")],
    # cross-references
    "p283:e34": [("गंठ — ग्रन्थ", "गंठ = ग्रन्थ")],
    "p102:e13": [("आइन्न</var> = <reference>दे तंदु २०", "आइन्न = (दे)</var> <reference>(तंदु २०)")],
    "p419:e42": [("णिस्साण</var> =<reference>(दे) धर्मंवि ८०)", "णिस्साण = (दे)</var> <reference>(धर्मवि ८०)")],
    "p421:e58": [("णेअ</var> =", "णेअ = नैव</var>")],
    "p582:e13": [("पहर</var> =", "पहर = प्रहार</var>")],
    "p516:e8": [("परि + वत्त = ", "परिवत्त = ")],
    "p734:e19": [("ऊपर देखो, तओ", "ऊपर देखो; 'तओ")],
    "p33:e26": [("देखो 'अणुक्कम', 'अणु- सरिस'।", "देखो अणुक्कम, अणुसरिस।"),
                ("'अणु धारं' संदेठ्ठे भमोत्तिए", "'अणु धारं संदट्ठेभमोत्तिए"), ("जिंणं अकारि", "जिणं अकारि")],
    # headwords
    "p46:e2": [("अणोहतंर3वि</b> <b>aṇōhataṃra3vi</b></hw>",
                "अणोहंतर</b> <b>aṇōhantara</b></hw> <category>वि</category>")],
    "p44:e21": [("अनुशिीक्षित्तृ", "अनुशिक्षितृ")],
    "p46:e39": [("अ्णाणि", "अण्णाणि")],
    "p47:e16": [("°अण्हा स्त्री <etymology>तृष्णा</etymology> ,", "<hw>°अण्हा</hw> स्त्री <etymology>तृष्णा</etymology> तृषा,")],  # °अण्हा [तृष्णा] is a headword
    "p53:e31": [("अनिीरुद्ध", "अनिरुद्ध")],
    "p58:e16": [("अप्पिडि्</b>", "अप्पिड्ढिय</b>"), ("विढय", "वि")],
    "p75:e39": [("अवउज्भ+", "अवउज्झ°")],
    "p129:e27": [("आहेडिीय", "आहेडिय")],
    "p188:e15": [("उहिींजल", "उहिंजल")],
    "p251:e16": [("कुच्छेअ?/?", "कुच्छेअय")],
    "p270:e2": [("खग्गिीअ", "खग्गिअ")],
    "p348:e12": [("जम्हाड़ा", "जम्हाहा")],
    "p352:e1": [("जसों°", "जसो°")],
    # Deśīnāmamālā 4.22, the work cited, has ṇavvāutta for exactly these two senses.
    "p383:e21": [("णव्वा</b>", "णव्वाउत्त</b>"),
                 ("<category>त्त</category> <etymology>पुं</etymology>", "<category>पुं</category>")],
    "p387:e46": [("णिअंबिीणी", "णिअंबिणी")],
    "p408:e33": [("णिेवइत्तु", "णिवइत्तु")],
    "p408:e37": [("णिेवज्ज", "णिवज्ज")],
    "p411:e19": [("णिव्वााघाय", "णिव्वाघाय")],
    "p429:e4": [("तरंगिणिीनाह", "तरंगिणीनाह")],
    "p472:e30": [("दुम्मणिीअ", "दुम्मणिअ")],
    "p508:e24": [("पच्चा</b>", "पच्चाअच्छ</b>"), ("अच्छ सक", "सक")],
    "p610:e26": [("<b>पुव्वि</b> <b>puvvi</b></hw>", "<b>पुव्विं</b> <b>puvviṃ</b></hw>")],
    "p621:e6": [("फड,्ड", "फड्डु")],
    "p624:e13": [("<b>फुंफुल</b> <b>phumphula</b></hw>", "<b>फुंफुल्ल</b> <b>phumphulla</b></hw>")],
    "p814:e14": [("विीवाहिग", "वीवाहिग")],
    "p946:e21": [("हइ्ड", "हिअड")],
    # compound elements
    "p11:e18": [("(अणु) °ट्ठिया स्त्री</reference>", "(अणु)</reference> °ट्ठिया स्त्री")],
    "p70:e1": [("°+क्खंत", "°क्खंत")],
    "p92:e1": [("°वत्त देखो <etymology>°पत्त</etymology>", "°वत्त देखो °पत्त")],
    "p61:e38": [("°स्त्री <etymology>°।", "°ा स्त्री <etymology>°ा")],
    "p83:e46": [("अ उज्झइ", "अवउज्झइ")],
    "p89:e25": [("°पोस [पुं पोष]", "°पोस पुं [°पोष]")],
    "p94:e9": [("°खाय न ख्यात निर्दोष", "°खाय न <etymology>°ख्यात</etymology> निर्दोष"), ("°त्थ वि <etymology>°र्थ</etymology> स्तविक", "°त्थ वि <etymology>°र्थ</etymology> वास्तविक"), ("°क्कमसो ओ", "°क्कमसो अ")],
    "p107:e9": [("°थिग्गलन", "°थिग्गल न")],
    "p192:e1": [("°+खंधी", "°खंधी")],
    "p226:e1": [("°वणमाल — पिय", "°वणमालपिय"), ("°किञ्च", "°किच्च")],
    "p244:e18": [("°+राग", "°राग")],
    "p233:e9": [("°स्त्री <etymology>°", "°ा स्त्री <etymology>°ा"), ("पुद्रल- विशेष", "पुद्गल-विशेष")],
    "p236:e1": [("°ट्ठि वा", "°ट्ठि वि"), ("°सिष्ट", "°सिट्ठ"), ("इन्द्र का यात्रा-विमान", "इन्द्र का एक यात्रा-विमान")],
    "p300:e1": [("२ रहग", "°रहग")],
    "p301:e49": [("°।वाइ पि", "°।वाइ वि")],
    "p314:e1": [("°देवविमान-विशेष", "देवविमान-विशेष"), ("(पउम ५९, )", "(पउम ५९, २)")],
    "p339:e32": [("खुज्जमाण देखो छु", "छुज्जमाण देखो छु")],
    "p348:e19": [("°घोस पवुं", "°घोस पुं")],
    "p351:e30": [("°म. मंत वि", "°म, °मंत वि"),
                 ("°हर पुं <etymology>°घर</etymology>", "°हर पुं <etymology>°धर</etymology>")],
    "p458:e8": [("°दस मिया", "°दसमिया")],
    "p484:e1": [("(महा। °सम्म पुं</reference>", "(महा)</reference>। °सम्म पुं"),
                 ("°न्यि वि", "°त्थि वि"),
                 ("देखो °चइ", "देखो °वइ")],
    "p498:e1": [("°बंध पुंट", "°बंध पुं")],
    "p531:e33": [("°हाट, दूकान", "हाट, दूकान")],
    "p598:e10": [("२ करंडग", "°करंडग")],
    "p680:e1": [("सयग, °सयय", "°सयग, °सयय"), ("ि, °वीहि स्", "ि, °वीही स्"), ("°कव्व देवो °मह — कव्व", "°कव्व देखो °मह-कव्व"),
                 ("°कूम्भ पुं <etymology>°कूम</etymology> कूमवितार",
                  "°कुम्म पुं <etymology>°कूर्म</etymology> कूर्मावतार"),
                 ("°परित्रा", "°परिन्ना"),
                 ("मह--द्दुम", "मह-द्दुम")],
    "p695:e24": [("°कवकृ", "कवकृ")],
    "p786:e14": [("°रुइ विट", "°रुइ वि")],
    "p828:e9": [("°देखो", "देखो")],
    "p861:e1": [("°दस न्नि", "°दस त्रि"), ("°चतक्तालिंस", "°चत्तालीस"),
                 ("देखो °ट्टि", "देखो °ट्ठि")],
    "p896:e27": [("°र ल वि", "°र, °ल वि")],
    "p900:e24": [("°वय नट", "°वय न")],
    "p904:e1": [(", मेयर न", "। °णयर न"), ("का गणधर", "का एक गणधर")],
    "p946:e13": [("°रव हाहाकार</etymology>", "°रव</etymology> हाहाकार")],
    # references
    "p446:e32": [("संवलत्थई' <reference>(? इ)</reference>। या'", "संवलत्थई (? इ) या'")],
    "p58:e20": [("पुं पर्यायार्थिक नय, अप्पि-", "पुं. पर्यायार्थिक नय; 'अप्पि-")],
    "p134:e30": [("<etymology>द</etymology>", "<etymology>दे</etymology>"),
                 ("आसिक्त, उप्पेलण", "आसिक्त; 'उप्पेलण")],
    "p329:e1": [("'चुक्कसंकेआ, 'चुक्कविणअम्मि", "'चुक्कसंकेआ', 'चुक्कविणअम्मि'")],
    "p322:e43": [("<etymology>दे</etymology> चारक", "<etymology>दे. चारक</etymology>")],
    "p486:e1": [("११ 'सूत्रकृताङ्ग सूत्र", "११ सूत्रकृताङ्ग सूत्र")],
    "p937:e35": [("६ 'लो', 'ग्रहण करो'", "६ लो, ग्रहण करो")],
    "p785:e2": [("श्रपडि)", "<reference>(पडि)</reference>")],
    "p826:e5": [("(ष °न्नाण", "। °न्नाण")],
    "p918:e35": [("श्रसम १५२)", "<reference>(सम १५२)</reference>")],
    "p664:e3": [("वकृ. 'मंतंत, मंतयंत'", "वकृ. मंतंत, मंतयंत")],
    "p403:e31": [("°णो", "°णी")],
    # inflected forms broken in two, or with a letter lost or misread
    "p40:e27": [("अणुम ज्जत्ता", "अणुमज्जित्ता")],  # the gap stands where the sign ि is written
    "p183:e42": [("डअत्तंत", "उअत्तंत")],  # "उअत्तंत देखो उव्वट्ट" is an article of its own
    "p206:e19": [("भवि- ओहलिही", "भवि. ओहलिही")],
    "p506:e29": [("पघं सावंत", "पघंसावंत")],
    "p529:e8": [("पडोय <reference>(? या)</reference>। रिज्जमाण", "पडोय (? या) रिज्जमाण")],
    "p578:e39": [("पसंसंत, पसंस, - माण", "पसंसंत, पसंसमाण")],
    "p638:e14": [("अब्बबो", "अब्बवी")],  # Uttarajjhāyā 23.21, the verse cited
    "p776:e39": [("वकृ.य विच्छाअंत", "वकृ. विच्छाअंत")],
    "p810:e1": [("। विहरित्तए, विहरिउ°", "। हेकृ. विहरित्तए, विहरिउं")],
    "p938:e11": [(">। हक्कारइ <r", ">। हक्कारह <r"), ("हक्का रिऊण", "हक्कारिऊण")],
    # articles that DDSA cut in two (see FRAGMENTS), and a headword with its label
    "p63:e30": [("<b>अभिणंदइ</b> <b>abhiṇandai</b></hw>",
                 "<b>अभिणंद</b> <b>abhiṇanda</b></hw> <category>सक</category>। अभिणंदइ")],
    "p281:e19": [("°पय</definition>", "°पय</definition> <category>न</category> <etymology>°पद</etymology> "
                  "गिरनार पर्वत का एक जल-तीर्थं <reference>(ती ३)</reference>।")],
    "p636:e40": [("२ नय भय, डर; 'न य बीहिअं</definition>",
                  "२ न. भय, डर; 'न य बीहिअं ममावि हु' <reference>(श्रा १४)</reference>।</definition>")],
    "p583:e20": [("<b>पासक</b> <b>pāsaka</b></hw>", "<b>पा</b> <b>pā</b></hw> <category>सक</category>")],
    "p874:e31": [("} समुपेह। वकृ.", "} <var>देखो समुपेह।</var> वकृ.")],
    # headwords run into the article before them, and a form printed with its variant syllable
    "p330:e32": [("चेते<etymology>ए</etymology> माण", "चेतेमाण, चेएमाण")],
    "p417:e4": [("।ष णिहाय पुं", "। णिहाय पुं")],
    "p734:e13": [("वओवउप्फ वओवत्थ = पुंन", "वओवउप्फ, वओवत्थ पुंन")],
    "p743:e1": [("वणि वणिअ } पुं", "वणि, वणिअ पुं")],
    # letters misread in a headword: its Sanskrit equivalent, its forms and its place in the
    # alphabet agree on the reading
    "p2:e41": [("अइदुस्ममा", "अइदुस्समा")],
    "p187:e4": [("उत्सण्हसाण्हेआ", "उस्सण्हसण्हिआ")],
    "p294:e13": [("<b>गिह्या<", "<b>गिम्हा<"), ("देखो गिह्य;", "देखो गिम्ह;")],
    "p468:e6": [("दुग्गाऐवी", "दुग्गाएवी")],
    "p500:e36": [("पंञ्जलि", "पंजलि")],
    "p512:e20": [("पज्जवथ्वाव", "पज्जवत्थाव")],
    "p551:e48": [("षरिकड्ढ", "परिकड्ढ")],
    "p919:e27": [("सुप्रासिर", "सुभासिर")],
    # the same in compounds
    "p67:e36": [("°मइय--°मय", "°मइय, °मय")],
    "p24:e18": [("°।वशिुद्धि", "°विशुद्धि")],
    "p95:e2": [("°संथडृ", "°संथड")],
    "p128:e15": [("°पञ्जत्ति", "°पज्जत्ति")],
    "p190:e32": [("°इशा", "°इआ"), ("[°नवति' संख्या", "[°नवति] संख्या")],
    "p235:e52": [("°ग्धे न", "°ग्घ न")],
    "p275:e43": [("°पइाठ्ठय", "°पइट्ठिय")],
    "p333:e5": [("°ज्ज्वी- निकाय", "°ज्जीवनिकाय")],
    "p382:e18": [("°गुम्भ", "°गुम्म")],
    "p422:e25": [("°इंद्रिय", "°इंदिय")],
    "p443:e2": [("°इंद्रिय", "°इंदिय")],
    "p454:e1": [("काङि्क्षन्", "काङ्क्षिन्")],
    "p465:e1": [("°सागरपन्नन्ति", "°सागरपन्नत्ति")],
    "p603:e1": [("°संवठ्टद", "°संवट्टग")],
    "p828:e1": [("°व्ख देखो", "°वक्ख देखो")],
    "p832:e1": [("°वणँ", "°वण")],
    "p945:e1": [("°वरभद्र", "°वरभद्द"), ("समुद्र का अधिष्ठाता", "समुद्र का एक अधिष्ठाता")],
    # the same in inflected forms
    "p13:e26": [("अक्वमंत", "अक्कमंत")],
    "p39:e45": [("अणुबंधीअमाणः", "अणुबंधीअमाण")],
    "p62:e31": [("अभिक्कब्म", "अभिक्कम्म")],
    "p75:e5": [("अल्लिग्रह", "अल्लिअइ")],
    "p75:e6": [("अळ्लि- अंत", "अल्लिअंत")],
    "p126:e11": [("आसासदिी", "आसासदि")],
    "p253:e3": [("कृ. कृत्थ", "कृ. कुत्थ")],
    "p334:e35": [("छड्डंच <reference>(भाग)", "छड्डंत <reference>(भग)"), ("(हे २, ३६; ४, स ९१", "(हे २, ३६; ४, ९१")],
    "p344:e17": [("जगडिड्ज्जंत", "जगडिज्जंत")],
    "p393:e20": [("णिग्ज्झिय", "णिगिज्झिय")],
    "p395:e24": [("णिश्छोडइत्ता", "णिच्छोडइत्ता")],
    "p414:e21": [("निसिरिज्जइष", "निसिरिज्जइ")],
    "p456:e54": [("दलृ- माण", "दलमाण")],
    "p531:e1": [(">। पणवइ <r", ">। पणवह <r"), ("(भव)", "(भवि)")],
    "p537:e20": [("पन्नविजच्जइ", "पन्नविज्जइ")],
    "p539:e24": [("प्रभासेइ", "पभासेइ")],
    "p569:e41": [("पलठ्ठइ", "पलट्टइ")],
    "p624:e16": [("<reference>(अ)</reference>", "<reference>(अप)</reference>")],
    "p671:e1": [("मणिणञ्जइ", "मण्णिज्जइ")],
    "p713:e9": [("रोज्छं", "रोच्छं")],
    "p741:e35": [("वडि्इत्था", "वड्ढित्था"), ("वाडे्ढउं", "वड्ढिउं")],
    "p762:e43": [("। कृ. वासिउं", "। हेकृ. वासिउं"), ("वार्सिंपु", "वासिंसु")],
    "p816:e4": [("विञेप्पि", "वुञेप्पि")],
    "p801:e22": [("विवड़ढमाण", "विवड्ढमाण")],
    "p932:e6": [("सेहावेयव् ", "सेहावेयव्व ")],
    # inflected forms whose first letters or stem DDSA misread; the headword shows the reading
    "p66:e12": [("<b>अभिड्ढेति</b> <b>abhiḍḍhēti</b></hw>",
                 "<b>अभिवड्ढे</b> <b>abhivaḍḍhē</b></hw> <category>सक</category>। अभिवड्ढेति")],
    "p417:e38": [("णोयावइ", "णेयावइ")],
    "p41:e25": [("अणुरंधिज्जइ", "अणुरुंधिज्जइ")],
    "p168:e42": [("उम्मुचंत", "उम्मुंचंत")],
    "p232:e42": [("कबलेइ", "कवलेइ"), ("कबलिज्जंत", "कवलिज्जंत")],
    "p477:e3": [("दुइज्जइ", "दूइज्जइ")],
    "p876:e1": [("समाअरइ", "समोअरइ"), ("समाअरंति", "समोअरंति")],
    "p882:e4": [("सविमी", "सविमो")],
    "p844:e31": [("संपडिवूह", "संपडिबूह")],
    "p814:e36": [("देखो वीस्सस", "देखो विस्सस"), ("विससंत", "वीससंत")],
    "p179:e6": [("देखो उबलंभ", "देखो उवलंभ")],
    "p683:e11": [("भिज्जंत, भिज्जमाण", "मिज्जंत, मिज्जमाण")],
    "p699:e12": [("भोआ- वेमि", "मोआ- वेमि")],
    "p699:e43": [("भोडसि", "मोडसि")],
    "p372:e48": [("जज्झंत", "डज्झंत")],
    "p126:e38": [("आलोट्ठुं", "आलेट्ठुं")],
    "p299:e19": [("गोण्हित्ता", "गेण्हित्ता"), ("गोण्हिअ", "गेण्हिअ")],
    "p819:e38": [("वढेत्ता", "वेढेत्ता")],
    "p426:e5": [("डतफडंत", "तडफडंत")],
    "p472:e28": [("ड्डम्मणाअंत", "दुम्मणाअंत")],
    "p487:e40": [("वसइ, वसउ", "धसइ, धसउ")],
    "p602:e5": [("फुंजइ", "पुंजइ")],
    "p637:e18": [("भुज्झमाण", "बुज्झमाण")],
    "p731:e16": [("ओहिआअइ", "लोहिआअइ")],
    "p869:e35": [("रमारभेज्जा", "समारभेज्जा")],
    "p931:e17": [("सेवेय व्व", "सेवेयव्व")],
    "p38:e44": [("अणुप विसंत", "अणुपविसंत")],
    "p173:e18": [("उव क्कामिज्जइ", "उवक्कामिज्जइ")],
    "p559:e48": [("परि भमिऊणं", "परिभमिऊणं")],
    "p137:e75": [("इईरंत", "उईरंत")],
    "p25:e21": [("भविअज्भोववजिहिइ", "भवि. अज्झोववजिहिइ")],
    "p745:e16": [("वद्धारत", "वद्धारंत")],
    "p817:e7": [("सेअइ", "वेअइ")],
    "p408:e38": [("निवट्टणाजा", "निवट्टएज्जा")],  # Sūyagaḍa 1.10.21, the verse cited
    "p422:e46": [("णाहवेइ", "ण्हवेइ")],
    "p423:e1": [("णहणेइ, णहाणेंति", "ण्हाणेइ, ण्हाणेंति")],
    "p702:e4": [("°।वद्धि", "°विद्धि")],
    "p257:e7": [("देखोदंत", "देखो दंत")],
    # part-of-speech labels misread as another letter, or holding the Sanskrit equivalent
    "p15:e18": [("<category>सि<", "<category>वि<")],
    "p60:e33": [("/?/पुं. <category>अभ्यास</category>",
                 "<category>पुं</category> <etymology>अभ्यास</etymology>")],
    "p73:e4": [("<category>क<", "<category>अक<")],
    "p98:e48": [("<category>अधिप</category>", "<etymology>अधिप</etymology>")],
    "p141:e1": [("<category>अस<", "<category>अक<")],
    "p149:e29": [("<category>हि<", "<category>वि<")],
    "p157:e40": [("<category>प<", "<category>न<")],
    "p166:e13": [("<category>वि[उद्भ्रान्त</category>",
                  "<category>वि</category> <etymology>उद्भ्रान्त</etymology>")],
    "p167:e1": [("<category>४<", "<category>न<")],
    "p278:e48": [("<category>क</category>", "")],
    "p188:e34": [("पूर्णिमा', तओ", "पूर्णिमा; 'तओ")],
    "p230:e2": [("'कल कल आवाज", "'कल कल' आवाज")],
    "p341:e32": [("<category>दे</category>", "<etymology>दे</etymology>")],
    "p376:e17": [("<etymology>अ</etymology>", "<category>अ</category>")],
    "p383:e10": [("<etymology>अ.</etymology>", "<category>अ</category>")],
    "p397:e2": [("<category>धि<", "<category>वि<")],
    "p416:e32": [("<category>त<", "<category>न<")],
    "p441:e26": [("<category>अत<", "<category>अक<")],
    "p465:e30": [("<category>विदीर्घित</category>",
                  "<category>वि</category> <etymology>दीर्घित</etymology>")],
    "p476:e6": [("<category>पि<", "<category>वि<")],
    "p509:e18": [("<category>(दे)</category>", "<etymology>दे</etymology>")],
    "p686:e29": [("<category>पि<", "<category>वि<")],
    "p705:e19": [("<category>वि</category> रण्ण", "<var>देखो रण्ण</var>")],
    "p733:e30": [("<category>देखो<", "<category>वि<")],
    "p762:e44": [("<category>एक<", "<category>अक<")],
    "p787:e8": [("<category>कि<", "<category>वि<")],
    "p865:e16": [("<category>पि<", "<category>वि<")],
    "p901:e32": [("<category>उ<", "<category>न<")],
    "p929:e31": [("<category>त<", "<category>न<")],
    "p929:e41": [("<category>तु<", "<category>पुं<")],
    # definitions, references and Sanskrit equivalents inside one another's tags
    "p3:e37": [("<category>१", "<definition>१"), ("<category>२", "<definition>२"),
               ("स्त्री °कम्बलशिला, कम्बला मेरु",
                "स्त्री <etymology>°कम्बलशिला, °कम्बला</etymology> मेरु")],
    "p55:e3": [("<etymology>पडि)</etymology>", "<reference>(पडि)</reference>")],
    "p61:e32": [("<reference>अनुग्रह, मेहरबानी अभि", "अनुग्रह, मेहरबानी <reference>(अभि")],
    "p64:e42": [("<category>स्त्री</category> <etymology>अभिणिवट्ट।</etymology>",
                 "<var>देखो अभिणिवट्ट।</var>")],
    "p143:e10": [("<reference>उनासी, ७९ कम्म", "उनासी, ७९ <reference>(कम्म")],
    "p147:e8": [("<etymology>उच्छिष्ट, जूठा</etymology>", "उच्छिष्ट, जूठा")],
    "p261:e42": [("<reference>आकुञ्चित, संकुचित पणह", "आकुञ्चित, संकुचित <reference>(पणह")],
    "p452:e1": [("।इय वि <etymology>।यत<", "°।इय वि <etymology>°।यत<"),
                ("।रण्ण न <etymology>।रण्य<", "°।रण्ण न <etymology>°।रण्य<")],
    "p490:e21": [("<etymology>वि</etymology> धुव = ध्रुव", "<category>वि</category> देखो धुव = ध्रुव")],
    "p534:e22": [("भग)। पत्तिएज्जा, पत्तिअ, पत्तिहि, पत्तिसु राय;",
                  "भग)</reference>। पत्तिएज्जा, पत्तिअ, पत्तिहि, पत्तिसु <reference>(राय;")],
    "p537:e14": [("<etymology>सुपा १५३; संति ५; महा)</etymology>",
                  "<reference>(सुपा १५३; संति ५; महा)</reference>")],
    "p586:e5": [("<etymology>विश्राम</etymology>", "विश्राम")],
    "p603:e15": [("(भग। हेकृ. पुच्छिउं, पुच्छि- त्तए (पि",
                  "(भग)</reference>। हेकृ. पुच्छिउं, पुच्छि- त्तए <reference>(पि")],
    "p714:e28": [("भवि। वकृ. रुच्चंत, रुच्चमाण (भवि;",
                  "भवि)</reference>। वकृ. रुच्चंत, रुच्चमाण <reference>(भवि;")],
    "p794:e28": [("टी, विमोय (ठा", "टी)</reference>, विमोय <reference>(ठा")],
    "p854:e2": [("संवेध संयोग; </etymology>", "संवेध</etymology> संयोग; ")],
    "p857:e4": [("शकटी` गाड़ी</etymology>", "शकटी</etymology> गाड़ी")],
    "p885:e1": [("°राग राग-सहित</etymology>", "°राग</etymology> राग-सहित"), ("°गारि गारिअ", "°गारि, °गारिअ")],
    "p12:e47": [("पेच्छामि तुज्भ्त कंतं", "'पेच्छामि तुज्झ कंतं")],
    "p22:e27": [("अजयं चरमाणो य पाणभूयाइ हिसइ", "'अजयं चरमाणो य पाणभूयाइ हिंसइ'")],
    "p35:e6": [("अणुगम्मइ तेण तर्हि", "'अणुगम्मइ तेण तहिं"), ("। 'अणुणोणु", "। अणुणोणु")],
    "p35:e26": [("जाण अलंकारसमो", "'जाण अलंकारसमो")],
    "p39:e38": [("जम्मि अविसरण", "'जम्मि अविसरण")],
    "p44:e33": [("अनुसार, अणु- सोयपट्ठिए बहुदणम्मि पडिसोयलद्धतक्खेणं'। पडिसोयमेव", "अनुसार; 'अणु- सोयपट्ठिए बहुजणम्मि पडिसोयलद्धलक्खेणं। पडिसोयमेव"), ("होउकामेणं।;", "होउकामेणं'")],
    "p83:e30": [("'तुंगं' अव- लोयणं चेव", "'तुंगं अव- लोयणं चेव'")],
    "p89:e20": [("'भव्वमणोसालूरं' नासइ दोसोवि जत्थाही[", "'भव्वमणोसालूरं नासइ दोसोवि जत्थाही'")],
    "p98:e7": [("अहियासइइ. अहियासए", "अहियासइ, अहियासए")],
    "p101:e33": [("प्रयों आइयवेंति", "प्रयो. आइयवेंति")],
    "p104:e35": [("<reference>नंदीटि. टिप्पनक</reference>", "<reference>(नंदीटि° टिप्पनक)</reference>")],
    "p115:e34": [("आयाविंत काल;", "आयाविंत <reference>काल</reference>;")],
    "p144:e12": [("'निद्दय' ! नियंबिणी", "'निद्दय ! नियंबिणी")],
    "p176:e20": [("उवणेमो। भि उवणेहिइ", "उवणेमो। भवि. उवणेहिइ")],
    "p184:e21": [("तुम्हाण 'देंताण", "'तुम्हाण देंताण")],
    "p195:e20": [("ओअत्ते कुंभमुहे", "'ओअत्ते कुंभमुहे")],
    "p208:e42": [("लज्जा चत्ता सीलं", "'लज्जा चत्ता सीलं")],
    "p217:e24": [("संसारभवकडिल्ले", "'संसारभवकडिल्ले")],
    "p231:e3": [("(षणह १, २; णाया) १, ८)", "<reference>(पण्ह १, २; णाया १, ८)</reference>")],
    "p300:e7": [("ग्वालिन, जो मयणभूमि", "ग्वालिन; 'जो मयणभूमि")],
    "p300:e33": [("वीणावंससणाहं", "'वीणावंससणाहं")],
    "p512:e8": [("देशो पज्जाय", "देखो पज्जाय")],
    "p583:e4": [("पहुप्पंतो, ' पहुप्पमाण", "पहुप्पंतो', पहुप्पमाण")],
    "p605:e30": [("वित्तिं' कप्पेति", "वित्तिं कप्पेति'")],
    "p639:e18": [("बुड्डतं बोलए अन्नं", "'बुड्डंतं बोलए अन्नं'")],
    "p713:e31": [("वकृय रुंचत", "वकृ. रुंचंत")],
    "p750:e48": [("अन्ने अकालमरणस्सभावओ", "'अन्ने अकालमरणस्सभावओ")],
    "p456:e33": [("</hw> ° <var>", "</hw> <var>")],
    "p779:e12": [("दिखो विज्जु", "देखो विज्जु")],
    "p786:e2": [("वित्तीसंखेवणं रसच्चाओ", "'वित्तीसंखेवणं रसच्चाओ'")],
    "p803:e23": [("चिंतामणिप्पभावा", "'चिंतामणिप्पभावा")],
    "p897:e1": [("साहारणट्ठा जदे", "'साहारणट्ठा जदे")],
    "p902:e16": [("नमो अरिहंताणं' यह", "'नमो अरिहंताणं' यह")],
    "p929:e21": [("दगेखो सेचणय", "देखो सेचणय")],
    "p948:e19": [("साहुलिहिलाओ त्ति शाखाभुजाः", "'साहुलिहिलाओ त्ति शाखाभुजाः'")],
    "p952:e2": [("होलं वाएह मे इत्थ; 'धर्मंवि ४४);", "'होलं वाएह मे इत्थ' <reference>(धर्मंवि ४४)</reference>;")],
    "p297:e7": [("गुणबुडि्ढ", "गुणवुडि्ढ")],
    "p531:e11": [("करना। पणमइ <reference>(हे ४, ३९)", "करना। पणामइ <reference>(हे ४, ३९)")],
    "p200:e36": [("ओयाडि्ढयंत", "ओयडि्ढयंत")],
    "p178:e19": [("उवरुज्झइस ", "उवरुज्झइ, ")],
    "p746:e39": [("वच्छिंतिस ", "वच्छिंति, ")],
    "p895:e21": [("साहंतस ", "साहंत, ")],
    "p307:e17": [("वकृ. घाएह", "घाएह"), ("वकृ. घाइयव्व", "कृ. घाइयव्व")],
    "p362:e25": [("वकृ. जोइयव्व", "कृ. जोइयव्व")],
    "p615:e27": [("वकृ. पेसवेयव्व", "कृ. पेसवेयव्व")],
    "p816:e11": [("संकृ. वुड्ढंत", "वकृ. वुड्ढंत")],
    "p853:e7": [("संकृ. संविट्ठेमाण", "वकृ. संविट्ठेमाण")],
    "p848:e37": [("वकृ. संभलि", "संकृ. संभलि")],
    "p746:e41": [("कृ. वयंत", "वकृ. वयंत")],
    "p790:e42": [("। कृ. विप्परियासंत", "। वकृ. विप्परियासंत")],
    "p563:e29": [("। कृ. परिवड्ढंत", "। वकृ. परिवड्ढंत")],
    "p104:e46": [("। कृ. आऊरयंत", "। वकृ. आऊरयंत")],
    "p199:e38": [("। कृ. ओभासमाण", "। वकृ. ओभासमाण")],
    "p107:e24": [("कवकृ. आघविज्जए", "कर्म. आघविज्जए")],
    "p126:e30": [("कर्मं. आसिच्चंत", "कवकृ. आसिच्चंत")],
    "p858:e19": [("कर्मं. सज्जीअंत", "कवकृ. सज्जीअंत")],
    "p521:e43": [("पडिबुज्झंत, पडिबुज्झइ", "पडिबुज्झंत")],
    "p494:e37": [("पइरिंसु पइरिंति", "पइरिंसु")],
    "p530:e14": [("स्त्री. °णी", "स्त्री. पणच्चमाणी")],
    "p817:e8": [("देखो वेअ = <reference>(वेद्य)</reference>, वेअणिज्ज, वेअणिय", "देखो वेअ = वेद्य, वेअणिज्ज, वेअणिय")],
    "p586:e51": [("पाढावणिज्ज.,", "पाढावणिज्ज,")],
    "p643:e27": [("स्त्री. — भत्ती", "स्त्री. भत्ती")],
    "p104:e25": [("आउ- लिज्जंत. आउलीअमाण", "आउ- लिज्जंत, आउलीअमाण")],
    "p119:e8": [("। आलविऊण", "। संकृ. आलविऊण")],
    "p486:e20": [("पकड़ना।ष धरइ", "पकड़ना। धरइ")],
    "p703:e6": [("स्मृत; ' रंधइ", "स्मृत:'। रंधइ")],
    "p593:e24": [("पासिमं = 'पश्य' <reference>(आचा", "पासिमं (= 'पश्य') <reference>(आचा")],
    "p682:e3": [("स्त्री. <etymology>°रिआ, °री</etymology>", "स्त्री. °रिआ, °री")],
    "p182:e9": [("इ, उवाइणावेंत वा", "इ, उवाइणावेंतं वा")],
    "p288:e28": [("इ, गरहइ <r", "इ, गरहह <r")],
    "p616:e35": [(" । पोक्करंत</v", " । पोक्करंति</v")],
    "p737:e41": [("इ, वच्चइ <r", "इ, वच्चउ <r")],
    "p811:e38": [(">, विहीरइ <r", ">, विहीरह <r")],
    "p849:e9": [("संभारेोइ", "संभारेह")],
    "p939:e1": [("ु, हणिअ <r", "ु, हणीअ <r"), ("हणणए", "हण्णए")],
    "p221:e1": [
        (">। °राई, °", ">। °राइ, °"),
        ("करनेवाला <reference>(जीव)</reference> <reference>(ठा", "करनेवाला <remark>(जीव)</remark> <reference>(ठा"),
    ],
    "p260:e37": [(">। °णाण, °", ">। °ण्णाण, °")],
    "p306:e4": [(">। °कुटी स्", ">। °कुडी स्")],
    "p531:e32": [("ि, °भूमि स्", "ि, °भूमी स्")],
    "p547:e1": [(">। °त्थ न ", ">। °त्त न ")],
    "p605:e12": [("त, °मंत वि", "त, °मंत्त वि"), ("(? णणं)", "(? ण्णं)")],
    "p608:e21": [(">। °त्थ, °", ">। °त्त, °"), ("(सूअ २, १, स २६)", "(सूअ २, १, २६)")],
    "p643:e21": [("द, °च्छंद पु", "द, °छंद पु")],
    "p673:e12": [(">। °सुन्दरी स्", ">। °सुंदरी स्")],
    "p688:e20": [("ी, °नयना स्", "ी, °नयणा स्")],
    "p739:e1": [(">। °सुन्दर पु", ">। °सुंदर पु"), ("देव-विमान <reference>(२५)", "देव-विमान <reference>(सम २५)")],
    "p754:e36": [("खो वहियाली; <", "खो वाहियाली; <")],
    "p491:e28": [("ा, °प्पभा स्", "ा, °प्पहा स्")],
    # found by reading the passages that no OCR text covers, and the left edge of every column, on the page
    "p29:e1": [("°दंसि वि <etymology>°दर्शिन्</etymology> सर्वज्ञ <reference>(सूअ १, ६)</reference>। °दंसि", "°दंसि")],
    "p72:e1": [("आन्तरिक — काम", "आन्तरिक शत्रु — काम")],
    "p129:e26": [("<b>āhēḍaga</b></hw>", "<b>āhēḍaga</b>, <b>आहेडय</b> <b>āhēḍaya</b></hw>")],
    "p263:e27": [("°वारिसिया स्त्री", "°वरिसिया स्त्री")],
    "p271:e3": [("<etymology>खणणणाय्</etymology>", "<etymology>खणखणाय्</etymology>")],
    "p340:e44": [
        ("<var>पुंस्त्री. अज, छाग, बकरा</var>",
         "<category>पुंस्त्री</category> <etymology>दे</etymology> अज, छाग, बकरा"),
    ],
    "p435:e3": [("<etymology>तिम्, . स्तिम्</etymology>", "<etymology>तिम्, स्तिम्</etymology>")],
    "p435:e12": [("देवी, स्त्री, देवता", "देवी, स्त्री देवता")],
    "p438:e13": [("°दिसा °दिसि", "°दिसा, °दिसि")],
    "p468:e1": [("दिग्गम्मं <", "दुग्गम्मं' <")],
    "p493:e7": [("उत्तम; धरणिधरवई'", "उत्तम; 'धरणिधरवई'")],
    "p515:e1": [("°गार पुं <etymology>°काल</etymology>", "°गार पुं <etymology>°कार</etymology>")],
    "p540:e1": [("(उवा; उवा)", "(उव; उवा)")],
    "p547:e5": [("<etymology>परि + अङ्ग</etymology>", "<etymology>परि + अङ्ग्</etymology>")],
    "p547:e12": [("धर्मंसम ५३१", "धर्मंसं ५३१")],
    "p569:e21": [("; पुन्नलयाण", "; 'पुन्नलयाण")],
    "p630:e19": [("<etymology>ज्वल</etymology>", "<etymology>ज्वल्</etymology>")],
    "p650:e15": [("भाविरदीहर — पवासदुहिया", "भाविरदीहरपवासदुहिया")],
    "p668:e27": [("पंडिच्च <reference>(लुपा २६", "पंडिच्चं' <reference>(सुपा २६")],
    "p701:e32": [
        ("<b>य्चिण</b> <b>yciṇa</b>, <b>य्चिश्च</b> <b>yciśca</b></hw> /?/(मा) (पै)",
         "<b>य्चिश</b> <b>yciśa</b> (मा), <b>य्चिश्त</b> <b>yciśta</b> (पै)</hw>"),
        ("चिठ्ठ=स्था", "चिट्ठ=स्था"),
    ],
    "p706:e8": [("°रमण पुं <etymology>°वल्लभ</etymology>", "°वल्लह पुं <etymology>°वल्लभ</etymology>")],
    "p755:e1": [("(हि १७; १, ४, २, १५", "(हि १७; सूअ १, ४, २, १५")],
    "p771:e25": [("(? टलविं)</reference> — टलाइं", "(? टलविं)</reference>टलाइं")],
    "p827:e1": [("५ कर्मं. <", "५ कर्म <")],
    "p828:e6": [("(गा ३९; ३९ अ)", "(गा ३६; ३९ अ)")],
    "p853:e1": [("अंग — मर्दंन-चप्पी", "अंग-मर्दंन — चप्पी")],
    "p862:e1": [("शस्त्र-औजार", "शस्त्र — औजार")],
    "p891:e1": [("°कार वि <etymology>°कार</etymology>", "°कार पुं <etymology>°कार</etymology>")],
    "p913:e5": [("<b>sukkilaya</b></hw>", "<b>sukkilaya</b>, <b>सुक्किल्ल</b> <b>sukkilla</b></hw>")],
    "p926:e23": [("<b>suhāa</b></hw>", "<b>suhāa</b>, <b>सुहाव</b> <b>suhāva</b></hw>")],
    "p624:e45": [("शस्त्र-विशेष; फुरफलगावरण- गाहिय", "शस्त्र-विशेष; 'फुरफलगावरण- गहिय")],
    "p646:e1": [("निकर; जइव्वं", "निकर; 'जइव्वं")],
    # part-of-speech labels: all were compared with the machine readings of the book, and these read on the page
    "p31:e48": [("<category>ति</category>", "<category>वि</category>")],
    "p79:e18": [("°व व <etymology>°वत्", "°व वि <etymology>°वत्")],
    "p81:e48": [("<category>तक</category>", "<category>सक</category>")],
    "p92:e28": [
        ("<category>स्त्री</category> <etymology>अश्रोतृ",
         "<category>वि</category> <etymology>अश्रोतृ"),
    ],
    "p200:e7": [("<category>व</category>", "<category>न</category>")],
    "p209:e21": [("<category>व</category>", "<category>वि</category>")],
    "p258:e16": [("°सक्खि न <etymology>°साक्षिन्", "°सक्खि वि <etymology>°साक्षिन्")],
    "p335:e37": [("<category>अख</category>", "<category>अक</category>")],
    "p403:e11": [("<category>नि</category>", "<category>न</category>")],
    "p413:e3": [("<category>व</category>", "<category>न</category>")],
    "p413:e46": [("°अर वि <etymology>°कर", "°अर पुं <etymology>°कर")],
    "p420:e19": [("<category>नि</category>", "<category>वि</category>")],
    "p463:e25": [("<category>सक</category>", "<category>अक</category>")],
    "p464:e2": [("<category>व</category>", "<category>न</category>")],
    "p552:e40": [("<category>सक</category>", "<category>अक</category>")],
    "p553:e37": [("<category>सक</category>", "<category>अक</category>")],
    "p553:e40": [("<category>सक</category>", "<category>अक</category>")],
    "p579:e45": [("<category>अक</category>", "<category>सक</category>")],
    "p615:e16": [("<category>अक</category>", "<category>सक</category>")],
    "p641:e7": [("<category>पुंने</category>", "<category>पुंन</category>")],
    "p693:e26": [("°लिय स्त्री <etymology>", "°लिय पुंस्त्री <etymology>")],
    "p697:e14": [
        ("<category>स्त्री</category> <etymology>मेढ्र",
         "<category>पुंस्त्री</category> <etymology>मेढ्र"),
    ],
    "p743:e15": [("°नाम पुं <etymology>°नामन्", "°नाम पुंन <etymology>°नामन्")],
    "p762:e45": [("<category>अक</category>", "<category>सक</category>")],
    "p795:e6": [("<category>व</category>", "<category>न</category>")],
    "p837:e36": [("<category>अक</category>", "<category>सक</category>")],
    "p839:e44": [("<category>ण</category>", "<category>न</category>")],
    "p840:e25": [("°हर पुं <etymology>°गृह", "°हर न <etymology>°गृह")],
    "p870:e16": [("<category>अक</category>", "<category>सक</category>")],
    "p870:e23": [("<category>अक</category>", "<category>सक</category>")],
    "p879:e12": [("<category>अक</category>", "<category>सक</category>")],
    "p887:e18": [("६ पुं. ", "६ पुंन. ")],
    "p891:e14": [("<category>अक</category>", "<category>सक</category>")],
    "p97:e9": [("<category>न</category>", "<category>वि</category>")],
    "p243:e7": [("<category>न</category>", "<category>वि</category>")],
    "p337:e39": [("<category>न</category>", "<category>पुं</category>")],
    "p379:e1": [("<category>न</category>", "<category>वि</category>")],
    "p567:e16": [("<category>स्त्री</category>", "<category>वि</category>")],
    "p686:e46": [("<category>स्त्री</category>", "<category>पुंस्त्री</category>")],
    "p750:e35": [("<category>पुं</category>", "<category>न</category>")],
    "p799:e13": [("<category>वि</category>", "<category>न</category>")],
    "p137:e41": [("उवसम=उव+शम्", "उवसम = उप + शम्")],
    # words and letters that only DDSA has
    "p228:e14": [("जात का एक पेड़", "जात का पेड़")],
    "p777:e26": [("विच्छोलिअं'ल", "विच्छोलिअं'")],
    # a word that DDSA has twice, and three that the book has twice
    "p446:e1": [("एक एक प्रसिद्ध", "एक प्रसिद्ध")],
    "p749:e27": [("आदि के के बाँक", "आदि के बाँक")],
    "p752:e27": [("हो हो वह", "हो वह")],
    "p793:e20": [("निषेध का का विधान", "निषेध का विधान")],
    # two articles for which DDSA repeats the text of the article before them
    "p422:e47": [
        ("<category>सक</category> <etymology>स्नपय्</etymology> नहलाना, स्नान कराना, नहलाना",
         "<category>न</category> <etymology>स्नपन</etymology> स्नान कराना, नहलाना"),
    ],
    "p489:e23": [("<category>स्त्री</category>", "<category>न</category>")],
    # labels of compounds that DDSA leaves out (36 others have none in the book either)
    "p31:e13": [("°णिहण, निहण <etymology>", "°णिहण, °निहण वि <etymology>")],
    "p400:e30": [("°पसिणवागरण <etymology>", "°पसिणवागरण वि <etymology>")],
    "p537:e1": [("°र, °रस. ब. <etymology>", "°र, °रस त्रि. ब. <etymology>")],
    # cross-references: each was looked up among all headwords and compounds, and compared with the machine readings
    "p4:e28": [("अइसंघाण", "अइसंधाण")],
    "p52:e9": [("पुर्वोक्त", "पूर्वोक्त")],
    "p196:e52": [("देखो आक्खंच", "देखो ओक्खंच")],
    "p210:e44": [("तथा कंडगा", "तथा कंडग")],
    "p229:e11": [("पूर्बोक्त", "पूर्वोक्त")],
    "p262:e42": [("= कुट्ठ्", "= कुट्ट्")],
    "p314:e2": [("चद-प्पभा", "चंद-प्पभा")],
    "p382:e20": [("-गुम्भ", "-गुम्म")],
    "p435:e1": [("देखो °पायणा", "देखो °पायण"), ("मच्छली, पकड़ने", "मच्छली पकड़ने")],
    "p460:e32": [("देखो दारण", "देखो दारग")],
    "p467:e39": [("देखो दुगुछ।", "देखो दुगुंछ।")],
    "p502:e27": [("देखो पगडढ", "देखो पगड्ढ")],
    "p513:e6": [("देखो प्रज्झुत्त", "देखो पज्झुत्त")],
    "p609:e15": [("देखो पुर°", "देखो पुरं")],
    "p659:e9": [("देखो भुंड़", "देखो भुंड")],
    "p677:e1": [("महा-ग्रह", "महा-गह")],
    "p677:e2": [("देखो त्तर", "देखो °त्तर")],
    "p745:e8": [("देखो वडढ", "देखो वड्ढ")],
    "p756:e19": [("देखो वायड़", "देखो वायड")],
    "p757:e16": [("देखो वाणि =", "देखो वणि =")],
    "p837:e18": [("देखो संजविअ", "देखो संजमिअ")],
    "p838:e5": [("= स + योजय्", "= सं + योजय्")],
    "p886:e24": [("और तिसरा", "और तीसरा")],
    # The book prints शुक्ल too, a slip: its article सुंक (p. 911) says "देखो सुक्क = शुल्क".
    "p912:e36": [("देखो सुंकं", "देखो सुंक"), ("<etymology>शुक्ल</etymology>", "<etymology>शुल्क</etymology>")],
    # quotation marks lost, or put before words of the definition
    "p163:e26": [("'उप्पलंग को चौरासीलाख", "'उप्पलंग' को चौरासी लाख")],
    "p202:e36": [("में ऊल'", "में 'ऊल'")],
    "p255:e23": [("बिड़ाल; जहा", "बिड़ाल; 'जहा")],
    "p327:e23": [("'घुंगची", "घुंगची")],
    "p515:e17": [("'पोटुलुं' 'पोटली'", "'पोटुलुं', 'पोटली'")],
    "p661:e29": [("; 'कलिका-सहित", "; कलिका-सहित")],
    "p879:e16": [("; 'आवाज, नाद", "; आवाज, नाद")],
    "p943:e3": [("त्वरा; 'हड़बड़ी. हलफल, शीघ्रता, हलहलओ", "त्वरा, हड़बड़ी, हलफल, शीघ्रता; 'हलहलओ")],
    "p406:e51": [("'जिसमें", "जिसमें")],
    "p410:e35": [("'क्षत", "क्षत")],
    "p447:e1": [("'खंभात नाम", "'खंभात' नाम")],
    "p481:e51": [("'चमड़े", "चमड़े")],
    "p537:e39": [("'पोते", "पोते")],
    "p566:e9": [("समाप्ति' पूर्णता", "समाप्ति, पूर्णता")],
    "p646:e33": [("'भालोडुं;", "'भालोडुं';")],
    "p665:e39": [("'चींटा", "चींटा")],
    "p745:e37": [("नयरंइह", "नयरं इह")],
    "p764:e5": [("में वहाण'", "में 'वहाण'")],
    "p767:e29": [("'गुजराती में वियावुं' 'वियायइ", "गुजराती में 'वियावुं'; 'वियायइ")],
    "p781:e18": [("'प्रतिषिद्ध", "प्रतिषिद्ध")],
    "p782:e11": [("'नश्वर", "नश्वर")],
    "p861:e9": [("'नवमालिका", "नवमालिका")],
    "p896:e28": [("बादशाह; पत्तो", "बादशाह; 'पत्तो")],
    "p105:e3": [("अन्नतर एणं", "अन्नतरएणं")],
    "p165:e42": [("उब्बं धंती", "उब्बंधंती")],
    "p492:e10": [("होली; धूलि", "होली; 'धूलि")],
    "p636:e22": [("'बीया; 'लाउ", "बीया; 'लाउ")],
    "p120:e48": [("मंते अत्थालोवे", "'मंते अत्थालोवे"), ("पियागमणे <reference>", "पियागमणे' <reference>")],
    "p390:e49": [("जेण खमासहिएणं", "'जेण खमासहिएणं"), ("निकायाणां <reference>", "निकायाणां' <reference>")],
    "p491:e6": [("लब्भं' पुणरवि देउं धुराणं", "लब्भं, पुणरवि देउं धुराणं'")],
    "p755:e10": [("चलणेसु निवडिऊणं", "'चलणेसु निवडिऊणं"), ("बंभणा <reference>", "बंभणा' <reference>")],
    "p889:e10": [("संभरियं चिय वयणं, 'ज", "'संभरियं चिय वयणं, ज")],
    "p543:e8": [("<reference>(.. ............... )</reference>", "")],  # the book has dots for the work too
    # quotations and Sanskrit words, second reading
    "p824:e20": [("व्युत् + व्यव + छिद्", "व्युत्, व्यव + छिद्")],
    "p938:e36": [("आदिअप्पा, भवि-", "आदिअप्पा भवि-")],
    # a long dash that DDSA reads as a hyphen
    "p768:e27": [("फाड़- खुलापन", "फाड़ — खुलापन")],
    # spellings of compounds, letter by letter
    "p863:e44": [("°सुगन्धा स्त्री", "°सुगंधा स्त्री")],
    # "(दे)" after a cross-reference names the deśya homonym, not a source
    "p889:e26": [("सामच्छ</var> <reference>(दे)</reference>", "सामच्छ = (दे)</var>")],
    # verb forms, cross-references and digits that DDSA put inside the brackets of a cited work
    "p38:e33": [
        ("<reference>(आचा)। वकृ. अणुपरियट्टमाण आचा)</reference>",
         "<reference>(आचा)</reference>। वकृ. अणुपरियट्टमाण <reference>(आचा)</reference>"),
    ],
    "p318:e37": [
        ("<reference>(विवे ४३; ४८९। वकृ. चमक्करंत विक्रक ६९)</reference>",
         "<reference>(विवे ४३; ४८)</reference>। वकृ. चमक्करंत <reference>(विक्र ९६)</reference>"),
    ],
    "p450:e47": [("(हे १, १६६)। २ ८९; भग", "(हे १, १६६; २, ८९; भग")],
    "p476:e13": [
        ("२४५; भवि. दुहिहिइ, दुब्भिहिइ (हे ४, २४५)</reference>",
         "२४५)</reference>। भवि. दुहिहिइ, दुब्भिहिइ <reference>(हे ४, २४५)</reference>"),
    ],
    "p517:e32": [
        ("<reference>(उवा; महा०। पडिक्कमे (श्रा ३; ५; पच्च १२)</reference>",
         "<reference>(उव; महा)</reference>। पडिक्कमे <reference>(श्रा ३; ५; पच्च १२)</reference>"),
    ],
    "p646:e34": [("१६४)। देखो भव्व)</reference>", "१६४)</reference>। देखो भव्व")],
    "p769:e33": [
        ("<reference>(हे ४, ३१। कर्मं. विउडिज्जंति (स ६७६)</reference>",
         "<reference>(हे ४, ३१)</reference>। कर्मं. विउडिज्जंति <reference>(स ६७६)</reference>"),
    ],
    "p789:e23": [
        ("<reference>(स ५१३। हेकृ. विपरिणामित्तए (उवा)</reference>",
         "<reference>(स ५१३)</reference>। हेकृ. विपरिणामित्तए <reference>(उवा)</reference>"),
    ],
    "p849:e16": [
        ("<reference>(संवेग ४), सम्भावेहि मोह २९)</reference>",
         "<reference>(संवेग ४)</reference>, सम्भावेहि <reference>(मोह २९)</reference>"),
    ],
    # words that stand in a definition by mistake, and letters that DDSA reads for a comma
    "p62:e16": [("</hw> <etymology>अभि</etymology>", "</hw> <category>अ</category> <etymology>अभि</etymology>")],
    "p64:e2": [("संकृ---अभिणिव्वट्टित्ता", "संकृ. अभिणिव्वट्टित्ता")],
    "p89:e19": [("(हे ३, स १४६", "(हे ३, १४६")],
    "p101:e46": [("बोलना; आइक्खइ", "बोलना। आइक्खइ")],
    "p142:e29": [("</reference>ष उच्छिप्पंत", "</reference>, उच्छिप्पंत")],
    "p143:e11": [("उद्+ गम्", "उद् + गम्")],
    "p289:e18": [("वंसी, स मछली", "वंसी, मछली")],
    "p439:e6": [("गु°+ खीसकोली", "गु° खीसकोली")],
    "p445:e24": [("</reference>ष तोडित्ता", "</reference>, तोडित्ता")],
    "p483:e9": [("। द्रोह देखो दोह", "। <hw>द्रोह</hw> देखो दोह")],
    "p487:e4": [("। हर देखो धर <reference>", "। °हर देखो °धर <reference>")],
    "p602:e32": [("। कोइल, °कोइलग", "। °कोइल, °कोइलग")],
    "p852:e26": [("मर्दंन- चप्पी", "मर्दंन — चप्पी")],
    "p950:e7": [("हुरंतीए' आदि <reference>", "हुरंतीए' <reference>")],
    # letters that DDSA adds to the numbers of a reference
    "p51:e20": [("(दे १, १८; से ६, व ३२", "(दे १, १८; से ६, ३२")],
    "p264:e35": [("(णाया १, ट १ २)", "(णाया १, १२)")],
    "p288:e6": [("(पउम ५९, ट २)", "(पउम ५९, २)")],
    "p544:e46": [("(पउम ९३, १९; गच्छ १, स २४)", "(पउम ९३, १९; गच्छ १, २४)")],
    "p643:e11": [("(सुर २, स १९१", "(सुर २, १९१"), ("भणणए", "भण्णए")],
    # a word of the definition in brackets, marked as a reference
    "p91:e4": [("रहित <reference>(जीव)</reference> <reference>(ठा", "रहित <remark>(जीव)</remark> <reference>(ठा")],
    "p159:e7": [("जाय वह <reference>(कर्म)</reference> <reference>(पणण", "जाय वह <remark>(कर्म)</remark> <reference>(पणण")],
    "p604:e28": [("शरीरवाला <reference>(जीव)</reference>, <reference>(पणण", "शरीरवाला <remark>(जीव)</remark> <reference>(पणण")],
    "p604:e29": [("शरीरवाला <reference>(जीव)</reference>, <reference>(आचानि", "शरीरवाला <remark>(जीव)</remark> <reference>(आचानि")],
    # a hyphen that DDSA reads as a long dash
    "p332:e54": [("चों — <reference>(? चो)</reference> वाल- याओ", "चों-<reference>(? चो)</reference>वालयाओ")],
    "p686:e62": [("वीरुणा — <reference>(? णी)</reference>", "वीरुणा-<reference>(? णी)</reference>")],
    "p798:e38": [("क्खिम — -'", "क्खिम —'")],
    # false full stops and commas inside definitions, labels without their stop, lost sense numbers
    "p27:e28": [("कर्म, 'अडखम्मि", "कर्म. 'अडखम्मि")],
    "p29:e35": [("°तुल्लवि <", "°तुल्ल वि <")],
    "p169:e10": [("<definition> भाफ निकलना", "<definition>२ भाफ निकलना")],
    "p178:e16": [("विशेष। बोलना", "विशेष बोलना")],
    "p286:e1": [("चिन्ता, करनेवाला", "चिन्ता करनेवाला")],
    "p358:e11": [("बिछाय। जाता", "बिछाया जाता")],
    "p455:e36": [("<definition>इन्द्रिय-</definition> निग्रह", "<definition>२ इन्द्रिय-निग्रह</definition>")],
    "p659:e25": [("बतलानेवाला। शास्त्र", "बतलानेवाला शास्त्र")],
    "p664:e5": [("स्त्री 'मंती", "स्त्री. 'मंती")],
    "p763:e34": [("मुँहवाला। एक", "मुँहवाला एक")],
    "p279:e43": [("(पउम ३, ५२)</reference> ऐरवत", "(पउम ३, ५२)</reference>। ऐरवत")],
    "p883:e3": [("२०८)</reference></definition> सर्वं-", "२०८)</reference>।</definition> सर्वं-")],
    # Sanskrit equivalents one letter away from a commoner word, looked up in the book.
    "p284:e1": [("<etymology>°+मृग</etymology>", "<etymology>°मृग</etymology>")],
    "p502:e32": [("°घर वि <etymology>°घर</etymology>", "°धर वि <etymology>°धर</etymology>")],
    "p758:e41": [("<etymology>°परिध</etymology>", "<etymology>°परिघ</etymology>")],
    "p861:e16": [("<etymology>सक्ति</etymology>", "<etymology>शक्ति</etymology>")],
    "p881:e27": [("<etymology>°घर</etymology>", "<etymology>°धर</etymology>")],
    "p928:e1": [("<etymology>°मालका</etymology>", "<etymology>°मालिका</etymology>")],
    # The book prints आसा as well; the word is ओसा 'dew', as the compound °चारण shows.
    "p187:e20": [("<var>देखो आसा</var>", "<var>देखो ओसा</var>")],
    # a form that is spelled like its headword but for the dot over it
    "p674:e1": [("मर <reference>(हे ३, १४१)", "मरं <reference>(हे ३, १४१)")],
    # -- the articles of the first import --
    "p1:e2": [("<var>देखो च</var> <category>अ</category>", "<category>अ</category> <var>देखो च</var>")],
    "p796:e18": [("ज्योतिष्क।</definition> <definition>देव-विशेष", "ज्योतिष्क देव-विशेष")],
    "p31:e8": [("<etymology>(प्राप)</etymology>", "<reference>(प्राप)</reference>")],
    "p178:e13": [("<var>देखो उव्वरिय</var> <etymology>दे</etymology>", "<var>देखो उव्वरिय = दे</var>")],
    "p466:e2": [("देखो दव = द्रु। कर्मं = दुयए</var>", "देखो दव = द्रु।</var> कर्म. दुयए")],
    "p863:e46": [("सृप्, ;", "सृप्;")],
    # The page has a gap after पाअ; the alphabet and the Sanskrit word show that an ओ is lost there.
    "p585:e1": [("<b>पाअ</b> <b>pāa</b></hw> /?/वगमण", "<b>पाओवगमण</b> <b>pāōvagamaṇa</b></hw>")],
    # a word of the definition in brackets, marked as a reference
    "p18:e22": [("<reference>(कोण) सम्बन्धी &gt;(अणु २१५)", "<remark>(कोण)</remark> सम्बन्धी <reference>(अणु २१५)")],
    "p37:e30": [("<reference>(चिनगारी)</reference>", "<remark>(चिनगारी)</remark>")],
    "p38:e1": [("<reference>(कर्म)</reference>", "<remark>(कर्म)</remark>")],
    "p63:e1": [("<reference>(गुरु का्)</reference>", "<remark>(गुरु का)</remark>")],
    "p3:e16": [("<reference>(अन्त)</reference>", "<reference>(अंत)</reference>")],
    "p11:e11": [("(पिण्ड)", "(पिंड)")],
    "p97:e11": [("(कप्पु; सण)", "(कप्पू; सण)")],
    "p104:e5": [("<reference>जैसे सिक्के में अक्षर</reference>", "<remark>(जैसे सिक्के में अक्षर)</remark>")],
    "p104:e18": [("<reference>?</reference>", "(?)")],
    "p105:e25": [("<reference>आच</reference>", "<reference>(आचा)</reference>")],
    "p108:e31": [("<reference>?</reference>", "(?)")],
    "p110:e55": [("<reference>जल तैल आदि</reference>", "<remark>(जल तैल आदि)</remark>")],
    "p113:e31": [("<reference>वस्त्रादि</reference>", "<remark>(वस्त्रादि)</remark>")],
    "p116:e39": [("<reference>तापस आदि</reference>", "<remark>(तापस आदि)</remark>")],
    "p138:e45": [("<reference>(अन्त)</reference>", "<reference>(अंत)</reference>")],
    "p253:e39": [("(कप्पु; पाअ)", "(कप्पू; पाअ)")],
    "p295:e38": [("(आवा)", "(आचा)")],
    "p399:e40": [("(पाआ; भवि)", "(पाअ; भवि)")],
    "p63:e46": [("<reference>(घर वगैरह (वव १, ६)", "<remark>(घर वगैरह)</remark> <reference>(वव १, ६)")],
    "p65:e4": [("<etymology>मकान</etymology>।", "<remark>(मकान)</remark>")],
    "p99:e53": [("<reference>(फलादि)</reference>", "<remark>(फलादि)</remark>")],
    "p143:e1": [("<reference>(घूप)</reference>", "<remark>(धूप)</remark>")],
    "p158:e39": [("<reference>(कर्म)</reference>", "<remark>(कर्म)</remark>")],
    "p178:e27": [("<reference>(सिक्कड)</reference>", "<remark>(सिक्कड)</remark>")],
    "p185:e37": [("<reference>(गुरु)</reference>", "<remark>(गुरु)</remark>")],
    "p192:e7": [("<reference>(जीव)</reference>", "<remark>(जीव)</remark>")],
    "p193:e48": [("<reference>(पत्रादि)</reference>", "<remark>(पत्रादि)</remark>")],
    "p200:e51": [("<reference>(जो दीक्षा दी जाय वह)</reference>", "<remark>(जो दीक्षा दी जाय वह)</remark>")],
    "p205:e53": [("<reference>मुनि</reference>; <reference>", "<remark>(मुनि)</remark> <reference>")],
    "p264:e41": [("<reference>(भडौंच)</reference>", "<remark>(भडौंच)</remark>")],
    "p312:e5": [("<reference>(लड़ी)</reference>", "<remark>(लड़ी)</remark>")],
    "p326:e20": [("<reference>(बूटीदार)</reference>", "<remark>(बूटीदार)</remark>")],
    "p326:e38": [("<reference>(नौक)</reference>", "<remark>(नाक)</remark>")],
    "p336:e39": [("<reference>(वृक्षादि)</reference>", "<remark>(वृक्षादि)</remark>")],
    "p370:e37": [("<reference>(कोंकण)</reference>", "<remark>(कोंकण)</remark>")],
    "p473:e46": [("<reference>(उदाहरण (दसनि १)", "<remark>(उदाहरण)</remark> <reference>(दसनि १)")],
    # cited works whose first word is Hindi, or that stand outside their brackets
    "p40:e42": [("(आउर, भवि)", "(आउ; भवि)")],
    "p157:e43": [("<reference>(नल- दव° रास° ऋषिवर्धन)</reference>", "<work>(नलदव° रास° ऋषिवर्धन)</work>")],
    "p345:e21": [("<reference>(भव)</reference>", "<reference>(भवि)</reference>")],
    "p427:e50": [("<reference>(दश वै° चू°, वसूदेवहिंडी, धम्मि- लहिंडी)</reference>",
                  "<work>(दश वै° चू°, वसुदेवहिंडी, धम्मिलहिंडी)</work>")],
    "p870:e17": [("<reference>(दश वै° वृद्ध° पत्र)</reference>", "<work>(दश वै° वृद्ध° पत्र)</work>")],
    "p709:e16": [("<category>संकृ.</category> चीरकर <reference>(नंदीटिप्पनक ग्रं थिम पादलिप्तकथा वैनयिकी बुद्धि विषयक)</reference>",
                  "<category>संकृ</category> चीरकर <work>(नंदीटिप्पनक ग्रंथिम पादलिप्तकथा वैनयिकी बुद्धि विषयक)</work>")],
    "p77:e20": [("<var>देखो अवक्करिस विसे</var> <reference>(१५८३)", "<var>देखो अवक्करिस</var> <reference>(विसे १५८३)")],
    # a quotation inside a reference, a full stop or a bracket that is lost
    "p16:e9": [("(से ९, ४१); 'उच्चागयठाणलट्ठसंठियं' (कप्प)</reference>",
                "(से ९, ४१)</reference>; 'उच्चागयठाणलट्ठसंठियं' <reference>(कप्प)</reference>")],
    "p407:e22": [("(कप्प; 'रयणमिव णिरुवलेबा' (पउम १४, ९४)</reference>",
                  "(कप्प)</reference>; 'रयणमिव णिरुवलेवा' <reference>(पउम १४, ९४)</reference>")],
    "p289:e5": [("<etymology>'गरुयरगत्ताए खिविऊण'</etymology>", "'गरुयरगत्ताए खिविऊण'")],
    "p48:e4": [("<reference>(मृच्छ २३६। °केरक वि</reference> <etymology>", "<reference>(मृच्छ २३६)</reference>। °केरक वि <etymology>")],
    "p319:e26": [("(दंस; आवम ३ दूत, जासूस (पाअ; भवि)</reference>", "(दंस; आवम)</reference>। ३ दूत, जासूस <reference>(पाअ; भवि)</reference>")],
    # labels of a dialect, or of a participle, that DDSA misreads or that stand in the wrong element
    "p4:e25": [("<etymology>अप</etymology>", "<reference>(अप)</reference>")],  # the book itself has [अप], [शौ]
    "p583:e33": [("<etymology>शौ</etymology>", "<reference>(शौ)</reference>")],
    "p709:e33": [("<etymology>चूपै. पै</etymology>", "<reference>(चूपै)</reference> <reference>(पै)</reference>")],
    "p460:e5": [("द्वा.स्य", "द्वाःस्थ")],
    "p106:e12": [("<reference>मा</reference>", "<reference>(मा)</reference>")],
    "p109:e23": [("<reference>अंशो</reference>", "<reference>(अशो)</reference>")],
    "p431:e41": [("<reference>(चुपै)</reference> <var>देखा दाटा</var>", "<reference>(चूपै)</reference> <var>देखो दाढा</var>")],
    "p508:e19": [("(शो)", "(शौ)"), ("निरीक्षित्त", "निरीक्षित")],
    "p511:e13": [("<reference>(आप)</reference>", "<reference>(अप)</reference>")],
    "p752:e3": [("<reference>(म)</reference>", "<reference>(मा)</reference>")],
    "p886:e12": [("<reference>(अप्)</reference>", "<reference>(अप)</reference>")],
    "p66:e25": [("<etymology>अभि- वुडि्ढत्ता</etymology>", "अभिवुड्ढित्ता")],
    "p823:e52": [("<etymology>कवकृ.</etymology>", "<category>कवकृ.</category>")],
    "p489:e6": [("धेखो", "देखो")],
    # words, labels and full stops that DDSA drops, doubles or puts in the wrong place
    "p99:e54": [("<var>अहीलास देखो अभिलास</var>", "<var>अहीलास देखो अहिलास</var>")],
    "p131:e18": [("। इंदियालीअ देखो इंद-जालिअ; '", "। <hw>इंदियालीअ</hw> देखो इंद-जालिअ; '")],
    "p337:e8": [("<category></category> <etymology>DOदे</etymology>", "<category>पुं</category> <etymology>दे</etymology>")],
    "p355:e41": [("जपा जासुमिण का वृक्ष, पुष्पप्रघान <reference>(पण्ण १, जासुयण णाया १, १)",
                  "जपा का वृक्ष, पुष्पप्रधान <reference>(पण्ण १, णाया १, १)")],
    "p397:e24": [("थूकना निट्ठुहसी", "थूकना। निट्ठुहसी")],
    "p422:e2": [("वस्त्र क, ा अञ्चल", "वस्त्र का अञ्चल")],
    "p457:e9": [("दिलाना दलयइ", "दिलाना। दलयइ")],
    "p604:e17": [("पिण्डीकृत एकत्रित", "पिण्डीकृत, एकत्रित")],
    "p655:e33": [("<category>अक</category>", "<category>अ</category>")],
    "p671:e31": [("<reference>(गा)</reference> <var>", "<var>")],
    "p850:e35": [("करनास मुग्ध होना संमुज्झइ", "करना, मुग्ध होना। संमुज्झइ")],
    "p929:e37": [("<var>देखो सिंभ</var>", "<var>देखो सिंधव</var> <reference>(विक्र ८९)</reference>। <hw>सेंभ</hw> <var>देखो सिंभ</var>")],
    # articles and words that DDSA leaves out, each read in the book
    "p13:e40": [("<reference>(दस ९, २)</reference>", "<reference>(दस ९, २)</reference>। <hw>अक्कूर</hw> पुं <etymology>अक्रूर</etymology> श्रीकृष्ण के चाचा का नाम <reference>(रुक्मि ४६)</reference>।")],
    "p117:e34": [("<reference>राय १०१</reference>।", "<reference>(राय १०१)</reference>। <hw>आरिय</hw> <var>देखो अज्ज = आर्य</var>। <reference>(भग; षड्; सुपा १२८; पउम १४, ३०; सुर ८, ९३)</reference>।")],
    "p120:e16": [("<reference>प्राकृ ७४</reference>।", "<reference>(प्राकृ ७४)</reference>। <hw>आलुंप</hw> सक <etymology>आ + लुम्प्</etymology> हरण करना। आलुंपह <reference>(आचा)</reference>।")],
    "p157:e30": [("<reference>(कुमा; सुपा ५४६)</reference>।", "<reference>(कुमा; सुपा ५४६)</reference>। <hw>उत्थिय</hw> <var>देखो उट्ठिय</var> <reference>(हे ४, १६; पि ३०)</reference>।")],
    "p520:e41": [("<reference>(आचा १, ८, ५, ४)</reference>।", "<reference>(आचा १, ८, ५, ४)</reference>। <hw>पडिन्नव</hw> सक <etymology>प्रति + ज्ञपय्</etymology> कहना। संकृ. पडिन्नवित्ता <reference>(कप्प)</reference>।")],
    "p533:e31": [("<reference>(कप्प)</reference>।", "<reference>(कप्प)</reference>। <hw>पत्तइअ</hw> वि <etymology>प्रत्ययित</etymology> विश्वस्त <reference>(भग)</reference>।")],
    "p534:e25": [("<reference>(ठा ४, ३; ठा ६ — पत्र ३५५)</reference>।", "<reference>(ठा ४, ३; ठा ६ — पत्र ३५५)</reference>। <hw>पत्तिअ</hw> पुंन <etymology>प्रत्यय</etymology> प्रत्यय, विश्वास <reference>(ठा ४, ३ — पत्र २३५; धर्म २)</reference>।")],
    "p714:e24": [("<reference>(षड्)</reference>।", "<reference>(षड्)</reference>। <hw>रुक्खिम</hw> पुंस्त्री <etymology>वृक्षत्व</etymology> वृक्षपन <reference>(षड्)</reference>।")],
    "p765:e10": [("<reference>(ठा १ — पत्र १९)</reference>।", "<reference>(ठा १ — पत्र १९)</reference>। <hw>विअइ</hw> <var>देखो विगइ = विकृति</var> <reference>(ठा १ — पत्र १९; राज)</reference>।")],
    "p858:e15": [("<var>देखो स-जोइ = स-ज्योतिष्।</var>", "<var>देखो संजुत्त</var> <reference>(पिंग)</reference>। <hw>सजोइ</hw> <var>देखो स-जोइ = स-ज्योतिष्।</var>")],
    "p927:e22": [("समीप की जगह <reference>(राय ८२)</reference>", "समीप की जगह <reference>(राय ८२)</reference>। <hw>सूई</hw> स्त्री <etymology>दे</etymology> मंजरी <reference>(दे ८, ४१)</reference>।")],
    "p23:e1": [("<reference>(वव १; णाया १, १३)</reference>।", "<reference>(वव १; णाया १, १३)</reference>। <hw>अजीरण</hw> <var>देखो अइन्न = अजीर्ण</var> <reference>(पिंड २७; पव १३१)</reference>।")],
    "p259:e23": [("पलाश का जमीन", "पलाश का पेड़ <reference>(दे २, ४५)</reference>। <hw>केआरिआ</hw> स्त्री <etymology>केदारिका</etymology> घासवाली जमीन")],
    "p900:e36": [("<reference>(राज)</reference>।", "<reference>(राज)</reference>। <hw>सिगाल</hw> <var>देखो सिआल</var> <reference>(सण)</reference>।")],
    "p244:e35": [("आदि बेचने चीजें", "आदि बेचने योग्य चीजें")],
    "p292:e13": [("</etymology> भू-सर्पण", "</etymology> भूमि में गमन, भू-सर्पण")],
    "p321:e39": [("साधु-धर्म-अहिंसा, सत्य और अपरि", "साधु-धर्म — अहिंसा, सत्य, अस्तेय और अपरि")],
    "p338:e30": [("<var>देखो = स्पृश्।</var>", "<var>देखो छिव = स्पृश्।</var>")],
    "p344:e28": [("का क्षुद्र, '", "का क्षुद्र अन्न; '")],
    "p378:e17": [("एक स्वनाम सुभट", "एक स्वनाम ख्यात सुभट")],
    "p388:e46": [("३ घट, कलश", "३ घट, घड़ा, कलश")],
    "p405:e55": [("आर-वर्जित", "आरम्भ-वर्जित")],
    "p425:e7": [("<var>देखो त = तर्क</var>", "<var>देखो तक्क = तर्क</var>")],
    "p446:e4": [("<reference>(अप)</reference> तुहार", "<reference>(अप)</reference> <var>देखो तुहार</var>")],
    "p601:e23": [("यंत्र से निकालनेवाला", "यंत्र से तेल निकालनेवाला")],
    "p605:e6": [("'अइ सुप्पइ णीसहेहिं", "'अइ सुप्पइ पंसुलि णीसहेहिं")],
    "p693:e30": [("४ समुद्र-विशेष।", "४ समुद्र-विशेष <reference>(राज)</reference>।")],
    "p735:e45": [("कलंक, <reference>", "कलंक, दाग <reference>")],
    "p825:e24": [("बोसरेज्जा, <reference>", "बोसरेज्जा, वोसिरे <reference>")],
    "p735:e22": [("वकृ. <reference>(ओघ", "वकृ. वन्दमाण <reference>(ओघ")],
    "p358:e13": [("देखो जर=ज।", "देखो जर = जॄ।")],
    "p371:e31": [("<reference>(बिच्छु)</reference> आदि", "<remark>(बिच्छू)</remark> आदि")],
    "p676:e23": [("वाञ्छना, महइ", "वाञ्छना। महइ")],
    "p118:e13": [("इकट्ठा करना, आरोलइ", "इकट्ठा करना। आरोलइ")],
    "p129:e37": [("पिटना आहोडइ", "पिटना। आहोडइ")],
    "p403:e37": [("रचना णिम्माणइ", "रचना। णिम्माणइ")],
    "p866:e23": [("मिलानाष समन्नेइ", "मिलानाष। समन्नेइ")],
    "p930:e33": [("कफ, सेम्हा, गरुई, <reference>", "कफ; 'सेम्हा गरुई' <reference>")],
    "p736:e29": [("देखो वय = व्।", "देखो वय = वच्।")],
    "p106:e6": [("दे आउल", "देखो आउल")],
    "p374:e1": [("देखी डुंब", "देखो डुंब")],
    "p539:e14": [("देखो पहाव — प्रभाव", "देखो पहाव = प्रभाव")],
    "p863:e47": [("= स- परिताप", "= स-परिताप")],
    "p868:e6": [("= स- महर्द्धिक", "= स-महर्द्धिक")],
    "p950:e23": [("°देखो हुण", "देखो हुण")],
    "p840:e11": [("जइ संताणो न संताणो", "जइ संताणो न नाम संताणो")],
    "p884:e28": [("१ क्षेत्र-गत <reference>", "१ क्षेत्र-गत धान्य <reference>")],
    # a quotation without its second mark in the book
    "p248:e11": [("'तुप्पाइं' को <reference>(? कु)</reference> उआइं", "'तुप्पाइं को (? कु) उआइं'")],
    "p787:e28": [("'अग्गिभयविहु' <reference>(? द्द)</reference> या", "'अग्गिभयविहु (? द्द) या'")],
    # brackets that name no work: an unknown "सक", and one that the book left empty
    "p340:e23": [(" <reference>(सक)</reference>", "")],
    "p510:e23": [(" <reference>(... )</reference>", "")],
    # labels of a form without their full stop, and an article run into the one before it
    "p137:e54": [("कृ उआलंभणिज्ज", "कृ. उआलंभणिज्ज")],
    "p374:e27": [("भवि</var>", "भवि.</var>")],
    "p630:e27": [("। बलमोडिअ देखो बलमोडिअ;", "। <hw>बलमोडिअ</hw> <var>देखो बलामोडिअ</var>;")],
    # "hasty (Setubandha 4.30)", after the cross-reference, is the rest of an article that the book has lost
    "p441:e41": [("। त्वरावाला, जल्दबाज <reference>(से ४, ३०)</reference>।", "।")],
    # words of the line that DDSA leaves out
    "p32:e29": [("न की गई वह", "न की गई हो वह")],
    "p236:e5": [("<category></category>", "<category>पुं</category>")],
    "p284:e24": [("का शिखर <reference>(जं ४)", "का एक शिखर <reference>(जं ४)")],
    "p316:e28": [("इस नाम का कुलकर", "इस नाम का एक कुलकर")],
    "p370:e9": [("<etymology>ठः कार</etymology> 'ठ' अक्षर", "<etymology>ठःकार</etymology> 'ठः' अक्षर")],
    "p374:e16": [("डोलाअंतM", "डोलाअंत")],
    "p606:e17": [("नगर का उद्यान", "नगर का एक उद्यान")],
    "p619:e7": [("किया हो, पौषध", "किया हो वह, पौषध")],
    "p688:e5": [("दिन का मुहुर्त्तं", "दिन का एक मुहुर्त्तं")],
    "p728:e18": [("<etymology>लेना</etymology> ग्रहण", "<etymology>ला</etymology> लेना, ग्रहण")],
    "p735:e35": [("किया गया हो", "किया गया हो वह")],
    "p821:e20": [("४ महा- हिमवंत पर्वंत का शिखर", "४ महा- हिमवंत पर्वंत का एक शिखर")],
    "p837:e9": [("महावीर के स दीक्षा", "महावीर के पास दीक्षा")],
    "p862:e29": [("</hw> <etymology>शाद्वलित", "</hw> <category>वि</category> <etymology>शाद्वलित")],
    "p906:e9": [("</hw> <etymology>शिविर", "</hw> <category>न</category> <etymology>शिविर")],
    "p376:e34": [("<etymology>अ.</etymology>", "<category>अ</category>")],
    "p382:e38": [("<etymology>अ.</etymology>", "<category>अ</category>")],
    # words of the line that DDSA puts in the wrong place, and labels that it misreads
    "p62:e29": [("अभिकाङि् क्षन्", "अभिकाङ्क्षिन्")],
    "p141:e10": [("कूड़ा, डालने", "कूड़ा डालने")],
    "p406:e45": [("पुरी — षोत्सर्गं", "पुरीषोत्सर्ग")],
    "p467:e48": [("दुjर्ग्रन्धि", "दुर्ग्रन्थि"), ("दुष्टग्रान्थि", "दुष्टग्रन्थि")],
    "p850:e14": [("प्रत्युपेक्षणा-निरी — क्षण", "प्रत्युपेक्षणा — निरीक्षण")],
    "p883:e10": [("देखो देखो", "देखो")],
    "p513:e42": [("<reference>(पै. चूपै)</reference>", "<reference>(पै)</reference> <reference>(चूपै)</reference>")],
    "p537:e2": [("<reference>(पै. चूपै)</reference>", "<reference>(पै)</reference> <reference>(चूपै)</reference>")],
    "p333:e10": [("<category>पुं</category>", "<category>पुंन</category>")],
    "p575:e37": [("<category>पुंन</category>", "<category>पुं</category>")],
    "p576:e30": [("<category>अक</category>", "<category>सक</category>")],
    "p609:e22": [("<category>पुंन</category>", "<category>पुं</category>")],
    "p791:e9": [("<category>पुं</category>", "<category>पुंन</category>")],
    "p860:e3": [("<category>पुंन</category>", "<category>पुं</category>")],
    "p923:e41": [("</hw> <etymology>सुविलास", "</hw> <category>वि</category> <etymology>सुविलास")],
    # The book has the labels of the two articles छुंद in each other's place.
    "p339:e29": [("<category>सक</category>", "<category>वि</category>")],
}
# Compound elements, Sanskrit equivalents and cited forms that DDSA misread.  Each was found by
# comparing a Prakrit word with the Sanskrit equivalent printed beside it, and settled from the
# definition, the parallel articles or the forms.  {…} stands for an <etymology> element.
WORDS = {}
for _line in """
p2:e46 °याण > °।याण
p4:e34 {अतिशायिन} > {अतिशायिन्}
p4:e44 °सविभाग > °संविभाग
p6:e20 अविष्ट > प्रविष्ट
p6:e20 °दाण > °।दाण
p6:e20 °रुइ > °रुह
p7:e19 {पूपय्} > {पूरय्}
p8:e22 {°खरिका} > {°।क्षरिका}
p10:e30 {°तमस} > {°तमस्}
p13:e47 अक्कोसितं > अक्कोसिंत
p14:e16 {°पुष्ठिका} > {°पृष्ठिका}
p17:e12 बीस > बीज
p18:e1 {°यशस} > {°यशस्}
p18:e1 °सिह पुं {°सिंह} > °सिंह पुं {°सिंह}
p18:e1 {शर्मन्} > {°शर्मन्}
p23:e10 {अजय} > {अजेय}
p24:e38 अघ्यापय् > अध्यापय्
p25:e21 अज्भोववजइ > अज्झोववज्जइ
p25:e21 अज्झोववजिहिइ > अज्झोववज्जिहिइ
p26:e2 °माइया > °भाइया
p26:e2 {°।दशोत्तर- शत्} > {°।दशोत्तरशत}
p26:e2 {अष्ठन्} > {अष्टन्}
p26:e20 {अष्ठादशन्} > {अष्टादशन्}
p27:e13 °मिजा > °मिंजा
p31:e10 अणहिले > अणहिल
p32:e51 {अनिवृत्तिं} > {अनिवृत्ति}
p33:e27 °वरइ > °विरइ
p34:e11 अणुयोगिक > अनुयोगिक
p34:e36 {अणु+कृ} > {अनु+कृ}
p36:e7 च्य् > च्यु
p37:e41 °।ग्रया > °।ग्र्या
p37:e41 °वोवाइय > °ोववाइय
p37:e41 °वोवाइयदसा > °ोववाइयदसा
p37:e41 °पोपातिक > °ौपपातिक
p37:e41 °पोपातिकदशा > °ौपपातिकदशा
p38:e33 अणुपरियाट्टित्ता > अणुपरियट्टित्ता
p38:e38 {अणुपरिहारिन्} > {अनुपरिहारिन्}
p39:e45 अणुबंधिटुं > अणुबंधिदुं
p40:e26 {द} > {दे}
p40:e28 अण- मन्निऊण > अणुमन्निऊण
p40:e39 अणमिणिज्जइ > अणुमिणिज्जइ
p41:e1 अणु- यतइ > अणुयत्तइ
p41:e32 अणुलिपित्तए > अणुलिंपित्तए
p43:e18 {अन + वेदय्} > {अनु + वेदय्}
p44:e17 अणुसांसति > अणुसासंति
p44:e33 अनुस्रोतस > अनुस्रोतस्
p44:e36 अणुस्सरतं > अणुस्सरंत
p45:e11 अणुहोईमाण > अणुहोईअमाण
p45:e11 अणुहोइअंत > अणुहोईअंत
p45:e18 {वाद} > {°वाद}
p45:e45 {अनोर्द्र} > {अनार्द्र}
p45:e45 मम वि > °मण वि
p45:e45 {मनस्क} > {°मनस्क}
p46:e6 तिर्थिक > तीर्थिक
p47:e5 अण्णेति > अण्णेंति
p47:e14 अणहाइ > अण्हाइ
p47:e16 अण्हेअण > अण्हेअअ
p47:e42 {°भवन्} > {°भवत्}
p47:e42 °भग > °भव
p48:e23 °लियोण > °।लोयण
p48:e24 °चिल > °।चल
p48:e24 °संल > °सेल
p49:e9 अत्थाह > अत्थाइ
p50:e21 °दाणवेरभण > °दाणवेरमण
p50:e21 °दाण > °।दाण
p50:e38 °मलग > °।मलग
p50:e50 अद्दद्देत्ता > अद्दहेत्ता
p51:e16 अद्दश्यीकरण > अदृश्यीकरण
p51:e18 °ढ़िय > °।ढय
p51:e18 {°ढ़िक} > {°।ढक}
p51:e18 {°ष्टमि} > {°।ष्टम}
p51:e18 {°मां/?/अश्यिका} > {°सांकाश्यिका}
p51:e18 °मागहा, °ही > °मागहा, °मागही
p51:e18 {°हारवभासमहाभद्र} > {°हारावभासमहाभद्र}
p52:e9 °पंच्चक्खाण > °पच्चक्खाण
p58:e10 भाप् > भाष्
p58:e36 कम > क्रम्
p58:e43 अप्फोडत > अप्फोडंत
p60:e28 अब्बाअच्छइ > अब्भाअच्छइ
p62:e22 {°प्रज्ञाप्ति} > {°प्रज्ञप्ति}
p62:e27 अभिक्खेज्जा > अभिकंखेज्जा
p63:e6 अभिगिज्झंति > अभिगिज्झंत
p64:e2 {अनिर् + वृत्} > {अभिनिर् + वृत्}
p64:e5 {अभिनिषधा} > {अभिनिषद्या}
p64:e44 वेश्य् > वेशय्
p65:e9 स्त्रु > स्रु
p66:e7 अभिवड्ढमो > अभिवड्ढामो
p66:e47 अभिसंरत > अभिसरंत
p67:e34 °त्तं > °त्त
p67:e36 {°+वल्लरि, °री} > {°वल्लरि, °री}
p68:e1 °विई > °।वई
p68:e1 °लिय > °।लय
p68:e25 °दस > °जस
p68:e25 °वाहइ > °वाहण
p69:e39 अस्प्रत् > अस्मत्
p72:e4 °णोमि > °णेमि
p72:e14 °सांसण > °सासण
p72:e20 °भि > °।भ
p72:e20 °महामद्द > °महाभद्द
p72:e20 °कतं > °कंत
p72:e22 °भि > °।भ
p73:e19 °सह > °सहा
p75:e37 {अबकुब्ज्} > {अवकुब्ज्}
p76:e9 पेण > षेण
p77:e40 अबगुणेजा > अवगुणेज्जा
p79:e11 °सुर > °सर
p80:e20 {अवसपृष्ट} > {अवस्पृष्ट}
p80:e22 अबपूरंति > अवपूरंति
p80:e31 {अबबोधक} > {अवबोधक}
p80:e31 अबबोध-कारक > अवबोध-कारक
p80:e46 अबमण्णंति > अवमण्णंति
p82:e1 ह्रि > ।ह्न
p82:e1 °दाक्षण > °दक्षिण
p82:e1 °पार्ष्ण > °पार्ष्णि
p82:e32 अवरुडिऊण > अवरुंडिऊण
p82:e32 अव- रंडिज्जइ > अवरुंडिज्जइ
p83:e1 अबलंबणिय > अवलंबणिय
p83:e1 अवलंविअव्व > अवलंबिअव्व
p83:e6 {अबलम्बित} > {अवलम्बित}
p86:e23 अवहोलन > अवहोलंत
p89:e8 °पूब्बावरत्त > °पुव्वावरत्त
p90:e39 °मृष् > °मृष
p91:e8 °मत वि > °मंत वि
p91:e19 °सुर > °सर
p91:e22 असमाक्षित > असमीक्षित
p92:e7 {°क्षि्} > {°।क्ष}
p92:e33 °कुमारं > °कुमार
p93:e12 °यर पुं {°दर} > °।यर पुं {°।दर}
p93:e29 श्वत् > श्वस्
p94:e5 {अधम्} > {अधस्}
p94:e9 हिइं अ > अहइं अ
p95:e2 प्रवृतत > प्रवृत्त
p95:e2 {नुपूर्बी} > {°नुपूर्वी}
p95:e2 {ऋतु} > {ऋजु}
p95:e2 {°सुत्र} > {°सूत्र}
p95:e10 °विछिअ > °विंछिअ
p95:e18 अभिऊलइ > अहिऊलइ
p96:e32 अहिज्जिंउं > अहिज्जिउं
p96:e43 अ धि > अधि
p97:e32 द्र > द्रु
p98:e23 {दे. अहारिन्, अह्वीमनस्} > {दे. अहारिन्, अह्रीमनस्}
p99:e31 अहिसिचिऊण > अहिसिंचिऊण
p100:e15 °पुरसिगा > °पुरिसिगा
p101:e8 कृप् > कृष्
p101:e17 आअहुइ > आअड्डइ
p101:e33 अ + दा > आ + दा
p101:e33 आइयवेंति > आइयावेंति
p101:e34 °तित्थथर > °तित्थयर
p102:e10 {आत्मद्धि} > {आत्मर्द्धि}
p103:e1 {°वराभासभद्र} > {°वरावभासभद्र}
p103:e36 धृत् > वृत्
p103:e36 आउट्ठिऊण > आउट्टिऊण
p103:e37 कुटट् > कुट्ट्
p104:e28 {आखुली > {आकुली
p104:e42 °घरमाला > °घरसाला
p104:e44 आउ- डइ > आऊडइ
p105:e17 आओ- घेहि > आओधेहि
p105:e41 आगम > आगस
p106:e31 आगमिता > आगमित्ता
p107:e1 °सूय > °सुय
p107:e3 कराय् > कारय्
p107:e4 °त्थं > °त्थ
p107:e30 आघसावेज > आघसावेज्ज
p108:e36 आडेवेत्ता > आडोवेत्ता
p109:e8 {°पुरप} > {°पुर}
p111:e11 आधरिंसहि > आधरिसहि
p111:e38 आबंधत > आबंधंत
p112:e27 आमंतमाण > आमंतेमाण
p112:e33 आमज्जेज > आमज्जेज्ज
p113:e35 {°घ्र} > {°घ्न}
p113:e35 {°रक्ष्} > {°रक्ष}
p114:e21 आअणणेइ > आअण्णेइ
p115:e31 °भडंग > °भंडग
p115:e31 {°क्षिपणी} > {°।क्षेपणी}
p116:e16 यं वि {°ज} > °य वि {°ज}
p120:e47 लेपय् > लोपय्
p121:e13 अ+पद् > आ+पद्
p121:e15 आवज्जइ > आवज्जई
p122:e21 °णुआंग > °णुओग
p123:e29 आविहवह > आविहवइ
p124:e10 °रोह > °।रोह
p125:e16 श्री > श्रि
p125:e29 आसएज्जा > आसाएज्जा
p127:e22 व्रूञ् > ब्रूञ्
p127:e45 आहाराहि > आहराहि
p128:e7 आहिंज्जंति > आहिज्जंति
p128:e34 आहिडंत > आहिंडंत
p129:e8 हवे > ह्वे
p129:e19 आहुणिज्जमाम > आहुणिज्जमाण
p129:e26 आखेड > आखेट
p131:e1 °कोउ > °केउ
p131:e1 °भूण > °भूइ
p131:e1 वंज्जा > °वज्जा
p132:e11 °लाट्ठ > °लट्ठि
p132:e11 °भिति > °भित्ति
p135:e24 {ध्रा} > {घ्रा}
p139:e43 उन्+कृ > उत्+कृ
p140:e6 लम्वय् > लम्बय्
p140:e37 क्दृ > कॄ
p141:e5 °सिणिय > °।सणिय
p142:e29 उक्खइप्पंत > उक्खिप्पंत
p142:e29 उक्खइ- प्पमाण > उक्खिप्पमाण
p142:e36 उत्कुत्त > उत्कृत्त
p143:e16 उग्गमाण > उग्गममाण
p143:e23 निन्त > नन्त
p144:e15 {उद् + गृ} > {उद् + गॄ}
p144:e21 °किय > °ीकय
p144:e21 [°कृत] > [°ीकृत]
p149:e17 {द} > {दे}
p149:e43 उज्जाहित्ता > उज्जहित्ता
p150:e38 उज्जइ > उज्झइ
p150:e38 उज्झिजमाण > उज्झिज्जमाण
p151:e18 [°पवेश] > [°ोपवेश]
p152:e23 ढायय् > डायय्
p152:e36 उड्डिअत > उड्डिअंत
p154:e17 {उत् + तृ} > {उत् + तॄ}
p154:e18 त > तॄ
p157:e40 उदच्चन > उदञ्चन
p158:e1 ['वस्ति] > [°वस्ति]
p158:e9 °यिल > °।यल
p159:e1 उदीरिसुं > उदीरिंसु
p159:e22 °वित्त > °।वत्त
p159:e28 उद् उप + द्र > उद्, उप + द्रु
p161:e24 उद्धटुटु > उद्धट्टु
p162:e10 पु > पॄ
p162:e18 उद्धूव्वंत > उद्धुव्वंत
p163:e27 {उत्पलङ्क} > {उत्पलाङ्ग}
p164:e9 उप्पादिअमाण > उप्पादीअमाण
p164:e18 उप्पसिंति > उप्पासिंति
p164:e41 उत्पीडन > उत्पीडित
p165:e19 उप्फ- णिंस्संति > उप्फणिस्संति
p165:e19 उप्फणिसु > उप्फणिंसु
p165:e41 भृज् > मृज्
p166:e4 उद्ब्रूड़ > उद्ब्रुड
p166:e4 निब्रूड > निब्रुड
p166:e42 उब्भिंदय > उब्भिंदिय
p167:e7 उब्भिअइ > उब्भुअइ
p169:e14 उयट्ठेंति > उयट्टेंति
p169:e25 °स्त्रि > °।स्त्र
p172:e7 उल्लोध्रय > उल्लोध्रय्
p172:e18 उल्लाइ > उल्हाइ
p172:e47 {उप + क्लृ} > {उप + क्लृप्}
p172:e52 {अव + कृ} > {अव + कॄ}
p173:e22 उरक्खडाविंति > उवक्खडाविंति
p174:e39 उवतरामो > उवचरामो
p174:e39 उवचंरित > उवचरंति
p175:e28 उवट्ठमेह > उवट्ठवेह
p175:e28 उवट्ठमेत्तए > उवट्ठवेत्तए
p175:e42 नक्षर्य् > नर्त्तय्
p175:e42 उवणाच्चिज्जमाण > उवणच्चिज्जमाण
p176:e33 उवत्थुणति > उवत्थुणंति
p177:e11 उव- निक्खोवियव्व > उवनिक्खेवियव्व
p177:e35 {उव + कृ} > {उप + कृ}
p177:e36 उवयिरिज्जंत > उवयरिज्जंत
p178:e19 उवरुझिज्जइ > उवरुंधिज्जइ
p179:e1 उलवभंत > उवलभंत
p179:e22 उवज्जइ > उववज्जइ
p179:e22 उव्वज्जिहिइ > उववज्जिहिइ
p179:e37 उफवज्जमाण > उपवज्जमाण
p180:e22 उवसंपज्जिता > उवसंपज्जित्ता
p180:e47 उवसोमेइ > उवसामेइ
p182:e14 उवागाच्छित्ता > उवागच्छित्ता
p182:e20 उबादिएत्ता > उवादिएत्ता
p182:e20 उवादियमाण > उवादीयमाण
p182:e26 उवायणावित्तेए > उवायणावित्तए
p184:e7 {उद्वर्त्तिन} > {उद्वर्त्तित}
p185:e27 उव्विलइ > उव्विवइ
p186:e1 बेल्ल् > वेल्ल्
p186:e21 °कूढ > °कूड
p186:e33 °गा > °गार
p186:e44 उस्सकइत्ता > उस्सक्कइत्ता
p189:e7 {उस्त्र} > {उस्र}
p189:e40 {उच्छवास} > {उच्छ्वास}
p190:e18 °रिह > °।रह
p190:e32 °लं > °ल
p191:e1 °णिउय > °।णउय
p191:e1 °सीइ > °।सीइ
p191:e1 °सीइविह > °।सीइविह
p191:e1 °यर पुं {°दर} > °ोयर पुं {°ोदर}
p191:e1 °यरा स्त्री {°दरा} > °ोयरा स्त्री {°ोदरा}
p191:e1 °स > °सि
p191:e1 ° त्तरसय > °त्तरसय
p192:e1 दिशोत्तरशततम > दशोत्तरशततम
p192:e1 °विण्ण > °।वण्ण
p192:e1 °वलि > °।वलि
p192:e1 °ली > °।वली
p192:e1 °वलीपविभत्ति > °।वलीपविभत्ति
p192:e1 {°चत्तारिंश} > {°चत्वारिंश}
p192:e1 {°सप्तम} > {°सप्तत}
p192:e1 °हिच्च > °।हच्च
p192:e1 {°हित्य} > {°।हत्य}
p192:e1 °दिस > °।दस
p192:e1 {°दिशन्} > {°दशन्}
p192:e1 °यिय > °।यय
p192:e1 {°यित} > {°।यत}
p192:e1 {°पञ्चाशत्तम्} > {°पञ्चाशत्तम}
p192:e1 °मोस वि {°मर्श} > °।मोस वि {°।मर्श}
p192:e1 °सडिय > °साडिय
p192:e9 वंशति > विंशति
p192:e9 °सीइ > °।सीइ
p192:e9 °सी > °।सी
p192:e9 {°सप्तम} > {°सप्तत}
p192:e9 {°पञ्चास} > {°पञ्चाश}
p192:e9 {षष्ट} > {°षष्ट}
p193:e57 °वाइण > °वाहण
p194:e20 एवावत् > एतावत्
p195:e23 {अव + तृ} > {अव + तॄ}
p196:e5 {प + वारय्} > {अप + वारय्}
p197:e8 ओघि- न्हित्ता > ओगिन्हित्ता
p198:e7 {ध्रा} > {घ्रा}
p198:e7 ओजिम्इइ > ओजिम्हइ
p199:e47 °काट्ठ > °कोट्ठ
p201:e5 {अव + तृ} > {अव + तॄ}
p202:e12 ओलुडइ > ओलुंडइ
p203:e22 ओयवंत > ओवयंत
p204:e38 {अव + तृ} > {अव + तॄ}
p205:e13 ओसरेहि > ओसारेहि
p205:e36 ओसुभइ > ओसुंभइ
p205:e49 {अव + तृ} > {अव + तॄ}
p207:e2 अबधि > अवधि
p207:e31 {कवि} > {°वर}
p208:e18 °सय > °।सय
p209:e28 {°शौल} > {°शैल}
p210:e21 °मुखी स्त्री {°मुरवी} > °मुरवी स्त्री {°मुरवी}
p210:e21 मुही° > °मुही
p211:e5 {उत् + कृ} > {उत् + कॄ}
p211:e12 कडुअंत > कंडुअंत
p211:e44 कँदइ > कंदइ
p211:e44 भूखा, > भूका.
p213:e13 °गगुग > °गरुग
p214:e32 {कच्छु} > {कच्छू}
p215:e13 व्रुड् > ब्रुड्
p215:e33 {कर्मान्त} > {°कर्मान्त}
p215:e33 °दळ > °दल
p216:e8 °जम्मतेओग > °जुम्मतेओग
p216:e8 {°युग्मञ्योज} > {°युग्मत्र्योज}
p216:e8 {°दि} > {°।दि}
p218:e15 कणाइ > कणइ
p218:e17 {°भक्ष्} > {°भक्ष}
p219:e1 °वली > °।वली
p219:e7 °वली > °।वली
p219:e7 °ली > °।ली
p219:e7 °भ न {°भ} > °।भ न {°।भ}
p219:e20 °कुडय > °कुंडय
p220:e8 शष्शुली > शष्कुली
p220:e8 °देय > °देव
p220:e8 {°जयसिहदेव} > {°जयसिंहदेव}
p221:e1 °आरोल > °ओराल
p221:e1 सप > सर्प
p221:e32 कर्त्तृ > कर्तृ
p222:e13 °यंस > °।यंस
p222:e13 {°वतंस} > {°।वतंस}
p222:e33 °वड़िसया > °वडिंसया
p222:e33 {°वतंसक} > {°।वतंसक}
p222:e33 {°वतंसिका} > {°।वतंसिका}
p222:e33 °ट्ठं > °ट्ठ
p222:e33 {°वृक्ष्} > {°वृक्ष}
p223:e33 कम्मामाण > कम्ममाण
p224:e3 {°वितंसक} > {°।वतंसक}
p224:e3 °अर > °।अर
p224:e3 °गर > °।गर
p224:e3 °पीड > °।पीड
p224:e3 °मेल > °।मेल
p224:e9 स्वष् > स्वप्
p225:e1 किल्बप > किल्बिष
p225:e1 °दाण > °।दाण
p225:e1 °जीव > °।जीव
p225:e1 {°विषाक} > {°विपाक}
p226:e1 {°वनभालप्रिय} > {°वनमालप्रिय}
p226:e26 {कदलि, °लि} > {कदलि, °ली}
p226:e42 काहँ > काहं
p228:e33 °धरणट्टाण > °धरणट्ठाण
p228:e44 करिसंइ > करिसइ
p229:e22 कलह > कलइ
p229:e36 {°वालूका} > {°वालुका}
p231:e10 °ओजञ्योज > °ओजत्र्योज
p232:e44 {कबलन} > {कवलन}
p232:e45 {कबलित} > {कवलित}
p232:e53 °त्थ > °त्त
p233:e36 °हि > °।हि
p234:e20 {काश्यय} > {काश्यप}
p234:e38 कहोवेइ > कहावेइ
p236:e1 °संसा > °।संसा
p236:e1 °वट्ट > °।वट्ट
p236:e1 {°दुधा} > {°दुघा}
p236:e1 °रुअ > °रूअ
p237:e27 कारयतं > कारयंत
p239:e1 {°वितंसक} > {°।वतंसक}
p239:e1 °वडिसग > °वडिंसग
p239:e1 °परिपाय > °परियाय
p241:e27 किज्जत > किज्जंत
p242:e29 धृर > धर
p242:e31 कृच्छ > कृच्छ्र
p242:e36 {कीट्ट} > {किट्ट}
p243:e4 {°घोस} > {°घोष}
p243:e4 °सिट्ट > °सिट्ठ
p244:e38 {कृ} > {कॄ}
p245:e24 क्लिम् > क्लम्
p246:e50 कीणिस्सँ > कीणिस्सं
p248:e1 °प्पवयणिय > °प्पावयणिय
p248:e24 °कौञ्च > क्रौञ्च
p249:e4 °वरोभीस > °वरोभास
p251:e11 {कुक्षिम्भारि} > {कुक्षिम्भरि}
p253:e20 भाप् > भाष्
p254:e6 °गर > °।गर
p254:e33 °आरी > °अरी
p254:e33 {क्षेत्र} > {°क्षेत्र}
p255:e5 करुलहि > कुरुलहि
p255:e12 {°वितंसक} > {°।वतंसक}
p255:e12 °वडिसय > °वडिंसय
p255:e12 °यार > °।यार
p255:e12 °जीव > °।जीव
p255:e12 °रिय पुं {°य} > °रिय पुं {°र्य}
p255:e12 °य न {°य} > °।य न {°।य}
p255:e12 {°शौल} > {°शैल}
p255:e12 {°शौलजा} > {°शैलजा}
p256:e35 °साल > °साला
p256:e38 कृ. कुर्व > कृ, कुर्व्
p256:e38 कुव्वतं > कुव्वंत
p256:e39 °ग्गानयर > °ग्गनयर
p256:e39 {°प्र} > {°ग्र}
p258:e12 कजंत > कूजंत
p258:e16 °हिच्च > °।हच्च
p258:e16 {हत्य} > {°।हत्य}
p260:e5 {°रेपु} > {°रिपु}
p260:e18 {कीदृक्ष्} > {कीदृक्ष}
p265:e2 °चूण्ण > °चुण्ण
p268:e40 °डीकय > °ीकय
p269:e23 °सलि > °सालि
p271:e26 °कुडंग्गाम > °कुंडग्गाम
p271:e26 °कुडंपुर > °कुंडपुर
p272:e9 °यार > °।यार
p272:e21 {खण्टय्} > {खरण्टय्}
p274:e33 खत > खंत
p274:e35 खाउग्गि- णण — ' > 'खाउग्गिण्ण — '
p275:e16 °वत्तिव > °वत्तिय
p275:e44 खिखेइ > खिंखेइ
p277:e1 {क्षिण} > {क्षीण}
p277:e4 °द्दम > °द्दुम
p278:e2 खुड्डक्कए > खुडक्कए
p278:e6 खुड्डक्कइ > खुडुक्कइ
p280:e31 खोट्टिज्जतं > खोट्टिज्जंत
p280:e48 खोमित्तए > खोभित्तए
p284:e1 {°ढय} > {°ढ्य}
p286:e1 °जीव > °।जीव
p286:e1 °हरिदं > °हरिंद
p286:e1 °विच्छेइय > °।वच्छेइय
p286:e1 °विच्छेदय > °।वच्छेदय
p286:e1 °विच्छेयय > °।वच्छेयय
p286:e1 {°विच्छेदक} > {°।वच्छेदक}
p286:e1 {तस्} > {°तस्}
p287:e16 गतूण > गंतूण
p287:e16 गतु > गंतुं
p288:e5 °णिगइअ > °णुगइअ
p288:e6 °रोह > °।रोह
p288:e6 °वीहि > °वीही
p288:e28 गरणीय > गरहणीय
p289:e15 °वेवाय > °ोववाय
p289:e15 {°पपात} > {°ोपपात}
p289:e32 {°शव} > {°।श्व}
p291:e33 {गौ} > {गै}
p292:e8 °यार > °।यार
p292:e8 {नुग्राम} > {°।नुग्राम}
p293:e2 °मंतं > °मंत
p293:e22 {ग्राह्} > {ग्राह}
p293:e47 गिज्जइ > गिज्झइ
p294:e14 {गृ} > {गॄ}
p294:e25 ग > गॄ
p294:e27 गलै > ग्लै
p294:e39 °सम > °।सम
p295:e29 गुंजाल्लइ > गुंजोल्लइ
p296:e5 गिम्फ् > गुम्फ्
p296:e5 गुंफुंत > गुंफंत
p297:e1 °यर > °।यर
p297:e1 {°ढय} > {°ढ्य}
p297:e1 {°श्रेणी} > {°श्रेणि}
p298:e19 गुलगुँछइ > गुलगुंछइ
p298:e35 गुलुगुलंत > गुलुगुलंति
p299:e19 गेणिहस्सइ > गेण्हिस्सइ
p299:e19 गेरणीअ > गेण्हीअ
p299:e30 {°वत} > {°वत्}
p299:e30 °सम > °।सम
p299:e30 °गार > °।गार
p300:e1 °कलंजय > °किलंजय
p300:e1 °णेसज्जा > °णिसज्जा
p300:e1 {°ग्रह्} > {°ग्रह}
p303:e2 °जिरि > °गिरि
p305:e4 {°यन्व} > {°यन्त्र}
p305:e27 घतइ > घत्तइ
p306:e1 {° र} > {°पूर}
p306:e28 घल्लति > घल्लंति
p308:e14 घुघुघुघुघुघेंन > घुघुघुघुघुघेंत
p308:e28 घुर्ण् > घूर्ण्
p311:e1 विशंतितम > विंशतितम
p311:e1 °पञ्चासत् > °पञ्चाशत्
p311:e1 °चत्वारिशत् > °चत्वारिंशत्
p311:e1 {°पष्टितम} > {°षष्टितम}
p312:e44 °पज्जोओ > °पज्जोअ
p314:e1 {°सवत्सर} > {°संवत्सर}
p314:e1 °सूबरपासणिया > °सूरपासणिया
p314:e1 °कत > °कंत
p314:e1 °दार्शनिका > °दर्शनिका
p314:e2 °विदी > °।वदी
p314:e2 °उड्ढ > °उडु
p315:e30 °वर्त्तित्व > °वर्तित्व
p316:e5 सामाचारो > सामाचारी
p316:e5 °समायारी > °सामायारी
p316:e13 {°शाली} > {°शाला}
p316:e23 चक्खोअंत > चक्खीअंत
p316:e28 °ल्लोणणलेस्स > °ल्लोयणलेस्स
p318:e46 °चंव > °चंच
p319:e6 धर्मन् > चर्मन्
p319:e6 °खण्डित > °खण्डिक
p319:e6 {°वृक्ष्} > {°वृक्ष}
p319:e14 {चर्मेष्ठक} > {चर्मेष्टक}
p319:e16 चयंच > चयंत
p320:e9 °यार > °।यार
p320:e9 °चरित्त न > °।चरित्त न
p325:e22 चिट्टंत > चिट्ठंत
p325:e22 चिट्ठिंउं > चिट्ठिउं
p325:e32 चिणिंहिइ > चिणिहिइ
p327:e2 चरय् > चिरय्
p327:e3 चरिम् > चिरम्
p328:e39 चुबिज्जंत > चुंबिज्जंत
p329:e43 चुलचुलतं > चुलचुलंत
p329:e50 चुलुकुलइ > चुलुचुलइ
p330:e9 °वडिसग > °वडिंसग
p330:e23 चूलक > चूलिक
p330:e32 चेराइ > चेएइ
p333:e5 {षाण- मासिक} > {षाण्मासिक}
p333:e5 {°पञ्चाश्} > {°पञ्चाश}
p333:e5 °न्नवइ > °न्नउइ
p333:e6 छबि > छवि
p334:e2 नवुर्त्तन > नुवर्त्तन
p334:e35 छड्डित्त > छड्डित्तु
p335:e6 °{पताका} > {°पताका}
p335:e38 {°रुह्} > {°रुह}
p337:e35 छेंच्छं > छेच्छं
p337:e35 {छिंद्} > {छिद्}
p337:e51 छिग्गादि > छिग्गदि
p338:e25 °ग्रन्थ् > °ग्रन्थ
p339:e32 छुच्छुक्करेति > छुच्छुक्करेंति
p340:e17 °यारिय > °।यरिय
p342:e13 {यष्टि} > {यष्टृ}
p344:e1 °वेस > °।वेस
p344:e1 °दित्ति न {°दीप्त} > °दित्त न {°दीप्त}
p344:e1 °दित्तिय > °दित्तय
p344:e1 {°दिप्तक} > {°दीप्तक}
p344:e1 {यक्ष्} > {यक्ष}
p344:e1 {°महभद्र} > {°महाभद्र}
p344:e1 °मंडलप्रविभक्ति > °मण्डलप्रविभक्ति
p344:e1 {°ग्रह्} > {°ग्रह}
p346:e1 °विवाय > °।ववाय
p346:e13 °नदण > °नंदण
p346:e27 {यज्ञ्} > {यज्ञ}
p346:e27 {°जीय} > {°ज्ञीय}
p347:e37 °लिय > °।लय
p347:e44 °ज्जुणभंजणा > °ज्जुणभंजग
p348:e16 °णंद > °।णंद
p348:e19 °विह > °।वह
p349:e13 {जृ} > {जॄ}
p349:e32 जलितं > जलिंत
p350:e1 °सय पुंन > °।सय पुंन
p350:e1 °लल्लिर > °लिल्लिर
p350:e1 °णीलि > °णीली
p350:e1 °विच्छय > °विच्छुय
p351:e3 मव्य > मध्य
p351:e3 मघ्या > मध्या
p353:e18 {कणे} > {°कर्ण}
p354:e4 {ज्ञापयू} > {ज्ञापय्}
p354:e14 गाम > याम
p357:e1 °बिब > °बिंब
p357:e1 °{हर्ष} > {°हर्ष}
p361:e11 युझियव्व > जूझियव्व
p363:e6 {पक्ष्} > {पक्ष}
p365:e9 झँझणक्कइ > झंझणक्कइ
p365:e43 झडाप्पिवि > झडप्पिवि
p366:e9 झरई > झरइ
p366:e22 झहहलइ > झलहलइ
p366:e31 °चिधय > °चिंधय
p367:e24 झिययामाण > झियायमाण
p367:e42 झुंज्झंत > झुज्झंत
p367:e44 झुगुप्स् > जुगुप्स्
p369:e45 °गइ स्त्री {°कृति} > °।गइ स्त्री {°।कृति}
p370:e25 {°सत्थ} > {°सत्य}
p370:e31 ठाइउण > ठाइऊण
p373:e43 डुंड्डल्लइ > डुंडुल्लइ
p374:e9 डेलंत > डोलंत
p375:e42 ढुँढुल्लइ > ढुंढुल्लइ
p376:e22 {नौरात्म्य} > {नैरात्म्य}
p378:e1 °धोस > °घोस
p378:e1 {°वृक्ष्} > {°वृक्ष}
p378:e1 {°बृद्ध} > {°वृद्ध}
p378:e14 {°वतसंक} > {°वतंसक}
p378:e21 {°संत्सर} > {°संवत्सर}
p380:e44 णभिज्जंत > णमिज्जंत
p382:e12 °कूबर पुं > °कूवर पुं
p382:e20 णलिग > णलिण
p383:e31 °गामीणी > °गामिणी
p383:e31 {केतुमण्डित} > {°केतुमण्डित}
p383:e50 {ज्ञति} > {ज्ञाति}
p384:e16 °महावीर > °महावर
p385:e1 °विरणिज्ज > °।वरणिज्ज
p385:e1 °यार > °।यार
p385:e1 °वरण > °।वरण
p385:e5 {°विघ} > {°विध}
p385:e25 न्याय्य > न्याय
p385:e28 {°कल} > {°कुल}
p387:e20 {°रुह्} > {°रुह}
p388:e7 णिच्छंत > णिअच्छंत
p388:e7 णिच्छिऊण > णिअच्छिऊण
p388:e7 णिच्छइ > णिअच्छइ
p388:e8 णिच्छइत्ता > णिअच्छइत्ता
p388:e32 णित्तावेहि > णिअत्तावेहि
p388:e38 णिअंदत > णिअदंत
p389:e25 {नियमाक} > {नियामक}
p389:e37 णिउं- जोअसि > णिउंजीअसि
p389:e45 ब्रूड् > ब्रुड्
p390:e46 णिंकाय > णिकाय
p391:e1 णिंकिंतए > णिकिंतए
p391:e22 णिक्कंदइ > निक्कंदइ
p392:e10 णिक्कारेइ > णिक्कोरेइ
p392:e29 निक्खेवे > निक्खिवे
p394:e26 °लोअ > °।लोअ
p394:e26 °लोग > °।लोग
p394:e26 °लोव > °।लोव
p395:e16 णच्छुभित्ता > णिच्छुभित्ता
p395:e39 {निर् + जृ} > {निर् + जॄ}
p396:e41 णिज्झइ > णिज्झाइ
p396:e51 णिज्झाडइ > णिज्झोडइ
p397:e1 णिठट्ठअइ > णिट्टुअइ
p398:e1 णिण्णहवइ > णिण्हवइ
p398:e23 {निर् + तृ} > {निर् + तॄ}
p398:e52 °वित्त > °।वत्त
p398:e52 °सिट्ठ > °ोसिट्ठ
p398:e52 {°वशिष्ट} > {°।वशिष्ट}
p399:e37 धाट्य > धाटय्
p400:e31 {निःस्पष्ट} > {निःस्पृष्ट}
p401:e36 णिवुड्डिज्जंत > णिबुड्डिज्जंत
p401:e44 णिव्व- लइ > णिब्बलइ
p401:e55 णिब्भच्छेजा > णिब्भच्छेज्जा
p402:e4 निभेर > निर्भर
p404:e23 णिक्खइ > णिरक्खइ
p406:e29 णिरणिसइ > णिरिणासइ
p406:e52 {णिरुक्त} > {निरुक्त}
p407:e26 णिरु- बारइ > णिरुवारइ
p408:e1 {नी + ली} > {नि + ली}
p408:e1 णिलिजिज्जा > णिलिज्जिज्जा
p408:e12 {निर्लज्जमन्} > {निर्लज्जिमन्}
p408:e39 णिवट्टंच > णिवट्टंत
p410:e1 {निबृद्धि} > {निवृद्धि}
p410:e41 {°धिकराणकी} > {°धिकरणिकी}
p412:e12 {निर्वृष्ट} > {निर्विष्ट}
p412:e28 विस् > विश्
p413:e4 णिव्वेट्टंत > णिव्वेट्ठंत
p413:e17 णिव्वोलन > णिव्वोलइ
p413:e50 णिसमा > णिसम
p416:e35 णिहतिंसु > णिहत्तिंसु
p417:e38 णेउण > णेऊण
p418:e18 °हर पुं {°धि} > °हि पुं {°धि}
p418:e18 °कर पुं {°कर} समुद्र > °।कर पुं {°।कर} समुद्र
p420:e7 नीहरई > नीहरइ
p422:e36 णाल्लेइ > णोल्लेइ
p422:e36 णोल्लज्जंत > णोल्लिज्जंत
p423:e9 ण्हादेइ > ण्हावेइ
p423:e36 °मंजिया > °मिंजिया
p424:e10 {तण्डूल} > {तण्डुल}
p424:e11 °वाई > °वाइ
p425:e13 तक्कइ > तक्खइ
p428:e8 °तभ > °तम
p428:e8 {तमप्पभा} > {तमप्रभा}
p428:e45 {तृ} > {तॄ}
p428:e48 तरई > तरइ
p428:e48 {तृ} > {तॄ}
p428:e49 {°माल्लिहायन} > {°मल्लिहायन}
p429:e7 {तरक्ष्} > {तरक्ष}
p430:e26 °पवभत्ति > °पविभत्ति
p433:e1 {°जङ्गं} > {°जङ्घ}
p433:e26 ताबेंति > तावेंति
p435:e1 °चंत्ता > °चत्ता
p435:e1 चंत्वारिंशत् > चत्वारिंशत्
p435:e1 °मालिआ > °मासिआ
p435:e1 {°पञ्चाश्} > {°पञ्चाश}
p435:e1 °वइआ > °वहआ
p435:e1 {°पष्ट} > {°षष्ट}
p435:e12 °लिय > °।लय
p435:e12 °हावइ > °।हिवइ
p435:e12 {°सारत्} > {°सरित्}
p436:e7 तिक्कालिज्जंति > तिक्खालिज्जंति
p441:e26 तुयट्टेंजा > तुयट्टेज्जा
p441:e40 {°देहापञ्जरण} > {°देहापिञ्जरण}
p441:e40 °देहापिंजरण > °देहपिंजरण
p442:e34 °लिय > °।लय
p443:e2 °चत्वारिशत् > °चत्वारिंशत्
p445:e1 °मंढण > °मंडण
p445:e1 {त्रैलोक्क} > {त्रैलोक्य}
p445:e45 झलार > झालर
p448:e2 थराथराअमाण > थरथराअमाण
p448:e6 °कुक्कडियंड > °कुक्कुडियंड
p449:e15 नृ़प् > तृप्
p449:e29 {°वलिका} > {°।वलिका}
p450:e47 स्वविर > स्थविर
p450:e47 °वलि > °।वलि
p452:e24 वलमिका > वलभिका
p454:e11 °पचवन्न > °पंचवन्न
p455:e1 {°धनुष} > {°धनुष्}
p455:e36 {°धर्} > {°धर}
p461:e10 °णिल > °।णल
p461:e10 °निल > °।नल
p461:e26 °व्युत्क्रुान्तिक > °व्युत्क्रान्तिक
p461:e31 °वित्त > °।वत्त
p461:e36 {चक्रसार} > {°चक्रसार}
p462:e36 °बंधं > °बंध
p462:e38 {दिष्टया} > {दिष्ट्या}
p463:e31 पृथकत्व > पृथक्त्व
p464:e12 °वेरमाण > °वेरमण
p464:e12 °गइद > °गइंद
p464:e12 {°क्र- वाल} > {°चक्रवाल}
p464:e29 °वली > °।वली
p464:e29 °ली > °।ली
p465:e24 °उ, °उय वि {°युष्, °युष्क्र} > °।उ, °।उय वि {°।युष्, °।युष्क}
p465:e29 {°क्ष्} > {°क्ष}
p466:e11 {द्वयक्षर} > {द्व्यक्षर}
p467:e1 °वह > °।वह
p468:e19 {द्विचक} > {द्विचक्र}
p470:e20 {द्विपक्ष्} > {द्विपक्ष}
p471:e38 °पूसभित्त > °पूसमित्त
p471:e38 {°पुष्य- भित्र} > {°पुष्यमित्र}
p472:e11 दुसइ > दुमइ
p474:e27 °वित्त > °।वत्त
p475:e39 दस्समाण > दुस्समाण
p476:e16 °विह > °।वह
p477:e13 दूभिज्जइ > दूमिज्जइ
p477:e33 {दूष्} > {दुष्}
p478:e31 देंवइ > देवइ
p479:e1 °णंद > °।णंद
p479:e1 °णंदा > °।णंदा
p479:e1 °सणंत्ती > °सण्णत्ती
p479:e1 {°रक्ष्} > {°रक्ष}
p479:e1 {°परिध} > {°परिघ}
p479:e1 {धिपति} > {°।धिपति}
p479:e1 {°किल्विष} > {°किल्बिष}
p479:e1 {°किल्विषीया} > {°किल्बिषीया}
p480:e26 {°विकाशिक} > {°।वकाशिक}
p481:e19 {°द्विपदी} > {द्विपदी}
p481:e44 °सुह > °मुह
p484:e1 {°श्रा} > {°श्री}
p484:e1 {°विह} > {°।वह}
p484:e1 °वह > °।वह
p484:e1 °वंत्त > °वत्त
p484:e13 °कुडिस > °कुडिल
p484:e16 धनुष > धनुष्
p485:e13 धमधमाअत > धमधमाअंत
p486:e1 °त्थित्थयर > °तित्थयर
p486:e1 °रुह > °रुइ
p486:e1 {°घोस} > {°घोष}
p486:e1 {°स्तिरकाय'} > {°स्तिकाय}
p486:e1 {°ध्यानिन} > {°ध्यानिन्}
p486:e1 {°कथिन} > {°कथिन्}
p486:e1 °हिगारि > °।हिगारि
p487:e28 °ख > °रव
p488:e3 धाअति > धाअंति
p489:e26 °मंतं > °मंत
p490:e13 धीराअत > धीराअंत
p492:e9 {°जङ्ग} > {°जङ्घ}
p492:e9 °कंलब > °कलंब
p492:e14 वत्ति > वर्त्ति
p495:e1 पइसारिइ > पइसारइ
p495:e46 °वइआ > °वइया
p496:e1 °गर > °।गर
p496:e1 °वइवेइया > °वरवेइया
p497:e22 पउस्ससिं > पउस्ससि
p497:e29 {°प्र} > {°ग्र}
p498:e19 °प्फभा > °प्पभा
p499:e1 °उह > °।उह
p499:e1 {°युब} > {°।युध}
p499:e1 °पठवी > °पव्वी
p499:e1 शौल > शैल
p499:e1 °सग > °।सग
p499:e1 °सीइ > °।सीइ
p499:e1 °सीइम > °।सीइम
p499:e1 {°वित्र} > {°चित्र}
p499:e1 °स स्त्रीन {°शत्} > °।स स्त्रीन {°।शत्}
p499:e1 {नन} > {°।नन}
p499:e1 {°णुव्रतिक} > {°।णुव्रतिक}
p500:e8 {पञ्चण} > {पञ्चम}
p500:e22 पञ्चापञ्चाशत् > पञ्चपञ्चाशत्
p500:e36 {कृतप्राञ्जली} > {कृतप्राञ्जलि}
p501:e9 {पाण्ड} > {पाण्डु}
p503:e10 कृप् > कुप्
p503:e34 {प्र + कृ} > {प्र + कॄ}
p505:e2 पक्खोडंन > पक्खोडंत
p508:e30 पच्चाचक्खिंदु > पच्चाचक्खिदुं
p509:e25 पच्चुणमइ > पच्चुण्णमइ
p509:e27 पच्चुतरइ > पच्चुत्तरइ
p509:e27 {प्रत्यव + तृ} > {प्रत्यव + तॄ}
p510:e5 {प्रत्यव+तृ} > {प्रत्यव+तॄ}
p511:e34 {प्रझ्वलितृ} > {प्रज्वलितृ}
p512:e11 °सिट्ठ > °वसिट्ठ
p512:e11 °विट्ठ > °।वट्ट
p513:e11 पज्जुवासिज्जड- माण > पज्जुवासिज्जमाण
p514:e20 {पृष्ठ} > {पृष्ट}
p514:e26 प्रस्तापित > प्रस्थापित
p515:e29 °इयडाग > °।इपडाग
p517:e40 पठिक्खइ > पडिक्खइ
p519:e29 पडिजागरणमाण > पडिजागरमाण
p520:e42 ज्ञपय् > ज्ञापय्
p521:e30 पडि- बधेयव्व > पडिबंधेयव्व
p523:e2 {प्रत्या + रव्या} > {प्रत्या + ख्या}
p524:e18 प्रित > प्रति
p524:e18 पढिवज्जमाण > पडिवज्जमाण
p524:e18 पडिवाज्जिउं > पडिवज्जिउं
p525:e10 पडिवादमिज्ज > पडिवादणिज्ज
p525:e32 पडिविस्सज्जेइ > पडिविसज्जेइ
p528:e47 प्रत्युत्थेप > प्रत्युत्क्षेप
p529:e8 पडेयारेज्ज- माण > पडोयारेज्जमाण
p530:e1 सृन > सून
p530:e1 °णउह > °णउइ
p530:e1 {विंशति} > {°विंशति}
p530:e24 पञ्चपञ्चाश् > पञ्चपञ्चाश
p530:e27 पुणमित्तु > पणमित्तु
p531:e33 °वण > °।वण
p532:e12 पणेल्लइ > पणोल्लइ
p532:e46 पण्णयंति > पण्णायंति
p533:e29 °हार पुं {°हार} पत्ती > °।हार पुं {°।हार} पत्ती
p533:e29 °वंट > °वेंट
p537:e42 °पापय > °पायय
p539:e25 °तित्थि > °तित्थ
p541:e28 °वित्त > °।वत्त
p542:e27 वीथिकि > वीथिका
p542:e27 °वीहि > °वीही
p542:e27 {°वीथि} > {°वीथी}
p543:e40 {°प्रतनु} > {प्रतनु}
p544:e16 पअलिी > पअलि
p544:e16 काटय् > कटय्
p544:e21 °पलया > °पयला
p544:e22 पवलाइत्तए > पयलाइत्तए
p544:e48 पयाहिंसि > पयाहिसि
p547:e1 °णिदंझाण > °णिंदंझाण
p547:e1 {व्याच} > {°व्याच}
p547:e1 {°पक्ष्} > {°पक्ष}
p547:e1 {°र्थ} > {°।र्थ}
p548:e16 °हम्मिय > °।हम्मिय
p548:e16 °णु > °।णु
p548:e16 °उ > °।उ
p551:e23 परिं- यंति > परियंति
p553:e13 परिखेवइ > परिखेयइ
p553:e46 °।वत > °।वंत
p554:e23 परिचितियइ > परिचिंतियइ
p554:e28 परिउंबृ > परिउंब
p557:e32 परिताहि > परित्ताहि
p561:e8 परिमिणंति > परिमिणंत
p561:e27 परिमोयइ > परिमोयह
p562:e3 स्थावर > स्थविर
p562:e13 परियाबज्जइ > परियावज्जइ
p562:e28 परिक्ख- णीअ > परिरक्खणीअ
p563:e32 परिबर्धिन् > परिवर्धिन्
p563:e37 परि- त्तई > परिवत्तई
p563:e46 {परिवस्त्रिन} > {परिवस्त्रित}
p564:e19 परिकालेइ > परिवालेइ
p564:e32 परिचिचिट्ठइ > परिविचिट्ठइ
p565:e20 परिवेयमाण > परिवेवमाण
p565:e46 {परिसं + स्यापय्} > {परिसं + स्थापय्}
p565:e46 परिसँठवहु > परिसंठवहु
p566:e14 स्त्रु > स्रु
p567:e5 {परि + स्खञ्ज्} > {परि + स्वञ्ज्}
p567:e17 {पार + धा} > {परि + धा}
p568:e10 °विसुद्धिीअ > °विसुद्धीअ
p569:e13 {परोक्ष्} > {परोक्ष}
p569:e24 पळइ > पलइ
p569:e29 पलंधेज्जा > पलंघेज्जा
p569:e43 °लण > °।णल
p569:e43 {°धन} > {°घन}
p570:e32 {प्रलापितृ} > {प्रलपितृ}
p571:e18 पलि- च्छिदियाणं > पलिच्छिंदियाणं
p571:e27 पलिंमंथए > पलिमंथए
p571:e49 {परि + ई} > {परि + इ}
p573:e39 पविज्जिजा > पवज्जिज्जा
p573:e39 पविज्जिहिसि > पवज्जिहिसि
p574:e22 पवत्तेहिी > पवत्तेहि
p575:e46 {प्रवि + कृ} > {प्रवि + कॄ}
p578:e1 पव्वहेजा > पव्वहेज्जा
p580:e18 °पसिण > °।पसिण
p580:e35 {प्रसृति} > {प्रसूति}
p581:e16 पहणंउं > पहणेउं
p582:e2 {प्र + घ्राटय्} > {प्र + ध्राटय्}
p584:e31 °गम > °।गम
p587:e13 °याम > °।याम
p587:e13 °पाण > °।पाण
p587:e13 °पाणु > °।पाणु
p587:e28 {°धरिका} > {°धारिका}
p588:e1 बन्धण > बन्धन
p588:e2 °ट्ठपय न {°ष्ठपद} > °ोट्ठपय न {°ौष्ठपद}
p590:e33 °मद्धण > °मद्दण
p593:e24 द्दश् > दृश्
p593:e25 {°पित्यीय} > {°।पत्यीय}
p593:e25 °वच्चिज्ज > °।वच्चिज्ज
p595:e1 °उय वि {°युष्क} > °।उय वि {°।युष्क}
p595:e1 °यग > °।यग
p595:e1 {°यत > {°।यत
p595:e8 {प्रियङ्ग} > {प्रियङ्गु}
p596:e1 °कम्म > °क्कम
p596:e1 {°ष्वस्} > {°ष्वसृ}
p596:e1 °स्सिय > °स्सिया
p596:e13 {°क्ष्} > {°क्ष}
p598:e18 {ग} > {°ग}
p599:e62 पिसुणोंति > पिसुणेंति
p601:e20 पीलिज्जत > पीलिज्जंत
p601:e29 {°गर्भी} > {°गर्भा}
p601:e37 प्लित > प्लुत
p603:e41 °सेणिवापरिकम्म > °सेणियापरिकम्म
p604:e6 {पुष्ट} > {पुष्टि}
p604:e32 °विभाय > °विमाय
p604:e32 °वेभाय > °वेमाय
p604:e32 °जय > °जिय
p605:e1 °ण्ण > °ण्णव
p605:e13 °कसल > °कलस
p605:e13 {भद्र} > {°भद्र}
p606:e10 {°काङ्क्षित्, > {°काङ्क्षित,
p606:e17 °वित्त > °।वत्त
p606:e17 {°चार्यिनी} > {°चायिनी}
p607:e20 {°गर्म} > {°गम}
p609:e25 पुलइण > पुलइअ
p610:e6 पुलोए > पुलोएइ
p610:e18 °साढा > °।साढा
p611:e19 पूइजसि > पूइज्जसि
p612:e45 {पूष्} > {पुष्}
p613:e8 प्रेयस > प्रेयस्
p613:e16 पीयुष > पीयूष
p613:e42 {दृश् प्र + ईक्ष्} > {दृश्, प्र + ईक्ष्}
p619:e6 °ववास > °ोववास
p619:e24 प्पडिवदि > प्पडवदि
p619:e49 प्पंसरंत > प्पसरंत
p619:e54 प्रसुत > प्रसूत
p622:e1 {°वत} > {°वत्}
p622:e1 °वडिंढय > °वड्ढिय
p622:e15 परिध > परिघ
p623:e14 पांरभेद्र > पारिभद्र
p624:e14 फुँसादि > फुँसदि
p624:e14 फुँसदि > फुंसदि
p627:e28 बंधिज्झइ > बंधिज्जइ
p627:e28 बंधिहइ > बंधिहिइ
p627:e28 बांउउं > बंधिउं
p627:e28 बंधेउ > बंधेउं
p628:e5 बंधायपति > बंधापयति
p628:e14 {°चारिन} > {°चारिन्}
p629:e43 बाष्ष > बाष्प
p632:e13 °भाइ > °माइ
p632:e13 °जपिर > °जंपिर
p633:e10 °रसभ > °रसम
p633:e10 °वट्टि > °वट्ठि
p635:e4 °लट्ठि > °सट्ठि
p635:e4 °सत्तारि > °सत्तरि
p635:e37 {बिडालिका, °स्त्री} > {बिडालिका, °ली}
p636:e7 °केलीकारक > °कोलीकारक
p636:e7 °पङ्क्तका > °पङ्क्तिका
p637:e35 °वंतं > °वंत
p637:e37 बुब्बयइ > बुब्बुयइ
p638:e4 बुल्लावेमि > बुलावेमि
p638:e5 बुयाइ > बुयाण
p638:e15 °नालिया > °नालिआ
p638:e18 {द्वयाहिक} > {द्व्याहिक}
p641:e22 °वंडिसय > °वडिंसय
p641:e36 'माँ', 'भाँ' > 'भाँ भाँ'
p643:e5 कादिता > खादिता
p643:e11 भेणमाण > भणेमाण
p643:e11 भणत > भणंत
p643:e17 {भमितृ} > {भणितृ}
p643:e21 °परीण्णा > °परिण्णा
p643:e21 {°प्रत्याखान} > {°प्रत्याख्यान}
p643:e24 {मत्} > {°मत्}
p644:e23 °वलि > °।वलि
p645:e17 भम्मढइ > भम्मडइ
p646:e8 {°धिति} > {°धिपति}
p646:e20 भलिस्साभि > भलिस्सामि
p647:e1 °कग्गाहि न {°प्रेगाहिन्} > °ोवग्गाहि न {°ोपग्राहिन्}
p647:e5 भवंइ > भवँइ
p648:e2 भआइयव्व > भाइयव्व
p648:e6 °घेअ > °धेअ
p649:e3 भामज्जंत > भामिज्जंत
p650:e2 {°स्रव} > {°।स्रव}
p650:e15 भावितृ > भवितृ
p651:e8 °पज्जति > °पज्जत्ति
p652:e1 भेत्तण > भेत्तूण
p652:e12 {भैक्ष्} > {भैक्ष}
p653:e2 °पडवाइय > °पिंडवाइय
p653:e6 भिब्भसमाण > भिब्भिसमाण
p653:e35 {भिसिनी} > {बिसिनी}
p654:e1 °रुह > °रह
p654:e1 °वलि > °।वलि
p654:e1 °सुर > °।सुर
p654:e12 {°मृल} > {°मूल}
p655:e1 भुजइ > भुंजइ
p655:e1 भुजित्था > भुंजित्था
p655:e1 भुजंत > भुंजंत
p655:e24 {भुग्र} > {भुग्न}
p657:e1 °णंद > °।णंद
p657:e1 °विलि > °लिवि
p657:e60 °णंद > °।णंद
p657:e69 भेसिज्जत > भेसिज्जंत
p657:e69 भेसज्जए > भेसिज्जए
p657:e79 भोउ > भोउं
p659:e11 °भाग > °भोग
p661:e6 {°मृदु, °क} > {मृदु, °क}
p661:e45 भ्रक्ष् > म्रक्ष्
p662:e6 °पाढव > °पाढय
p662:e22 {°तिमञ्च} > {°।तिमञ्च}
p662:e28 मढ्जरिका > मञ्जरिका
p664:e3 मत्रन्य् > मन्त्रय्
p664:e22 मंथिज्जत > मंथिज्जंत
p666:e15 {°वराक्ष्} > {°वराक्ष}
p666:e20 वित > वित्
p667:e22 मज्जामा > मज्जामो
p667:e27 मार्जण > मार्जन
p668:e1 °वात्ते > °वत्ति
p668:e29 मजमडाय > मडमडाय्
p669:e11 °जिविअ > °जीविअ
p669:e11 {°जिविक} > {°जीविक}
p670:e1 °हयय > °हियय
p673:e1 °रिहमण > °।रिदमण
p673:e12 °मजरी > °मंजरी
p674:e27 °णदण > °णंदण
p675:e5 मणिऊणं > मलिऊणं
p675:e12 °चल > °।चल
p675:e12 °यल > °।यल
p676:e25 महिणिज्ज > महणिज्ज
p677:e2 °मास > °।स
p677:e4 {महानि} > {महाति}
p677:e17 महामहेइ > महमहेइ
p680:e1 °बच्छा > °वच्छा
p680:e1 °दामाट्ठि > °दामट्ठि
p680:e1 °दामाडि्ढ > °दामड्ढि
p680:e1 {°शौल} > {°शैल}
p680:e1 {°तमः — प्रभा} > {°तमःप्रभा}
p680:e1 {°रिष्ठ} > {°रिष्ट}
p680:e1 {°सेनकृष्ण} > {°सेनकृष्णा}
p680:e1 {°सेनुकृष्ण} > {°सेनकृष्ण}
p680:e1 °निज्जमय > °निज्जामय
p680:e1 °हिसव > °हिमव
p680:e1 °मंह > °मह
p680:e1 चद पुं > °चंद पुं
p680:e1 {°लोहिताक्ष्} > {°लोहिताक्ष}
p680:e1 {माया} > {°माया}
p680:e1 {श्रद्धिन्} > {°श्रद्धिन्}
p680:e1 °णलिअ > °णलिण
p681:e35 °सुर > °।सुर
p682:e3 °सिंगि > °सिंगी
p682:e3 °राजा > °राज
p684:e16 {मागय °क} > {मागध, °क}
p684:e30 °इत्तं > °इत्त
p686:e6 मारिणिज्ज > मारणिज्ज
p688:e1 °प्पइणी > °पणइणी
p688:e28 °माणि > °मणि
p689:e10 ईष् > इष्
p691:e46 मोत्तं > मोत्तुं
p691:e46 मोच्छहि > मोच्छिहि
p691:e46 मुंचणाहि > मुंचणहिं
p693:e14 {मुणालिका, °ली} > {मृणालिका, °ली}
p693:e26 °लिय > °।लय
p694:e11 {मुद्रग्} > {मुद्रय्}
p694:e16 °वंध > °बंध
p694:e16 {°बन्ध्} > {°बन्ध}
p695:e25 मोतिका > पोतिका
p695:e25 °सय > °।सय
p695:e25 °मंगलिआ > °मंगलिय
p696:e19 °उत्पाटित > °उत्पाटिन्
p697:e17 °मालिणि > °मालिणी
p697:e44 मेलविहिसि > मेलवेहिसि
p698:e11 मेल्लावं > मेल्लवि
p700:e25 मृपा > मृषा
p703:e20 {रक्षस} > {रक्षस्}
p705:e13 {रक्तोत्पाल} > {रक्तोत्पल}
p706:e3 {°मुप्} > {°मुष्}
p707:e5 रयाविति > रयाविंति
p708:e24 {ह्नास्व} > {ह्रस्व}
p709:e39 रामाइ > राणइ
p710:e1 पुरो > पुरी
p710:e10 ।घिप > ।धिप
p711:e39 रिंगत > रिंगंत
p713:e15 °वरीद > °वरोद
p713:e15 °पर > °वर
p713:e15 °वरारभासमहाभद्र > °वरावभासमहाभद्र
p713:e29 °सिग > °सिंग
p713:e30 रुचिरोत्तरावतंक > रुचिरोत्तरावतंसक
p714:e2 रुंटंत्त > रुंटंत
p714:e2 रुंदइ > रुंटइ
p714:e2 सेज > रुंज
p714:e5 [रुन] > [रुत]
p714:e11 रुंघिअव्व > रुंधिअव्व
p714:e16 रुभिअव्व > रुंभिअव्व
p714:e26 रुचिसु > रुचिंसु
p716:e14 रूष् > रुष्
p718:e47 रीहितांश > रोहितांश
p719:e13 °खिणा > °खिगा
p722:e33 लदधुं > लद्धुं
p722:e33 लद्धुण > लद्धूण
p722:e33 लज्जइ > लज्झइ
p723:e3 ल्ल, लङ् > लल्, लड्
p723:e26 °य पुं {°दे} > °ोय पुं {°ोद}
p725:e45 लिंङग् > लिङ्ग्
p725:e45 लिगिंज्जइ > लिंगिज्जइ
p725:e46 °जीव > °।जीव
p726:e45 {लोला} > {लीला}
p727:e10 लुपंत > लुप्पंत
p727:e15 लक्कंत > लुक्कंत
p727:e50 मज् > मृज्
p727:e55 लण्ट् > लुण्ट्
p728:e14 रुक्षय् > रूक्षय्
p728:e16 {रूक्ष्} > {रूक्ष}
p729:e20 °हणय > °।हाणय
p729:e20 °ग्गास > °।गास
p729:e20 {°भाणक} > {°।भाणक}
p729:e20 {°ग्रपतिबोधना} > {°ग्रप्रतिबोधना}
p730:e1 °हअ > °हिअ
p730:e1 °लोग > °।लोग
p730:e1 °हाण > °।हाण
p730:e29 °हार पुं {°हार} रूँगटों > °।हार पुं {°।हार} रूँगटों
p731:e4 लोबेइ > लोवेइ
p731:e7 {°जङ्ग} > {°जङ्घ}
p731:e7 {°जङ्गवन} > {°जङ्घवन}
p734:e45 °ग्गेह > °ोग्गह
p736:e6 °मुद्द > °मुह
p736:e10 {°वन्ध} > {°बन्ध}
p739:e1 °सुजणहु > °सुजण्हु
p739:e1 °भ पुं {°भ} > °।भ पुं {°।भ}
p739:e31 °नवेत्थिय > °नेवत्थिय
p740:e2 वैथाढ्य > वैताढ्य
p742:e18 °रा > °री
p743:e14 वणणिज्जइ > वण्णिज्जइ
p743:e14 वणणिअइ > वण्णिअइ
p743:e33 वत्तेजासि > वत्तेज्जासि
p744:e39 °वज्जा > °विज्जा
p746:e47 °सामित > °समित
p747:e29 °रुह > °रुइ
p748:e31 {ज} > {°ज}
p749:e1 {देवकायिक} > {°देवकायिक}
p749:e27 °रिअ > °।रअ
p751:e12 ववरोवेजसि > ववरोवेज्जसि
p752:e9 °तिसअ > °तिलअ
p752:e20 °वीहि > °वीही
p753:e24 वहिंज्जइ > वहिज्जइ
p754:e51 वइ > वाइ
p757:e40 °वट्ट > °।वट्ट
p758:e41 {°स्कन्घ} > {°स्कन्ध}
p760:e21 °भुअ > °मुअ
p761:e9 °वायणी > °वीयणी
p761:e33 °भा > °।भा
p762:e14 वावाराविउं > वावराविउं
p763:e30 {वाशिष्ट} > {वाशिष्ठ}
p764:e5 {°शला} > {°शाला}
p766:e3 °विइ > °।वइ
p766:e3 °वाइ > °।वाइ
p766:e3 {°पातिन्} > {°।पातिन्}
p766:e34 वअरइ > विअरइ
p766:e35 {वि + तृ} > {वि + तॄ}
p767:e22 वियणासि > वियाणासि
p767:e31 विआरिणिज्ज > विआरणिज्ज
p769:e17 विउकम्म > विउक्कम्म
p769:e47 {°करी} > {°।करी}
p770:e28 {व्युह्} > {व्यूह्}
p771:e8 {व्यव + श्मय्} > {व्यव + शमय्}
p771:e47 विकंपआओ > विकंपमाण
p772:e5 विकड्इ > विकड्ढइ
p772:e36 {वि + कृ} > {वि + कॄ}
p772:e56 विक्कंच > विक्कंत
p773:e6 विक्कमिस्सादि > विक्कमिस्सदि
p773:e19 {वि + कृ} > {वि + कॄ}
p773:e31 {वि + कृ} > {वि + कॄ}
p774:e16 विंगणिज्जंत > विगणिज्जंत
p775:e1 विगिचमाण > विगिंचमाण
p775:e14 विमुप्पहि > विगुप्पहि
p775:e25 °विह > °।वह
p776:e30 {बिच्छर्दि} > {विच्छर्दि}
p776:e42 विच्छिंदिंहिंति > विच्छिंदिहिंति
p777:e9 विच्छुढव्व > विच्छूढव्व
p777:e33 विअभ > विअंभ
p778:e25 {विजय्} > {वीजय्}
p779:e4 °टारण > °चारण
p779:e8 °कुणारी > °कुमारी
p779:e8 {°लखायित} > {°लेखायित}
p779:e8 °ल्लहाइद > °ल्लेहाइद
p780:e18 विट्टालितिं > विट्टालिंति
p781:e1 विडंविज्जंत > विडंबिज्जंत
p783:e9 विणिद्धूणमाण > विणिद्धुणमाण
p783:e42 विन > विनि
p783:e42 विणिवारए > विणिवारइ
p785:e42 °च्छएय > °छेय
p785:e42 {द} > {°द}
p786:e27 विद्रिसण > विदरिसण
p787:e23 विद्वास्य् > विद्वस्य्
p787:e27 °भ पुं {°भ} > °।भ पुं {°।भ}
p789:e20 {वपरि + स्खल्} > {विपरि + स्खल्}
p789:e26 विपि > विपरि
p789:e30 विपरालअंत > विपलाअंत
p789:e43 {विप्र + कृ} > {विप्र + कॄ}
p791:e11 विप्पलावमाण > विप्पलायमाण
p791:e24 विप्पसीएज > विप्पसीएज्ज
p791:e45 विकाल > विफाल
p795:e6 {विगोचन} > {विमोचन}
p795:e19 विमोइभऊण > विमोइऊण
p795:e31 विम्हवणिज्ज > विम्हयणिज्ज
p795:e34 विन्हरंत > विम्हरंत
p796:e16 °विरय > °।विरय
p796:e25 विरल्लोइ > विरल्लेइ
p797:e24 विरहंति > विराहंति
p798:e39 विलग्गासि > विलग्गसि
p799:e22 {विसिनी} > {विलासिनी}
p801:e10 विवज्जत > विवज्जंत
p813:e10 विइवयमाण > वीइवयमाण
p813:e32 {वि + मृश्, मीमासं} > {वि + मृश्, मीमांस्}
p814:e1 °वित्त > °।वत्त
p814:e19 °मं > °म
p815:e37 बुङ्कारय् > बूङ्कारय्
p815:e42 वुग्गाहेमी > वुग्गाहेमो
p816:e12 {नुग} > {°।नुग}
p817:e9 वेयंच > वेयंत
p817:e10 वेअणाण > वेअमाण
p817:e38 विआरिउं > वेआरिउं
p818:e35 {°समुद्धात} > {°समुद्घात}
p819:e14 वगच्छिया > वेगच्छिया
p820:e10 °वच्छाराय > °वच्छराय
p820:e13 कालुजात > कानुजात
p820:e31 {वादक} > {वैदिक}
p821:e20 वेडूर्य > वैडूर्य
p821:e31 वेल- बिज्जंति > वेलविज्जंति
p824:e20 वोच्छिजइ > वोच्छिज्जइ
p825:e18 वासय् > कासय्
p825:e24 बोसरेज्जा > वोसिरेज्जा
p828:e1 °गार > °।गार
p828:e1 °काणिज्जरा > °कामणिज्जरा
p828:e1 °काणमरण > °काममरण
p828:e1 कामो > कामी
p828:e1 {°मर्याद्} > {°मर्याद}
p828:e1 °च्चित > °च्चित्त
p828:e1 बल वान् > बलवान्
p828:e1 {°क्षर्} > {°क्षर}
p828:e1 {°स्पन्द्} > {°स्पन्द}
p829:e35 संकज्जिइ > संकिज्जइ
p829:e35 संकेस > संकसे
p830:e4 संकषित > संकर्षित
p830:e7 संकमित्ताए > संकमित्तए
p832:e1 {शङ्खं} > {शङ्ख}
p832:e1 °घमग > °धमग
p832:e36 {शाङ्कि} > {शाङ्खिक}
p833:e34 सगहइ > संगहइ
p834:e5 सड़ेग्रामय् > सङ्ग्रामय्
p834:e5 सगामेमाण > संगामेमाण
p834:e14 संगिहइ > संगिण्हइ
p834:e14 संहिण्हित्ताणं > संगिण्हित्ताणं
p834:e40 संघट्ठए > संघट्टए
p836:e1 संबरइ > संचरइ
p837:e1 संजाममाण > संजममाण
p837:e3 °संजम > °।संजम
p837:e3 {संयय} > {संयम}
p837:e8 °संजय > °।संजय
p837:e36 संजोयए > संजोयइ
p838:e41 संणज्जइ > संणज्झइ
p840:e5 संतारत्तए > संतरित्तए
p840:e5 {सं + तृ} > {सं + तॄ}
p840:e25 °सोणिय > °सेणिय
p840:e25 {उदक} > {°उदक}
p842:e22 °णी > °णा
p843:e11 संनिज्झिऊण > संनज्झिऊण
p843:e11 संनिज्झिउं > संनज्झिउं
p843:e11 संनज्जइ > संनज्झइ
p846:e15 {स + दृश्} > {सं + दृश्}
p847:e3 संपप्पं > संपप्प
p848:e5 संबाहज्जा > संबाहेज्जा
p848:e12 °विट्टा > °।वट्टा
p848:e12 {शम्बुक} > {शम्बूक}
p848:e31 संभारि > संभरि
p849:e16 संभावणीज्ज > संभावणिज्ज
p849:e25 {संभाष} > {संभाषिन्}
p849:e28 श्रतस् > श्रोतस्
p849:e32 संभुजित्तए > संभुंजित्तए
p850:e18 संमाणोहिंति > संमाणेहिंति
p850:e18 संमाणिति > संमाणिंति
p851:e4 {सं + राय्} > {सं + राध्}
p851:e31 °पडिहेहणग > °पडिलेहणग
p852:e6 संवरेपि > संवरेवि
p852:e9 {संबृत} > {संवृत}
p853:e16 संविधूणिय > संविधुणिय
p853:e44 संवेल्लऊणं > संवेल्लेऊणं
p855:e52 °विदार > °वदार
p856:e39 °भोद्दिआ > °भद्दिआ
p858:e7 {°गामन्} > {°गामिन्}
p858:e19 सज्जीअंत > सज्जीअंति
p860:e13 मस्त्य > मत्स्य
p860:e16 {°द्र} > {°द्रु}
p861:e1 °सीइ > °।सीइ
p861:e1 °वन्नव- डिसय > °वन्नवडिंसय
p861:e1 °हत्तारि > °हत्तरि
p861:e1 {°विंसति} > {°विंशति}
p861:e1 °सीइम > °।सीइम
p861:e1 °त्रिशत्तम > °त्रिंशत्तम
p862:e1 °वाडण > °ोवाडण
p862:e1 °कास > °कोस
p862:e13 स्वसित > स्वस्ति
p862:e14 {स्तस्तिक} > {स्वस्तिक}
p862:e30 सद्दहत > सद्दहंत
p863:e7 श्रद्ध > श्राद्ध
p863:e7 {°पक्ष्} > {°पक्ष}
p864:e33 {°धार्मिक} > {°धर्मिक}
p865:e30 °वासग > °ोवासग
p865:e30 °वासय > °ोवासय
p866:e11 समतुरंगेमाम > समतुरंगेमाण
p866:e38 समभिझंसेज्ज > समभिधंसेज्ज
p867:e16 संमलंकरेत्ता > समलंकरेत्ता
p867:e40 समस्स- सघ > समस्ससध
p867:e43 समस्सासिदं > समस्सासिदुं
p869:e25 समायाथ > समायाय
p870:e28 समासिज्जति > समासिज्जंति
p871:e49 सम > सम्
p872:e19 {समुद्र} > {समुद्ग}
p872:e24 {समुद् + गृ} > {समुद् + गॄ}
p872:e32 {समत् + चर्} > {समुत् + चर्}
p873:e5 समुज्झिऊम > समुज्झिऊण
p873:e16 {समुत् + तृ} > {समुत् + तॄ}
p873:e18 {समुत् + त्रासव्} > {समुत् + त्रासय्}
p873:e32 {समुदाण} > {समुदान}
p874:e22 समुतप्र > समुत्प्र
p874:e22 सपुपेहिया > समुपेहिया
p874:e23 समुप्पजित्था > समुप्पज्जित्था
p874:e23 {सपुत् + पद्} > {समुत् + पद्}
p875:e28 {समुच्छ्रवसित} > {समुच्छ्वसित}
p875:e37 समूमसमाण > समूससमाण
p875:e43 समेंत > समेंति
p876:e1 {समव + तृ} > {समव + तॄ}
p877:e9 स्र > स्रु
p877:e10 संयति > सयंति
p877:e15 ध्नी > घ्नी
p877:e15 °घणु > °धणु
p877:e15 °णिय > °।णिय
p877:e15 °णीअ > °।णीअ
p877:e15 {°नीक} > {°।नीक}
p877:e15 सवंजल > सयंजल
p877:e15 °कीर्त्ति > °कीर्ति
p878:e1 °भुगोहिणी > °भुगेहिणी
p881:e23 सलाहाणिज्ज > सलाहणिज्ज
p881:e23 सलहाणिय > सलाहणिय
p881:e30 {स्वष्} > {स्वप्}
p881:e36 {क} > {°क}
p882:e53 {शव्य} > {श्रव्य}
p883:e1 भावाविद् > भावविद्
p883:e1 °आ अ {°तस} > °ओ अ {°तस्}
p883:e1 °णंद > °।णंद
p883:e1 {°या} > {°था}
p883:e1 °ट्ठसिद्धि स्त्री {°र्थसिद्धा} > °ट्ठसिद्धि स्त्री {°र्थसिद्धि}
p883:e1 °दास > °दंसि
p884:e5 {सशाङ्कं} > {शशाङ्क}
p885:e15 {°शिरस} > {°शिरस्}
p887:e18 सावर > सायर
p888:e5 साणिज्जिदि > साणिज्जदि
p891:e22 °रुअक्क, °रुपक > °रूअक्क, °रूपक
p891:e29 सरक्खंत > सारक्खंत
p893:e5 {°कोष्टक} > {°कोष्ठक}
p893:e29 भद > भद्र
p896:e18 गहि > गति
p896:e27 {°वत} > {°वत्}
p898:e12 °पापरण > °पावरण
p898:e20 {°माली} > {°माल}
p898:e43 सिंचिंस्सं > सिंचिस्सं
p900:e1 {°विरोकन} > {°।वलोकन}
p901:e9 स्वेत्तु > स्वेत्तृ
p901:e16 °यार > °।यार
p901:e23 सिढिलेंथ > सिढिलेंत
p902:e16 श्रेणिया > श्रेणिका
p903:e7 °जीव > °।जीव
p903:e26 °बत्ति > °बत्थि
p904:e1 बत्सा > वत्सा
p904:e1 °वडिंसव > °वडिंसय
p904:e1 {°दत्ता} > {°दत्त}
p904:e1 {°मत} > {°मत्}
p904:e1 °बूइ > °भूइ
p904:e1 {मालपुर} > {°मालपुर}
p905:e12 {श्लाव्} > {श्लाघ्}
p906:e16 {°महाधर} > {°महीधर}
p907:e13 साआ > सीआ
p907:e15 शीतारस्क > शीतोरस्क
p907:e23 {मुख} > {°मुख}
p908:e25 {शालिन्} > {°शालिन्}
p909:e5 {°रुपक} मस्तक > {°पूरक} मस्तक
p909:e5 °रुपक > °रूपक
p909:e5 °रुअ > °रूअ
p909:e5 °पंकपिअ > °पकंपिअ
p909:e5 °पहलियंग > °पहेलियंग
p910:e1 °पव > °रव
p910:e1 °विक्कामगइ > °विक्कमगइ
p910:e1 °तिसाइ > °निसाइ
p910:e1 °बिलोइअ > °।वलोइअ
p910:e1 {°विलोकित} > {°।वलोकित}
p910:e1 {°सन} > {°।सन}
p910:e16 सूयामि > सुयामि
p912:e34 शुप् > शुष्
p912:e38 लश्या > लेश्या
p914:e34 सुणणाण > सुणमाण
p914:e34 सुम्भइ > सुम्मइ
p915:e27 °लचिय > °लचिंध
p915:e43 °फासिपणिज्जुत्ति > °फासियणिज्जुत्ति
p915:e43 {°फाशिकनिर्युक्ति} > {°स्पर्शिकनिर्युक्ति}
p915:e45 °वत्तियर > °वत्तिया
p917:e31 सृज् > मृज्
p918:e19 °णख °णड़ी > °णहा, °णही
p918:e34 °कंतं > °कंत
p919:e14 नुधुर्मन् > नुधर्मन्
p920:e6 सुमारत्तए > सुमरित्तए
p920:e6 सुमरउं > सुमरेउं
p920:e32 {सुह्य} > {सुह्म}
p921:e1 °कुभर > °कुमर
p921:e1 °सिहारि > °सिहरि
p921:e1 {°शिखारिन्} > {°शिखरिन्}
p921:e1 {°मान्त्रन्} > {°मन्त्रिन्}
p922:e5 स्रघ्न > स्रुघ्न
p922:e41 °गिर > °।गर
p925:e7 {शिश्} > {शिशु}
p925:e26 सुरसुयाइत्ता > सुस्सुयाइत्ता
p925:e26 सुत्कारय् > सूत्कारय्
p925:e36 {°स्फर्श} > {°स्पर्श}
p925:e36 °विह > °।वह
p926:e22 °कम्मत > °कम्मंत
p926:e23 सहाअई > सुहाअई
p926:e38 °संपरागय > °संपराय
p926:e43 सूहज्जइ > सूइज्जइ
p927:e3 {सृप} > {सूप}
p927:e22 °सुह > °मुह
p928:e1 °देब > °देव
p928:e1 {सृर, सूर्य} > {सूर, सूर्य}
p928:e1 {देव} > {°देव}
p928:e9 °वरण > °।वरण
p929:e13 {°षट} > {°पट}
p930:e15 {श्रेणी} > {श्रेणि}
p931:e1 {स्तम्भ} > {°स्तम्भ}
p931:e25 °दोइ पुं {°दायिन्} > °ोदाइ पुं {°ोदायिन्}
p932:e6 सेहाबेहिति > सेहावेहिति
p932:e16 {°मव} > {°मय}
p932:e16 {श्रोत} > {श्रोत्र}
p932:e48 सौगन्ध > सौगन्ध्य
p933:e23 {श्रेणि} > {श्रोणि}
p935:e19 {ईर् सम + ईर्} > {ईर्, सम् + ईर्}
p935:e35 सौपर्णेंय > सौपर्णेय
p936:e13 {शौषय्} > {शोषय्}
p937:e2 सोहावेइ > सोहावेह
p938:e1 {°र्भ} > {°गर्भ}
p939:e23 °लंब > °।लंब
p939:e23 °भरण > °।भरण
p940:e29 °स > °।स
p940:e37 {हृद्} > {ह्रद्}
p942:e2 °पव्वाय > °प्पवाय
p943:e13 मस्त्य > मत्स्य
p944:e1 हसिउमाण > हसिउआण
p944:e1 हसज्जहि > हसेज्जहि
p944:e5 हसहसित > हसहसिंत
p945:e1 {वरभद्र} > {°वरभद्र}
p947:e18 हिसंइ > हिंसइ
p948:e3 °यल > °।यल
p948:e3 °गम > °।गम
p948:e3 {धामन्} > {°धामन्}
p948:e6 {°क्ष्} > {°क्ष}
p949:e7 हिलियव्व > हीलियव्व
p949:e16 °स > °।स
p950:e20 हुलिस्संति > हुविस्संति
p950:e38 {हूहूकाङ्गं} > {हूहूकाङ्ग}
p951:e8 होरऊण > हेरिऊण
p951:e8 {हे} > {दे}
p951:e30 होअण > होअइ
""".split("\n")[1:-1]:
    WORDS.setdefault(_line.split()[0], []).append(tuple(_line.split(" ", 1)[1].split(" > ")))
# DSAL "articles" that are the end of the article before them.  The text of p281:e20 and p636:e41 is
# put back by REPAIRS; p63:e30 and p66:e12 hold the printed forms, and p133:e24 the cross-reference, of
# an article that DSAL ends too early.
FRAGMENTS = {"p63:e30": "p63:e29", "p66:e12": "p66:e11", "p133:e24": "p133:e23", "p281:e20": "p281:e19", "p636:e41": "p636:e40"}
FRAGMENT_FORMS = {"p63:e30", "p66:e12"}  # their forms belong to the article before; the others repeat it
# Articles that DDSA has twice and the book once: the copy -> the article that the book has.  The copy
# on page 464 stands under the headword of the article after it, that on page 73 before its original.
REPEATED = {
    "p6:e22": "p6:e21", "p73:e30": "p73:e31", "p177:e39": "p177:e38", "p301:e8": "p301:e7",
    "p364:e28": "p364:e27", "p464:e19": "p464:e18", "p487:e23": "p487:e22", "p642:e36": "p642:e35",
}
# Words whose reading stays open after the repair, or whose damage has no sure repair.
DOUBTFUL = {("p128:e1", "आह")}
# Verbs that the book itself labels as adjectives or nouns: article -> printed label.  The definition
# ("to come before"), the root in the brackets and the cited forms show what they are.
MISLABELLED = {
    "p60:e28": "वि", "p179:e37": "पुं", "p180:e40": "पुं", "p187:e48": "वि", "p339:e28": "वि", "p672:e20": "वि",
    "p783:e21": "वि", "p784:e42": "वि", "p803:e42": "पुं", "p816:e32": "वि",
}
# Forms that REPAIRS put back in the middle of a list after the rows had been published: they are
# counted after the other forms of their article, so that no published key passes to another word.
LATER_FORMS = {"p735:e22": "वन्दमाण", "p825:e24": "वोसिरे"}
# "°कोस [°कोश]" printed in a paragraph of its own under अंगुलि is a compound of that headword, although
# DSAL gives it an article: entry -> (entry of the headword, the headword).  The row keeps the key that it
# would have as a headword, and the two articles can stand in different files.
CONTINUED = {
    "p7:e24": ("p7:e23", "अंगुलि"), "p14:e13": ("p14:e12", "अक्खय"), "p14:e15": ("p14:e14", "अक्खय"),
    "p16:e40": ("p16:e39", "अगहिल्ल"), "p18:e1": ("p17:e35", "अग्गि"), "p21:e36": ("p21:e35", "अच्छि"),
    "p21:e37": ("p21:e35", "अच्छि"), "p22:e43": ("p22:e42", "अजिअ"), "p29:e14": ("p29:e13", "अणगार"),
    "p36:e18": ("p36:e17", "अणुच्च"), "p49:e26": ("p49:e25", "अत्थि"), "p52:e12": ("p52:e11", "अद्धाण"),
    "p91:e39": ("p91:e38", "असाय"), "p100:e13": ("p100:e12", "अहो"), "p107:e10": ("p107:e9", "आगास"),
    "p111:e43": ("p111:e42", "आभंकर"), "p133:e23": ("p133:e22", "इत्तर"), "p138:e5": ("p138:e4", "उउ"),
    "p155:e1": ("p154:e18", "उत्तर"), "p188:e1": ("p187:e52", "उस्सुय"), "p282:e23": ("p282:e22", "गंठ"),
    "p339:e58": ("p339:e57", "छुर"), "p347:e33": ("p347:e32", "जप्प"), "p350:e1": ("p349:e37", "जल"),
    "p364:e24": ("p364:e23", "जोह"), "p365:e8": ("p365:e7", "झंझ"), "p446:e1": ("p445:e58", "तोसलि"),
    "p465:e1": ("p464:e30", "दीव"), "p573:e1": ("p572:e60", "पल्लि"), "p598:e10": ("p598:e9", "पिट्ठ"),
    "p677:e2": ("p677:e1", "मह"), "p768:e36": ("p768:e35", "विआह"), "p827:e2": ("p827:e1", "स"),
}
# Under several headwords, ° stands for the one that the compound is known with, or that the printed
# Sanskrit equivalent belongs to, where that is not the first.
STEMS = {
    "p26:e20": "अट्ठारस", "p46:e31": "अण्णहा", "p122:e21": "आवस्सय", "p260:e28": "केली", "p316:e13": "चक्किय",
    "p439:e38": "तीसइ", "p446:e31": "थइआ", "p539:e11": "पभाय", "p556:e3": "परिणय", "p562:e9": "परियारणा",
    "p606:e6": "पुथुवी", "p617:e1": "पोग्गल", "p632:e5": "बहिणी", "p648:e37": "भाडी", "p662:e28": "मंजरी",
    "p683:e16": "माइ", "p897:e1": "साहारण", "p927:e13": "सूइ", "p931:e25": "सेवाल",
}


# Where DDSA's copy joined "देव- विमान" over a line break, it has "ददेव-विमानेव- विमान", and in the
# same way "छ छन्द-विशेषन्द- विशेष" and "संसंख्या-विशेषख्या- विशेष".
REJOINED = re.compile(rf"(?<![{DEV}])([{DEV}]+) ?\1([{DEV}]+)-([{DEV}]+)\2- \3")


def repaired(markup, key):
    """The article with its hand-read repairs, and the list of them."""
    markup, issues = re.sub(r"<(\w+) [^>]*>", r"<\1>", nfc(markup)), []
    issues += [f"broken-word-rejoined:{match.group()}" for match in REJOINED.finditer(markup)]
    markup = REJOINED.sub(r"\1\2-\3", markup)
    key = key.partition(":")[2]
    for nth, old, new in HEADWORDS.get(key, ()):
        markup = repair_headword(markup, key, nth, old, new)
        issues.append(f"repaired-by-hand:{old}>{new}")
    repairs = [(re.escape(nfc(old)), new, f"{old}>{new}") for old, new in REPAIRS.get(key, ())]
    repairs += [(rf"(?<![{DEV}])" * bool(re.match(rf"[{DEV}]", old)) + re.escape(braces(nfc(old)))
                 + rf"(?![{DEV}])" * bool(re.search(rf"[{DEV}]$", old)), braces(new), f"{old}>{new}")
                for old, new in WORDS.get(key, ())]
    for pattern, new, note in repairs:
        markup, count = re.subn(pattern, lambda _: nfc(new), markup)
        if not count:
            raise ValueError(f"{key}: repair no longer matches the frozen markup: {note}")
        issues.append("repaired-by-hand:" + note)
    for ring, old, new in JOINTS.get(key, ()):
        markup = repair_joint(markup, key, ring, old, new)
        issues.append(f"joint-vowel-restored:{old}>{new}")
    markup = repair_signs(markup)
    words = []
    for name, table in (("definition", DEFINITIONS), ("quotation", QUOTATIONS), ("equivalent", EQUIVALENTS)):
        for nth, old, new in table.get(key, ()):
            found = list(re.finditer(rf"(?<![{DEV}])" + r"(?:-\s+)?".join(map(re.escape, old)) + rf"(?![{DEV}])", markup))
            if len(found) < nth or not nth and len(found) != 1:
                raise ValueError(f"{key}: {len(found)} times {old}, not one or {nth}")
            words.append((*found[max(nth, 1) - 1].span(), old, new, name))
    limit = len(markup)
    for start, end, old, new, name in sorted(words, reverse=True):
        if end > limit:
            raise ValueError(f"{key}: {old} is corrected twice")
        limit = start
        markup = markup[:start] + new + markup[end:]
        issues.append(f"{name}-corrected:{old}>{new}")
    return markup, issues


def corrections(name):
    """{article: [(number, DDSA's text, printed text)]} from one of the tables of corrections."""
    table = collections.defaultdict(list)
    with (Path(__file__).parent / "sheth_2026" / name).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            table[row["article"]].append((int(row["nth"] or 0), row["ddsa"], row["printed"]))
    return table


# Headwords that DDSA misreads, by their number in the article.  Most of them stand out of alphabetical
# order as DDSA has them, and the reading given here restores the order and agrees with the Sanskrit
# equivalent, the printed forms or the quotations of its article; others lack a dot that the page shows
# (कल्लिं, छिन्नालिंगा, समुप्पिंजल), or have a letter that only the page decides.  Without DDSA's word, the
# row is a headword that it leaves out.  Where the book itself has a misprint, the remark says so.
HEADWORDS = corrections("headwords.tsv")


def repair_headword(markup, key, nth, old, new):
    """Correct the nth headword of an article, or add one that DDSA left out.

    Such a word comes after the others, wherever the book has it: the keys of the rows count the
    headwords, and those of the others must not change.
    """
    head, end, rest = markup.partition("</hw>")
    words = list(re.finditer(r"<b>([^<]*)</b>", head))[::2]  # each has its romanization after it
    if not old:
        if nth != len(words) + 1:
            raise ValueError(f"{key}: {new} would be headword {len(words) + 1}, not {nth}")
        return f"{head}, <b>{new}</b> <b>{romanize(new)}</b>{end}{rest}"
    if nth > len(words) or words[nth - 1].group(1).strip() != nfc(old):
        raise ValueError(f"{key}: headword {nth} is not {old}")
    return head[:words[nth - 1].start(1)] + nfc(new) + head[words[nth - 1].end(1):] + end + rest


# Sheth prints the vowel in which two members of a compound meet directly after the ring
# (समर° + °ाइच्च = समराइच्च), where it looks like a danda.  DDSA drops it in most cases or reads it as
# the ि of the next letter.  The table has every place where the printed page shows it and DDSA does
# not, by the number of the ring in the article; page N of DDSA is leaf N + 69 of the scan
# PaiaSaddaMahannavoOCRPlusBookmarks at archive.org.
JOINTS = collections.defaultdict(list)
with (Path(__file__).parent / "sheth_2026" / "joint-vowels.tsv").open(encoding="utf-8") as _table:
    for _row in csv.DictReader(_table, delimiter="\t"):
        JOINTS[_row["article"]].append((int(_row["ring"]), _row["ddsa"], _row["printed"]))


# Words of the definitions that DDSA misreads, breaks in two, joins or gives with a wrong sign: a space
# or a long dash for the hyphen of a compound, a hyphen for a long dash.  They were found by comparing
# every word with machine readings of the printed book, and the doubtful ones were looked at on a clean
# scan of it (Tyxh_paia-sadda-mahannavo at archive.org).  OCR prefers common words to the rare or misspelt
# one that the book has, so its majority alone decides nothing; where DDSA has a slip of the book, the
# word stays.  The column "scans" has the number of six OCR texts that read the printed word and, where
# that is under three, the reading of most of them.  A word that occurs more than once in its article
# has the number of the occurrence.  A comma after the word is one that DDSA drops, a word without
# its stop or comma one that DDSA adds.
DEFINITIONS = corrections("definition-words.tsv")


# Words of the Prakrit quotations that DDSA misreads, found by comparing all of them with the machine
# readings and read on the page image.  The commonest fault is the old type of ण्ण and ण्ह, whose
# first letter DDSA takes for a whole ण; a genuine णण (जणणी, गणणाए) or णह (गणहर) stays.
QUOTATIONS = corrections("quotation-words.tsv")


# Sanskrit equivalents of the articles of September that DDSA misreads; those of the others are among WORDS.
EQUIVALENTS = corrections("sanskrit-words.tsv")


def repair_joint(markup, key, ring, old, new):
    places = [m.start() for m in re.finditer("°", markup)]
    start = places[ring - 1] if ring <= len(places) else len(markup)
    # DDSA keeps the hyphen of a word broken over two lines
    word = re.compile("(?:-\\s+)?".join(map(re.escape, old)) + rf"(?![{DEV}])").match(markup, start)
    if not word:
        raise ValueError(f"{key}: ring {ring} is not followed by {old}: {markup[start:start + 30]}")
    return markup[:start] + new + markup[word.end():]


def braces(text):
    return text.replace("{", "<etymology>").replace("}", "</etymology>")


def repair_signs(text):
    """Undo DDSA's encoding damage: signs out of order, and two vowel signs on one letter."""
    text = re.sub(r"([क-ह])([िीे])्([क-ह])(?!्)", r"\1्\3\2", text)
    text = re.sub(r"([ािीुूृेैोौ])्(?=[^\S]|[क-हं<]|$)", r"\1", text)
    text = re.sub(r"ा([ीो])|ि(?:(ी)(?![ंँ\u0900-\u0963])|(ा))", lambda m: "".join(filter(None, m.groups())), text)
    text = re.sub(r"([ािीुूृेैोौ])[ािीुूृेैोौॉ]+", r"\1", text)
    text = re.sub(r"र्[इई]", "ई", text).replace("श्रृ", "शृ")
    text = re.sub(r"ङ(?!्)(?=[कखगघम])", "ङ्", text)
    text = re.sub(r"ङ(?!्)", "ह", text)
    text = re.sub(r"(?<=[क-हािीुूृेैोौ]):", "ः", text)  # the visarga, typed as a colon (छ:, पुन:)
    text = re.sub(r"ः(?=\s+[‘'])", ";", text)  # the semicolon before an example
    text = re.sub(r",(?: ,)+", ",", text)
    text = re.sub(r"\u093c+", "\u093c", text)
    text = re.sub(r"(?<=[क-हा-ौ]-)[ािीुूृेैोौॉ] ?(?=[अ-ह])", "", text)  # a vowel sign after a hyphen
    return re.sub(r"ज्भ", "ज्झ", text.replace("व्भ", "ब्भ"))


# Letters that DDSA confuses, in words whose sound pattern leaves only one reading: Prakrit has
# geminates, nasals before a stop and ण्ह म्ह ल्ह, but no other groups (He 1.177ff., 2.77ff.).
MISREAD = [
    (r"\u093c", ""),  # the nukta belongs to Hindi
    (r"ॉ|ः$|(?<=[^°])[।|]$", ""),
    (r"ठ्ठ|ठ्ट", "ट्ठ"),
    (r"ब्ह", "ब्भ"),
    (r"स्थ|त्य", "त्थ"),
    (r"द्व", "द्ध"),
    (r"ग्ध", "ग्घ"),
    (r"व्य", "व्व"),
    (r"ङ(?!्)", "ह"),
    (r"र्माण$", "माण"),
    (r"र्((?:[क-ह]्)*[क-ह][ािीुूेो]?)ं?", r"\1ं"),  # the anusvara printed above, read as repha
    (r"ृ", "ू"),
    (r"ौ$", "ी"),
]
# Tatsama, Apabhramsha, Magadhi, Paishachi and Shauraseni words keep the letters that they are printed
# with, and so do the spellings of the grammarian Lakshmidhara (अब्हिडइ, षड्).
KEPT = re.compile(r"गृण्ह|गृन्ह|य्चि|मौलिअ|(?:इ|ई)श्शं|°सौ|^(?:अब्हिड|अब्हुत्त|भस्थ)|^(?:पृथुम|मुणीश|व्युड|बखाण)$")


def repair_letters(native, lects=()):
    text = unicodedata.normalize("NFC", repair_signs(native))
    if KEPT.search(text):
        return text.replace("°सौ", "°सो")
    text = unicodedata.normalize("NFD", text)
    for pattern, right in MISREAD:
        text = re.sub(pattern, right, text)
    text = unicodedata.normalize("NFC", text)
    if "श" in text and not {"मा", "चूपै"} & set(lects):
        text = text.replace("श", "स")
    return text.replace("पौरुसि", "पोरुसि")


def headwords(markup, key):
    """[(native, roman)] of an article, and what had to be repaired in it."""
    lects = LECTS & set(re.findall(rf"[{DEV}]+", re.sub(r"<[^>]+>|देखो.*", " ", markup.partition("</hw>")[2][:60])))
    node = BeautifulSoup(markup, "html.parser").find("hw")
    printed = [nfc(b.get_text()).strip() for b in node.find_all("b")]
    pairs, issues = [], []
    for native, roman in zip(printed[::2], printed[1::2]):
        fixed = repair_letters(native, lects)
        if fixed != native:
            issues.append(f"headword-repaired:{native}>{fixed}")
            native, roman = fixed, romanize(fixed)
        if roman != romanize(native):
            issues.append(f"headword-romanized-from-devanagari:{roman}>{romanize(native)}")
            roman = romanize(native)
        if (key.partition(":")[2], native) in DOUBTFUL:
            issues.append("headword-reading-doubtful:" + native)
        pairs.append((native, roman))
    return pairs, issues


# ------------------------------------------------------------------------- parser

# Read as works in the citations of DDSA's copy, but the first words of glosses and quotations.
NOT_WORKS = set("""
प्राप्त अप अन्त सूत्र पत्र भाग वस्त्र कर्मं मंगल टी भा वा वि मन दश भाव रत्न प्रति धर्म भव शौ टा श ठ धे
""".split())


def vocabulary(glosses):
    """How often each Hindi word, and each part of a hyphenated one, stands in the definitions."""
    words = collections.Counter()
    for gloss in glosses:
        for word in re.findall(rf"[{DEV}]+(?:-[{DEV}]+)*", gloss):
            words.update({word, *word.split("-")})
    return words


def cited_works(references, catalogue):
    """The abbreviations that citations begin with.

    Those of the printed list, and every other word that begins more than four citations: DDSA
    misreads some abbreviations hundreds of times (पणह for पण्ह).  ``sheth_references.py`` finds the
    work that is meant.
    """
    cited = collections.Counter()
    for reference in references:
        for part in reference.strip("()").split(";"):
            match = re.match(rf"\s*([{DEV}]+)", part)
            if match:
                cited[match.group(1)] += 1
    listed = {work["Abbreviation"].split()[0] for work in catalogue}
    return frozenset(({word for word, count in cited.items() if count > 4} | listed) - NOT_WORKS)


ORDINAL = re.compile(r"(?:वाँ|वां|वीं|वें|वी|वाी|रा|री|रे|था|थी|ठा|ठी|ला|ली|लाख|हजार|करोड)$")
# A quoted word that Hindi grammar needs belongs to the definition, not to the examples.
QUOTE_LEADS = {"में", "को", "का", "की", "के", "जिसे", "अर्थात्", "यथा", "शब्द", "अक्षर", "नाम"}
# A second sentence of a numbered definition that is no other sense: the word in another language, or
# the beginning of a list ("the arts of men are these: 1 …").
REMARK = re.compile(r"गु०|गुजराती में|मराठी में|[^;]* ये हैं")
# Single letters, digits and marks that stand alone after a full stop: dirt on the page.
STRAY = re.compile(r"[क-ह]़?|[A-Za-z]|[<>]|ऑ|[०-९]+")


class Parser:
    """Walk one article.

    ``hindi`` counts the words of the glosses already installed and ``works`` holds the
    abbreviations of the works the dictionary cites; both come from the frozen source files.
    """

    def __init__(self, hindi, works):
        self.hindi, self.works = hindi, works
        self.citations = Citations(works, hindi)

    # -- looking around

    def skip(self, i, step=1):
        """Index of the nearest token at or after ``i`` that is not a DDSA boundary mark."""
        while 0 <= i < len(self.tokens) and self.tokens[i].kind in ("D[", "]D", "BRK", "ILL"):
            i += step
        return i

    def kind(self, i):
        i = self.skip(i)
        return self.tokens[i].kind if i < len(self.tokens) else "END"

    def text(self, i):
        i = self.skip(i)
        return self.tokens[i].text if i < len(self.tokens) else ""

    def after(self, i):
        return self.skip(i + 1)

    def before(self, i):
        i = self.skip(i - 1, -1)
        return self.tokens[i] if i >= 0 else Token("START", "", 0, 0)

    def is_pos(self, i):
        i = self.skip(i)
        return self.kind(i) == "CAT" or (self.kind(i) == "WRD" and self.text(i) in POS)

    def dotted_pos(self, i):
        i = self.skip(i)
        return self.kind(i) == "WRD" and self.text(i) in POS and self.kind(self.after(i)) == "DOT"

    def label(self, i):
        """The canonical verb-form label at ``i``, or None.

        कर्म, भवि and कृ are ordinary words too, so a label needs its stop and a Prakrit word
        after it, or without the stop a word that is plainly a form of the headword.
        """
        i = self.skip(i)
        if self.kind(i) != "WRD" or self.text(i) not in PARADIGM:
            return None
        label = PARADIGM[self.text(i)]
        if self.before(i).text in ("+", "=") or self.text(i) == "वक्र" and self.kind(self.after(i)) != "DOT":
            return None
        first = word = self.after(i)
        while self.kind(word) in ("DOT", "DEG", "COM", "DASH", "DAN") and word < first + 4:
            word = self.after(word)
        stopped = self.kind(first) in ("DOT", "DEG") or self.kind(first) == "DASH" and \
            self.text(i).endswith("कृ")
        if label == "कर्म" and self.kind(first) == "COM" and self.is_verb() and self.kind(word) == "WRD":
            stopped = self.hindi[unbroken(self.text(word))] == 0 and bool(FINITE.search(self.text(word)))
        sure = label in UNDOTTED or label == "प्रयो"
        if not sure and self.entry.tags and not self.is_verb() and ("-" in unbroken(self.text(word)) or similarity(
                unbroken(self.text(word)), self.entry.natives[0]) < 0.5):
            return None
        if (stopped or sure) and (self.is_verb() or not self.entry.tags) and (
                self.kind(word) in ("QUO", "REF", "SEM") or self.label(word)):
            return label
        if stopped and self.kind(word) in ("SUB", "LECT", "QUO"):
            return label
        if self.kind(word) != "WRD":
            return None
        form = unbroken(self.text(word))
        if form in SEE:
            return label if stopped else None
        if (stopped or sure) and not self.is_hindi(form):
            return label
        if self.is_verb() and (stopped and label == "कृ" or label == "भूका" and not self.hindi[form]):
            return label
        return label if similarity(form, self.entry.natives[0]) >= 0.5 and not self.hindi[form] else None

    def reading(self, word):
        """A printed form or compound element with DDSA's damage undone, and a note of the change."""
        word = unbroken(word).replace("-", "")
        fixed = repair_letters(word, [t.text for t in self.tokens if t.kind == "LECT"])
        if fixed != unicodedata.normalize("NFC", word):
            self.entry.issues.append(f"reading-repaired:{word}>{fixed}")
        return fixed

    def inflected(self, word):
        """A printed form, read with the letters of its headword where DDSA confuses ब with व or
        lost the virama of a cluster."""
        read = fixed = self.reading(word)
        heads = [native.strip("°") for native in self.entry.natives]
        for wrong, right in ("बव", "वब"):
            if read[:1] == wrong and not KEPT.search(read) and all(head[:1] == right for head in heads):
                fixed = right + read[1:]
        for head in heads:
            broken = head.replace("्", "")
            if broken != head and len(broken) > 2 and fixed.startswith(broken):
                fixed = head + fixed[len(broken):]
        if fixed != read:
            self.entry.issues.append(f"reading-repaired:{read}>{fixed}")
        return fixed

    def is_hindi(self, word):
        word = unbroken(word)
        return self.hindi[word] > 1 and similarity(word, self.entry.natives[0]) < 0.75

    def see(self, i):
        i = self.skip(i)
        if self.kind(i) != "WRD":
            return False
        word = self.text(i)
        if word in SEE:
            if self.text(self.after(self.after(i))) == "देखिए":
                return False  # उअह 'look!': "देखो, देखिए" is the definition
            # and so is "देखा हुआ" 'seen'
            return word != "देख" and word != "देखा" or self.kind(self.after(i)) == "WRD" and \
                self.text(self.after(i)) not in ("हुआ", "गया", "जाता") and \
                self.kind(self.after(self.after(i))) in ("REF", "DAN", "EQ", "END", "SUB", "SEM")
        return word in SEE_BEFORE and self.text(self.after(i)) in SEE

    # -- the walk

    def parse(self, markup, key=""):
        markup, issues = repaired(markup, key)
        self.tokens, self.buffer = tokenize(markup, self.works, self.hindi, self.citations)
        self.entries, self.last = [], None
        self.enumerating = 0
        self.pairs, repairs = headwords(markup, key)
        self.labels = {native: [lect] for native, lect in LABELLED.findall(markup)}
        i = self.head(0, issues + repairs, key)
        while i < len(self.tokens):
            j = self.step(i)
            assert j > i, (i, self.tokens[i])
            i = j
        self.close_entry()
        label = MISLABELLED.get(key.partition(":")[2])
        if label:
            assert self.entries[0].tags == POS[label].split(), (key, self.entries[0].tags)
            self.entries[0].tags = ["verb"]
            self.entries[0].issues.append(f"label-corrected:{label}>क्रि")
        for entry in self.entries:
            for part in [entry, *entry.senses]:
                if "verb" in (part.tags or entry.tags):
                    part.etyma = [root(text) for text in part.etyma]
            for form in entry.forms:
                shape = next((label for label, ending in SHAPES if ending.search(form.native)), "")
                if shape and not form.label and not any(form.native == native for native in entry.natives):
                    form.label = shape
                    entry.issues.append(f"label-from-ending:{form.native}>{shape}")
                article = key.partition(":")[2]
                printed = form.printed or form.native
                if {(article, printed), (article, f"{form.label}. {printed}")} & DOUBTFUL:
                    form.doubt = "reading"
                    entry.issues.append("form-reading-doubtful:" + printed)
                elif re.search(r"\(\s*\?", form.printed):
                    form.doubt = "print"
                    entry.issues.append("form-queried-in-print:" + form.printed)
            if entry.kind == "compound":
                for element in entry.printed:
                    if (key.partition(":")[2], element) in DOUBTFUL:
                        entry.issues.append("compound-reading-doubtful:" + element)
        return self.entries

    def use(self, start, end, role):
        for token in self.tokens[start:end]:
            token.role = token.role or role

    def open_entry(self, entry):
        if self.entries:
            self.close_entry()
        self.entries.append(entry)
        self.entry, self.last = entry, None
        self.sense = Sense()
        entry.senses.append(self.sense)
        self.enumerating = 0
        self.running = []  # the form label in force, up to the next full stop

    def current_number(self):
        return max((self.last_number(s.number) for s in self.entry.senses if s.number), default=0)

    @staticmethod
    def last_number(printed):
        return number(re.split(r"[-–]", printed)[-1])

    def empty(self, sense=None):
        sense = sense or self.sense
        return not (sense.gloss or sense.quotes or sense.crossreferences or sense.references)

    def head(self, i, issues, key):
        while self.tokens[i].kind != "HW":
            i += 1
        self.use(0, i + 1, "headword")
        natives = [native for native, _ in self.pairs]
        entry = Entry("head", natives=natives, labels=self.labels, issues=issues)
        # "कयलि, °ली": a later headword printed by its ending alone.
        natives[1:] = [native if not native.startswith("°") or natives[0].startswith("°") else
                       abbreviated(natives[0], native) for native in natives[1:]]
        self.owner = CONTINUED.get(key.partition(":")[2])
        self.stem = STEMS.get(key.partition(":")[2])
        assert not self.stem or self.stem in [native.strip("°") for native in natives], key
        if self.owner:
            entry.kind, entry.printed = "compound", list(natives)
            entry.natives = [expand(self.owner[1], native) for native in natives]
        self.open_entry(entry)
        i += 1
        while i < len(self.tokens):
            token = self.tokens[i]
            if token.kind == "ILL" or token.text in tuple("}/?{\\") or (
                    token.kind in ("DEG", "EQ") and self.see(i + 1)):
                token.role = "layout"
            elif token.text == "(?)":
                token.role = "layout"
                self.entry.issues.append("headword-queried-in-print")
            elif token.kind == "LECT":
                self.entry.lects.append(token.text)
                token.role = "lect"
            elif token.kind == "CAT":
                self.entry.tags += self.pos_tags(token.text)
                token.role = "pos"
            elif token.kind == "WRD" and self.is_pos(i) and not self.entry.tags and (
                    self.kind(self.after(i)) in ("ETY", "DOT", "BRA", "LECT", "WRD", "NUM")):
                self.entry.tags += self.pos_tags(token.text)
                token.role = "pos"
                if self.kind(i + 1) == "DOT":
                    i = self.after(i)
                    self.tokens[i].role = "pos"
            elif token.kind == "WRD" and self.is_pos(i) and self.empty() and not self.entry.etyma and \
                    self.kind(self.after(i)) in ("ETY", "BRA"):
                self.entry.tags += self.pos_tags(token.text)
                token.role = "pos"
            elif token.kind == "WRD" and self.is_pos(i) and self.kind(self.after(i)) == "DOT" \
                    and self.empty():
                self.entry.tags += self.pos_tags(token.text)
                token.role = "pos"
                i = self.after(i)
                self.tokens[i].role = "pos"
            elif token.kind in ("ETY", "BRA"):
                self.entry.etyma.append(self.equivalent(token))
                token.role = "etymology"
            elif token.kind == "BRK":
                token.role = "layout"
            elif token.kind == "COM" and self.kind(i + 1) == "SUB" and not self.entry.etyma:
                token.role = "punctuation"
            elif token.kind == "SUB" and not self.entry.etyma and self.empty() and (
                    self.is_pos(i + 1) or self.kind(i + 1) == "ETY"
                    or self.before(i).kind == "COM" and self.see(i + 1)):
                # "अंगुरि, °री स्त्री": a second headword, printed by its ending alone.
                alternate = abbreviated(self.entry.natives, token.text)
                self.entry.natives += [alternate] if alternate else []
                self.entry.issues.append("alternate-headword-expanded:" + token.text)
                token.role = "headword"
            else:
                break
            i += 1
        return i

    @staticmethod
    def equivalent(token):
        return equivalent_text(token.text.strip("[]")) if token.kind == "BRA" else token.text

    def pos_tags(self, labels):
        return [tag for label in labels.split() for tag in (
            POS[label] if label in POS else PARADIGM_LABELS[PARADIGM[label]][0]).split()]

    def step(self, i):
        token = self.tokens[i]
        kind = token.kind
        if kind in ("D[", "]D", "BRK", "ILL"):
            token.role = "layout"
            return i + 1
        if kind == "NUM" and self.is_sense_number(i):
            return self.open_sense(i)
        if not token.text.strip("{}[]() ") and kind == "ETY":
            token.role = "layout"
            return i + 1
        if kind == "SUB" and self.is_marked_form(i):
            return self.read_forms(i, [])
        if kind == "SUB" and self.is_compound(i):
            return self.open_compound(i)
        if self.dotted_pos(i) and POS[token.text] == "noun f" and self.is_defined_feminine(i):
            element = self.after(self.after(i))
            self.use(i, element, "pos")
            return self.open_compound(element, self.pos_tags(token.text))
        if kind == "HW" or kind == "WRD" and self.is_lost_headword(i):
            return self.open_lost_headword(i)
        if self.label(i):
            return self.paradigm(i)
        if kind == "WRD" and self.is_feminine(i):
            return self.feminine(i)
        if self.dotted_pos(i) or (kind == "CAT" and self.empty()):
            return self.sense_pos(i)
        if kind == "NUM" and self.before(i).kind == "REF" and self.kind(self.after(i)) == "DAN" or \
                kind == "WRD" and self.is_pos(i) and self.kind(self.after(i)) == "SUB" and not self.empty():
            token.role = "stray-character"
            self.entry.issues.append("stray-character:" + token.text)
            return i + 1
        if self.see(i):
            return self.cross_reference(i)
        if kind == "QUO":
            return self.quotation(i)
        if kind == "LECT":
            token.role = "lect"
            if self.last and self.last[0] == "forms":
                for form in self.last[1]:
                    form.lects = form.lects or [token.text]
            elif self.last and self.last[0] in ("quote", "form-quote"):
                # "कोटी, करोड़; 'नवसु पयकोडिसहसेहिं' (मा)": the language of the quotation
                (self.last[1] or self.sense).quotes[-1] += f" ({token.text})"
            elif self.empty() and self.sense is self.entry.senses[0]:
                self.entry.lects.append(token.text)
            else:
                self.sense.lects.append(token.text)
            return i + 1
        if kind == "REF" or self.is_citation(i):
            token.role = "reference"
            self.attach_reference(token.text)
            return i + 1
        if kind in ("ETY", "BRA") and self.empty():
            token.role = "etymology"
            (self.sense if self.sense.number else self.entry).etyma.append(self.equivalent(token))
            return i + 1
        if self.kind(i) == "EQ" and self.see(self.after(i)) or token.text == "?" and self.before(i).kind == "QUO":
            token.role = "punctuation"
            return i + 1
        if kind in ("DAN", "SEM", "COM", "COL", "DOT", "DASH") or token.text in tuple("}{/!()[]"):
            token.role = "punctuation"
            if kind == "DAN":
                self.running = []
                if self.last and self.last[0] == "forms":
                    self.last = ("closed", self.last[1])
            return i + 1
        return self.running_text(i)

    # -- numbers

    def is_sense_number(self, i):
        value, current = number(self.tokens[i].text), self.current_number()
        opened = i > 0 and self.tokens[i - 1].kind == "D["
        previous, following = self.before(i), self.after(i)
        if self.kind(following) in ("COM", "END", "REF") and not opened:
            return False
        if self.kind(following) == "DAN" and previous.kind == "REF":
            return False
        if self.kind(following) == "WRD" and ORDINAL.match(self.text(following)) \
                and len(self.text(following)) < 5 \
                and not (opened and value == current + 1):  # "२ लाख रुपया जिसका मूल्य हो", "price a lakh of rupees"
            return False
        if self.enumerating:
            if value == self.enumerating + 1:
                self.enumerating = value
                return False
            self.enumerating = 0
        if value == 1 and not self.empty() and previous.kind in ("DASH", "COL") and (
                current or self.listed(i)):
            self.enumerating = 1
            return False
        if opened:
            return previous.kind != "COM" or value != current + 1 or not self.listed(i)
        if previous.kind == "SEM" and current and value == current + 1:
            return not self.listed(i)
        if previous.kind not in ("DAN", "REF", "ETY", "BRA", "CAT", "LECT", "QUO", "START", "HW", "DASH"):
            return previous.role in ("pos", "crossreference", "etymology") and value == current + 1
        if value == current + 1 or value == 1:
            return True
        if current == 0 and value == 2 and not self.empty():
            return True
        if not current and self.sense.crossreferences and not self.sense.gloss:
            return True  # "ओह देखो ओघ। ५ सूत्र": a fifth sense beside the four of ओघ
        return previous.kind == "DAN" and (current < value <= current + 3 or self.dotted_pos(following))

    def listed(self, i):
        """An inline list, "sons — 1 X, 2 Y and 3 Z", is one definition, not three senses."""
        value = number(self.tokens[i].text)
        for j in range(i + 1, min(i + 14, len(self.tokens))):
            token = self.tokens[j]
            if token.kind == "NUM" and number(token.text) == value + 1:
                return self.before(j).kind == "COM" or self.before(j).text in ("और", "तथा")
            if token.kind in ("REF", "DAN", "SUB"):
                return False
        return False

    def open_sense(self, i):
        start, printed = i, self.tokens[i].text
        j = self.after(i)
        if self.kind(j) == "DASH" and self.kind(self.after(j)) == "NUM" \
                and number(self.text(self.after(j))) > number(printed):
            j = self.after(j)
            printed += "-" + self.text(j)
            j = self.after(j)
        elif self.kind(j) == "NUM" and self.text(j) == printed:
            j = self.after(j)
        if self.kind(j) in ("DOT", "DASH"):
            j = self.after(j)
        value, intro = number(printed.split("-")[0]), "; ".join(self.sense.gloss)
        if not self.sense.number and value == 1 and self.sense.gloss:
            if re.search(r"अव्यय|अर्थ", intro):
                self.entry.intro = intro
                self.sense.gloss.clear()
            elif self.before(start).kind in ("DASH", "COL"):
                self.entry.lead = intro
                self.sense.gloss.clear()
        elif value == (self.last_number(self.sense.number) if self.sense.number else 1) + 2 \
                and len(self.sense.cuts) == 1:
            if not self.sense.number:  # "X. Y. 3 Z": the first numeral is missing too
                self.sense.number = "१"
                self.entry.issues.append("sense-numeral-restored:१")
            self.restore_numeral()
        if self.sense.number or not self.empty():
            self.sense = Sense()
            self.entry.senses.append(self.sense)
        self.sense.number = printed
        self.last = None
        self.use(start, j, "sense-number")
        if self.is_pos(j) and not self.is_feminine(j) and (self.dotted_pos(j) or self.kind(j) == "CAT" or
                                                            self.text(j) in ("पुं", "पुंन", "स्त्रीन", "पुंस्त्री", "क्रिवि", "वि", "सक", "अक", "उभ")
                                                            or self.see(self.after(j))):
            j = self.sense_pos(j)
            if self.text(j) == printed:  # "२ वि. २ उत्कर्षरहित"
                self.tokens[j].role = "layout"
                j = self.after(j)
        return j

    def close_entry(self):
        """"1 X. Y.": the second sentence is the last sense.  The book itself leaves out its numeral."""
        if self.sense.number and len(self.sense.cuts) == 1 \
                and not REMARK.match(self.sense.gloss[self.sense.cuts[0][0]]):
            self.restore_numeral()

    def restore_numeral(self):
        """"1 X. Y. 3 Z": the second sentence is the sense whose numeral DDSA or the book lost."""
        sense = self.sense
        gloss, quotes, crossreferences, references, forms = sense.cuts.pop()
        value = str(self.last_number(sense.number) + 1)
        lost = Sense(number=value.translate(str.maketrans("0123456789", "०१२३४५६७८९")),
                     gloss=sense.gloss[gloss:], quotes=sense.quotes[quotes:],
                     crossreferences=sense.crossreferences[crossreferences:],
                     references=sense.references[references:])
        del sense.gloss[gloss:], sense.quotes[quotes:]
        del sense.crossreferences[crossreferences:], sense.references[references:]
        self.entry.senses.append(lost)
        for form in self.entry.forms[forms:]:
            form.sense = len(self.entry.senses) - 1
        self.entry.issues.append("sense-numeral-restored:" + lost.number)
        self.sense = lost

    def sense_pos(self, i):
        start, tags = i, []
        i = self.skip(i)
        while self.is_pos(i) and (self.kind(i) == "CAT" or self.kind(self.after(i)) == "DOT" or not tags):
            if tags and self.kind(i) == "WRD" and self.kind(self.after(i)) != "DOT":
                break
            tags += self.pos_tags(self.text(i))
            i = self.after(i)
            if self.kind(i) == "DOT":
                i = self.after(i)
        self.use(start, i, "pos")
        if not self.empty():
            # A new part of speech without its own numeral still starts a new sense.
            self.sense = Sense()
            self.entry.senses.append(self.sense)
        self.sense.tags += tags
        self.last = None
        return i

    # -- references

    def is_reference(self, text):
        bare = text.strip("()[] ")
        if re.fullmatch(r"[०-९]+(?:, ?[०-९]+)+", bare):
            return True  # its abbreviation was lost
        if re.match(rf"[{DEV}]+° [{DEV}]", bare):
            return True
        first = re.match(rf"[{DEV}]+", bare)
        if not first or first.group() not in self.works:
            return False
        rest = bare[first.end():].strip()
        return not rest or rest[0] in ";,—–-" or bool(re.match(
            r"(?:(?:टी|टि|भा|पत्र|पृ|नि|चू)[\s.]*)?[—–\s.,]*[०-९0-9]", rest))

    def is_citation(self, i):
        """A bracket that names a work.  "लव (काल-मान) का एक भेद" has none, though a work is called काल."""
        token = self.tokens[i]
        return token.kind == "PAR" and not token.remark and self.is_reference(token.text) and not (
            self.text(self.after(i)) in POSTPOSITIONS and not re.search("[०-९]", token.text))

    def attach_reference(self, text):
        if self.last and self.last[0] == "forms":
            for form in self.last[1]:
                form.references.append(text)
            self.last = ("closed", self.last[1])
        elif self.last and self.last[0] == "form-quote":
            self.last[1].references.append(text)
        else:
            self.sense.references.append(text)

    # -- compounds and headwords whose own markup was lost

    def base(self):
        """The entry whose word ° stands for."""
        if self.owner:
            return Entry("head", natives=[self.owner[1]])
        return next(e for e in reversed(self.entries) if e.kind != "compound")

    def expanded(self, element, entry):
        base = self.base()
        stem = self.stem if self.stem and base is self.entries[0] else base.natives[0]
        if element.strip("°")[:1] in ("ा", "।", "|") and re.search("[िीुू]$", stem):  # गलि, गलिअ: °ास्स [°ाश्व]
            stem = next((native for native in base.natives if not re.search("[िीुू]$", native)), stem)
        return expand(stem, element, entry.tags, entry.etyma)

    def compound_tail(self, i):
        """Index after "°X, °Y", or None when no element stands at ``i``."""
        i = self.skip(i)
        if self.kind(i) != "SUB":
            return None
        while True:
            j = self.after(i)
            if self.text(j) == "(?)":
                j = self.after(j)
            if self.kind(j) in ("COM", "DOT", "SEM") and self.kind(self.after(j)) == "SUB":
                i = self.after(j)
            elif self.kind(j) == "SUB":
                i = j
            elif self.kind(j) == "COM" and self.unmarked_elements(self.after(j)):
                i = self.unmarked_elements(self.after(j))
            else:
                return j

    def unmarked_elements(self, i):
        """"°णिस, निस, निसि न [°निश]": the last of the elements printed without their own mark."""
        last = None
        while self.kind(i) == "WRD" and not self.is_pos(i):
            last, j = i, self.after(i)
            if self.kind(j) == "COM":
                if self.is_pos(self.after(j)) or self.kind(self.after(j)) == "SUB":
                    return last
                i = self.after(j)
                continue
            return last if self.is_pos(j) or self.kind(j) in ("ETY", "BRA") else None
        return None

    def is_compound(self, i):
        j = self.compound_tail(i)
        if j is None:
            return False
        if self.kind(j) in ("CAT", "ETY", "BRA", "LECT") or self.is_pos(j) or self.see(j):
            return True
        if re.search(rf"(?:स्त्री|पुंन|पुं)$", self.text(i)) and self.kind(j) == "ETY":
            return True
        return self.before(i).kind in ("DAN", "REF", "ETY", "NUM", "QUO") or \
            self.before(i).role == "crossreference"

    def is_marked_form(self, i):
        """"अतिउट्ट … °तिउट्टइ (…)": a finite form shortened to its ending."""
        return self.is_verb() and self.entry.kind == "head" and self.kind(self.after(i)) == "REF" \
            and bool(FINITE.search(self.text(i)))

    def open_compound(self, i, tags=()):
        start, end = i, self.compound_tail(i)
        elements, queried, tags = [], [], list(tags)
        for token in self.tokens[i:end]:
            element = "°" + unbroken(token.text).lstrip("°")
            if token.kind in ("SUB", "WRD") and element not in elements:
                elements.append(element)
            elif token.text == "(?)":
                queried.append(elements[-1])
        # "°जिज्झ (?), °जिब्भ": the spelling that Sheth doubts comes after the others
        elements.sort(key=queried.__contains__)
        glued = re.fullmatch(rf"(°.+?)(स्त्री|पुंन|पुं)", elements[-1])
        if glued and self.kind(end) == "ETY":
            elements[-1] = glued.group(1)
            tags += self.pos_tags(glued.group(2))
        entry = Entry("compound", printed=elements, tags=tags,
                      issues=["compound-queried-in-print:" + element for element in queried])
        self.entry, owner = entry, self.entry
        elements = [self.reading(element) for element in elements]
        self.entry = owner
        self.use(start, end, "compound")
        i = end
        while True:
            i = self.skip(i)
            following = self.after(i)
            if self.kind(i) == "LECT":
                entry.lects.append(self.text(i))
                self.tokens[i].role = "lect"
            elif self.text(i) in LECTS and (self.kind(following) in ("ETY", "BRA") or self.see(following)):
                entry.lects.append(self.text(i))
                self.tokens[i].role = "lect"
            elif self.kind(i) in ("COM", "DAN", "DOT") and self.before(i).role != "pos" \
                    and not entry.etyma and self.is_pos(following) \
                    and self.kind(self.after(following)) in ("ETY", "BRA", "DOT"):
                self.tokens[i].role = "punctuation"
            elif self.is_pos(i) and (not entry.tags or self.kind(following) in ("DOT", "ETY", "BRA")
                                     or self.kind(i) == "CAT" or self.text(i) == "ब"):
                entry.tags += [t for t in self.pos_tags(self.text(i)) if t not in entry.tags]
                self.tokens[i].role = "pos"
            elif self.text(i) in PARADIGM and self.kind(following) == "DOT" \
                    and self.kind(self.after(following)) == "ETY":
                entry.tags += self.pos_tags(self.text(i))
                self.tokens[i].role = "pos"
            elif self.kind(i) == "DOT" and self.before(i).role == "pos":
                self.tokens[i].role = "pos"
            elif self.kind(i) == "SUB" and entry.tags and not entry.etyma and self.kind(following) == "WRD" \
                    and not self.is_compound(i):
                entry.etyma.append(self.text(i))
                entry.issues.append("sanskrit-without-brackets")
                self.tokens[i].role = "etymology"
            elif self.kind(i) in ("ETY", "BRA") and not entry.etyma:
                entry.etyma.append(self.equivalent(self.tokens[i]))
                self.tokens[i].role = "etymology"
            else:
                break
            i += 1
        entry.natives = [self.expanded(element, entry) for element in elements]
        self.open_entry(entry)
        return i

    def lost_headword_tail(self, i):
        i = self.skip(i)
        while self.kind(i) == "WRD" and not self.is_pos(i) and not self.see(i):
            j = self.after(i)
            if self.kind(j) == "COM":
                i = self.after(j)
                continue
            if self.kind(j) == "LECT":
                j = self.after(j)
            if self.is_pos(j):
                following = self.after(j)
                if self.kind(following) == "DOT":
                    following = self.after(following)
                if self.kind(following) in ("ETY", "BRA"):
                    return self.after(i)
            return None
        return None

    def is_lost_headword(self, i):
        if self.before(i).kind not in ("DAN", "REF", "QUO", "SEM") and \
                self.before(i).role != "crossreference":
            return False
        if self.lost_headword_tail(i):
            return True
        # "। मुहड देखो मुहल (…)": a cross-reference article run into the one before it.
        j = self.after(i)
        return (self.before(i).kind == "DAN" and self.text(j) == "देखो"
                and not self.is_hindi(self.text(i)) and self.text(i) not in SEE_BEFORE
                and self.hindi[unbroken(self.text(i))] < 2)

    def open_lost_headword(self, i):
        start, end = i, self.lost_headword_tail(i) or self.after(i)
        words = [unbroken(t.text) for t in self.tokens[i:end] if t.kind in ("WRD", "HW")]
        self.use(start, end, "headword")
        entry = Entry("article", natives=words)
        i = end
        while self.kind(i) == "LECT" or self.is_pos(i) or self.kind(i) == "DOT" or (
                self.kind(i) in ("ETY", "BRA") and not entry.etyma):
            i = self.skip(i)
            token = self.tokens[i]
            if token.kind == "LECT":
                entry.lects.append(token.text)
                token.role = "lect"
            elif token.kind in ("ETY", "BRA"):
                entry.etyma.append(self.equivalent(token))
                token.role = "etymology"
            elif token.kind == "DOT":
                token.role = "pos"
            elif entry.tags and self.kind(self.after(i)) != "DOT" and token.text != "ब":
                break
            else:
                entry.tags += self.pos_tags(token.text)
                token.role = "pos"
            i += 1
        base = self.base()
        # Articles follow the alphabet; a word whose first syllable is not the headword's is a
        # compound whose ° was lost.
        if self.tokens[start].kind != "HW" and (
                any(e.startswith("°") for e in entry.etyma)
                or first_akshara(words[0]) != first_akshara(base.natives[0].strip("°"))):
            entry.kind = "compound"
            entry.printed = ["°" + word for word in words]
            entry.natives = [self.expanded(repair_letters(element), entry) for element in entry.printed]
            entry.issues.append("compound-mark-restored")
        else:
            entry.natives = [repair_letters(word, entry.lects) for word in words]
            entry.issues.append("article-without-its-own-markup")
        self.open_entry(entry)
        return i

    # -- printed forms

    def is_verb(self):
        return "verb" in self.sense.tags or ("verb" in self.entry.tags and not self.sense.tags)

    def formlike(self, word, labelled=False):
        word = unbroken(word)
        if "-" in word or word in SEE or word in POS:
            return False
        near = similarity(word, self.entry.natives[0])
        if word.endswith("ना") and (near < 0.95 or self.is_verb()):  # a Hindi infinitive
            return False
        if labelled:
            return near >= 0.5 or self.hindi[word] < 2
        if self.hindi[word] > 1 and near < 0.75:
            return False
        if self.is_verb():
            return near >= 0.45 or (self.hindi[word] == 0 and bool(FINITE.search(word)))
        # After a cross-reference alone, as in "फुल (अप) देखो फुर = स्फुर्। फुला (पिंग)", Hindi has no say.
        alone = bool(self.sense.crossreferences) and not self.sense.gloss
        return near >= 0.6 and (self.hindi[word] < 2 or alone)

    def paradigm(self, i):
        start, labels = i, []
        while self.label(i):
            labels.append(self.label(i))
            i = self.after(i)
            while self.kind(i) in ("DOT", "COM", "DAN", "DEG", "DASH", "SEM"):
                i = self.after(i)
        self.use(start, i, "form-label")
        self.running = labels
        end = self.unmarked_example(i)
        if end:
            self.last = ("label", labels)
            self.entry.issues += ["form-label-without-form", "quotation-mark-missing"]
            self.add_quotation(i, end)
            return end
        return self.read_forms(i, labels)

    def unmarked_example(self, i):
        """"संकृ. अंकाओ घत्तिऊण वरवीणं' (…)": forms are listed with commas, so words that run on
        without them are a quotation that lost its opening mark."""
        words, run, closed, j = 0, 0, False, i
        while j < len(self.tokens):
            kind = self.tokens[j].kind
            if kind == "WRD" and not self.label(j) and not self.see(j) and not self.dotted_pos(j):
                words += 1
                run += self.before(j).kind == "WRD" and j > self.skip(i)
            elif kind == "QUO" or self.tokens[j].text == "[":
                closed = True
                j += 1
                break
            elif kind not in ("COM", "D[", "]D", "BRK"):
                break
            j += 1
        return j if run and (closed or run > 2) and words > 1 else None

    def is_feminine(self, i):
        if POS.get(self.text(i)) != "noun f" or self.kind(self.after(i)) not in ("DOT", "DASH", "SUB"):
            return False
        j = self.after(i) if self.kind(self.after(i)) == "SUB" else self.after(self.after(i))
        if self.kind(j) == "SUB":
            return not self.is_compound(j) or self.kind(self.compound_tail(j)) == "LECT"
        end = self.after(j)
        if self.kind(j) == "WRD" and self.kind(end) == "REF" and re.fullmatch("[क-ह][ािी]", self.text(j)):
            return True  # "स्त्री. णी (…)", without its °
        return self.kind(j) == "WRD" and self.kind(end) in ("REF", "DAN", "SEM", "COM", "END", "PAR") \
            and similarity(unbroken(self.text(j)), self.entry.natives[0]) >= 0.6 \
            and self.hindi[unbroken(self.text(j))] < 2

    def is_defined_feminine(self, i):
        element = self.after(self.after(i))
        return self.kind(element) == "SUB" and self.kind(self.after(element)) in ("ETY", "BRA")

    def feminine(self, i):
        start = i
        i = self.after(i)
        if self.kind(i) != "SUB":
            i = self.after(i)
        self.use(start, i, "form-label")
        return self.read_forms(i, ["स्त्री"])

    def read_forms(self, i, labels, listed_until=0):
        labels, group, count = labels or self.running, [], 0
        while i < len(self.tokens):
            i = self.skip(i)
            kind, text = self.kind(i), self.text(i)
            if kind == "END":
                break
            token = self.tokens[i]
            if kind == "WRD" and group and group[-1].printed.endswith("…"):
                group[-1].native += self.reading(text)
                group[-1].printed = group[-1].printed.rstrip("…") + " " + text
                token.role = "form"
                i += 1
                continue
            if kind == "WRD":
                if self.label(i) or self.dotted_pos(i) or self.see(i) or self.is_lost_headword(i):
                    break
                if group and text in self.works and self.before(i).kind == "WRD" \
                        and self.kind(self.after(i)) in ("SEM", "DAN", "REF", "END"):
                    for form in group:
                        form.references.append("(" + text + ")")
                    token.role, group = "reference", []
                    i += 1
                    if self.kind(i) == "SEM" and labels:
                        self.tokens[self.skip(i)].role = "punctuation"
                        i = self.after(i)
                        continue
                    break
                listed = self.before(i).kind == "COM" and self.kind(self.after(i)) in ("COM", "REF", "DAN")
                if not self.formlike(text, bool(labels)) and not (group and labels and listed) \
                        and i >= listed_until:
                    break
                form = Form(self.inflected(text), "", " ".join(labels), printed=text)
                if labels == ["स्त्री"] and re.fullmatch("[क-ह][ािी]", text):
                    form.native = abbreviated(self.entry.natives, text, self.entry.etyma)
            elif kind == "SUB":
                if count and self.is_compound(i) and self.kind(self.compound_tail(i)) != "LECT":
                    break
                form = Form(abbreviated(self.entry.natives, self.reading(text), self.entry.etyma), "",
                            " ".join(labels), printed=text)
            elif kind == "DEG":
                if group:
                    group[-1].printed += "°"
                    infinitive = "हेकृ" in labels and re.search(r"(?:[िइ]उ|दु|उं)$", group[-1].native)
                    group[-1].native = group[-1].native.rstrip("ं") + "ं" if infinitive else ""
                token.role = "form"
                i += 1
                continue
            elif kind == "EQ" and group and self.kind(self.after(i)) == "QUO":
                end = self.quote_span(self.after(i))[0]
                group[-1].quotes.append(tidy(self.render(i, end), self.hindi))
                self.use(i, end, "quotation")
                i = end
                continue
            elif kind in ("COM", "PAR") and not self.is_citation(i):
                if kind == "PAR" and group:
                    group[-1].printed += " " + text
                    if text.startswith("(?") and self.kind(i + 1) == "WRD" and not self.label(i + 1):
                        group[-1].printed += "…"
                token.role = "form" if kind == "PAR" else "punctuation"
                i += 1
                continue
            elif kind == "SEM" and group and self.kind(self.after(i)) == "WRD" and (
                    self.formlike(self.text(self.after(i))) and not self.is_hindi(self.text(self.after(i)))
                    or self.is_verb() and not self.hindi[unbroken(self.text(self.after(i)))]):
                token.role = "punctuation"
                i += 1
                continue
            elif kind == "LECT":
                for form in group:
                    form.lects = form.lects or [text]
                token.role = "lect"
                i += 1
                continue
            elif kind in ("REF", "PAR"):
                for form in group:
                    form.references.append(text)
                token.role = "reference"
                group = []
                i += 1
                following = self.kind(i)
                if following == "COM" or (following == "WRD" and labels and not self.label(i)
                                          and self.formlike(self.text(i), True)
                                          and similarity(self.text(i), self.entry.natives[0]) >= 0.6):
                    continue
                break
            else:
                break
            form.sense = len(self.entry.senses) - 1
            token.role = "form"
            self.entry.forms.append(form)
            group.append(form)
            count += 1
            i += 1
        if count:
            self.last = ("forms", group) if group else ("closed", self.entry.forms[-1:])
        elif labels:
            # "वकृ. 'नियगवयणं अइवयंतं गयं …'": the quotation is all there is.
            self.entry.issues.append("form-label-without-form")
            self.last = ("label", labels)
        return i

    # -- cross-references, quotations and definitions

    def render(self, start, end):
        out, previous = "", None
        for token in self.tokens[start:end]:
            if token.kind in ("D[", "]D", "BRK"):
                continue
            if previous is not None:
                out += self.buffer[previous.end:token.start] if not self.buffer[
                    previous.end:token.start].strip() else " "
            out += token.text
            previous = token
        return nfc(out).strip()

    def cross_reference(self, i):
        start = i
        while i < len(self.tokens):
            token = self.tokens[i]
            kind = token.kind
            if kind == "BRK":
                target = self.before(i).text
                if self.kind(i + 1) == "EQ" or target in SEE and self.kind(i + 1) in ("SUB", "WRD") \
                        or target in SEE_BEFORE and self.kind(i + 1) == "SUB" \
                        or self.text(i + 1) in ("अर्थ", "अर्थं"):
                    i += 1
                    continue
                break
            if kind in ("D[", "]D"):
                i += 1
                continue
            if token.text.strip("()") == "दे" and self.before(i).kind == "EQ":
                i += 1
                continue
            if kind in ("DAN", "REF", "SEM", "ETY", "LECT", "QUO"):
                break
            if self.is_citation(i):
                break
            if i > start:
                if kind == "NUM" and self.is_sense_number(i):
                    break
                if kind == "SUB" and self.is_compound(i) and self.before(i).kind != "EQ" \
                        and self.before(i).text not in SEE | SEE_BEFORE | {",", "और", "तथा"}:
                    break
                if self.label(i):
                    break
                if kind == "WRD" and self.before(i).kind == "WRD" and self.before(i).text not in SEE \
                        and FINITE.search(unbroken(token.text)) \
                        and similarity(unbroken(token.text), self.entry.natives[0]) > 0.75:
                    break  # "देखो मण्ण मन्नइ, मन्नसि (…)": the forms of the headword follow
            i += 1
        self.use(start, i, "crossreference")
        text = seen(tidy(self.render(start, i), self.hindi))
        if text in SEE and self.sense.gloss and re.search(r" अर्थं?$", self.sense.gloss[-1]):
            text = self.sense.gloss.pop() + " " + text  # "अधम्म का दूसरा अर्थ देखो"
        self.last = ("see", None)
        end = i
        while self.kind(end) in ("DAN", "REF") and end < len(self.tokens):
            end = self.after(end)
        closing = self.kind(end) == "END" or self.kind(end) == "SUB"
        if self.before(start).kind == "DAN" and (self.sense.gloss or self.sense.crossreferences) and closing:
            # "… (works)। देखो X।" closes the whole article; "… देखो °X।" its own compound.
            owner = self.entry
            if self.kind(end) == "END" and "°" not in text and owner.kind == "compound":
                owner = self.base()
            owner.crossreferences.append(text)
        else:
            self.sense.crossreferences.append(text)
        return i

    def quote_span(self, i):
        """(index after the quotation, its kind): an example, part of the gloss, or a stray mark."""
        previous, following = self.before(i), self.kind(i + 1)
        if following in ("REF", "DAN", "SEM", "COM", "END", "SUB") and previous.kind in ("WRD", "DOT", "PAR"):
            return i + 1, "closing"
        j, closed = i + 1, False
        while j < len(self.tokens):
            kind = self.tokens[j].kind
            if kind == "QUO":
                closed = True
                break
            if kind in ("REF", "ETY", "LECT", "CAT") or (
                    self.is_citation(j)) or (
                    kind == "SUB" and self.is_compound(j)):
                break
            j += 1
        if not closed:
            return j, "example"
        after = self.skip(j + 1)
        if previous.kind == "DEG" and self.before(self.tokens.index(previous)).text == "गु":
            return j + 1, "gloss"
        if self.kind(after) == "EQ" and self.kind(self.after(after)) == "WRD":
            return self.after(self.after(after)), "example"
        words = [t.text for t in self.tokens[i + 1:j] if t.kind == "WRD"]
        if previous.kind == "WRD" and previous.text in QUOTE_LEADS and len(words) < 5:
            return j + 1, "gloss"
        if len(words) == 1 and self.kind(after) == "COM" and self.kind(self.after(after)) == "QUO" and (
                self.quote_span(self.after(after))[1] == "gloss"):
            return j + 1, "gloss"  # "'भू', 'पच्' आदि"
        if len(words) == 1 and previous.kind == "COM" and self.named(self.tokens.index(previous)):
            return j + 1, "gloss"  # "गुजराती में 'मकोडो', 'मंकोडो'"
        if self.kind(after) == "WRD" and not (
                self.label(after) or self.dotted_pos(after) or self.see(after)
                or self.lost_headword_tail(after)) and (
                previous.kind != "SEM" or self.hindi[unbroken(self.text(after))] > 1):
            return j + 1, "gloss"
        return j + 1, "example"

    def named(self, i):
        """Does the comma at i follow a quoted word that words such as "गुजराती में" introduce?"""
        marks = [j for j in range(i) if self.tokens[j].kind == "QUO"]
        return len(marks) > 1 and self.before(i).kind == "QUO" and (
            self.before(marks[-2]).text in QUOTE_LEADS)

    def quotation(self, i):
        end, kind = self.quote_span(i)
        if kind == "closing":
            self.tokens[i].role = "stray-quotation-mark"
            return i + 1
        if kind == "gloss":
            return self.running_text(i)
        self.add_quotation(i, end)
        return end

    def add_quotation(self, start, end):
        text = quoted(self.render(start, end))
        self.use(start, end, "quotation")
        if not text:
            return
        self.quoted_from = start
        if self.last and self.last[0] in ("forms", "closed", "form-quote") and self.last[1]:
            form = self.last[1] if self.last[0] == "form-quote" else self.last[1][-1]
            form.quotes.append(text)
            self.last = ("form-quote", form)
        else:
            if self.last and self.last[0] == "label":
                text = " ".join(label + "." for label in self.last[1]) + " " + text
            self.sense.quotes.append(text)
            self.last = ("quote", None)

    def running_text(self, i):
        start = i
        while i < len(self.tokens):
            token = self.tokens[i]
            kind = token.kind
            if kind in ("D[", "]D", "BRK"):
                i += 1
                continue
            if kind in ("DAN", "REF", "ETY", "LECT") or self.is_citation(i):
                break
            if kind == "QUO":
                end, status = self.quote_span(i)
                if status == "gloss":
                    i = end
                    continue
                if status == "closing":
                    return self.unopened_quotation(start, i)
                break
            if i > start:
                if kind == "NUM" and self.is_sense_number(i):
                    break
                if kind == "SUB" and self.is_compound(i):
                    break
                if self.label(i) or self.see(i) or self.dotted_pos(i):
                    break
                if kind == "SEM":
                    following = self.after(i)
                    if self.kind(following) == "QUO" and self.quote_span(following)[1] != "gloss":
                        break
                    if self.kind(following) in ("REF", "DAN", "END"):
                        break
            i += 1
        if i == start:
            self.tokens[i].role = "unresolved"
            return i + 1
        words = [t for t in self.tokens[start:i] if t.kind not in ("D[", "]D", "BRK")]
        if len(words) == 1 and STRAY.fullmatch(words[0].text) and self.kind(i) != "PAR":
            words[0].role = "stray-character"
            self.entry.issues.append("stray-character:" + words[0].text)
            return i
        return max(i, self.classify(start, i))

    def unopened_quotation(self, start, i):
        """"…; X Y' (work)": the opening mark is missing.  The quotation starts after the stop
        that best parts the Hindi words from the Prakrit ones."""
        def hindi(token):
            word = unbroken(token.text)
            return self.hindi[word] > 1 or any(self.hindi[x] > 4 for x in word.split("-"))

        previous = self.before(start)
        while previous.kind == "DOT":  # "'X' ... Y' (work)"
            previous = self.before(self.tokens.index(previous))
        if previous.role == "quotation" and self.tokens[start].kind != "COM":
            return self.continued_quotation(i + 1)
        words = [j for j in range(start, i) if self.tokens[j].kind == "WRD"]
        best, cut = 0, start
        for j in range(start + 1, i):
            if self.tokens[j].kind in ("SEM", "COM"):
                score = sum(1 if hindi(self.tokens[k]) == (k < j) else -1 for k in words)
                if score > best:
                    best, cut = score, j + 1
        prakrit = sum(-1 if hindi(self.tokens[k]) else 1 for k in words)
        if best < prakrit or best == prakrit and not self.empty():
            cut = start
        if self.empty() and prakrit < 0 and best <= -prakrit:
            # "उल्लंघित, अतिक्रान्त'": a definition with a stray mark behind it
            self.tokens[i].role = "stray-quotation-mark"
            self.classify(start, i)
            return i + 1
        if cut > start:
            self.classify(start, cut - 1)
            self.tokens[cut - 1].role = "punctuation"
        self.add_quotation(cut, i + 1)
        self.entry.issues.append("quotation-mark-missing")
        return i + 1

    def continued_quotation(self, end):
        """"'X' Y' (work)", "'X' (? x) Y' (work)": one quotation with a stray mark inside."""
        start = self.quoted_from
        quotes = self.last[1].quotes if self.last[0] == "form-quote" else self.sense.quotes
        label = quotes[-1][:quotes[-1].index("'")]
        quotes[-1] = label + quoted(re.sub(r"\s*['‘’“”]\s*", " ", self.render(start, end)))
        self.use(start, end, "quotation")
        self.entry.issues.append("quotation-rejoined")
        return end

    def classify(self, start, end):
        """Printed inflected forms, or the Hindi definition?  Returns where reading stopped."""
        start = self.skip(start)
        words = [t for t in self.tokens[start:end] if t.kind not in ("D[", "]D", "BRK")]
        if not words:
            return end
        content = [t for t in words if t.kind not in ("COM", "SEM", "DEG")
                   and not re.match(r"\(\s*\?", t.text)]
        if not content:
            self.use(start, end, "punctuation")
            return end
        fresh = self.empty() and self.before(start).role in ("sense-number", "pos", "etymology", "headword", "compound")
        ready = not fresh and (self.is_verb() or self.sense.gloss or self.sense.crossreferences
                               or len(self.entry.senses) > 1)
        content = [t for t in content if t.kind != "PAR"] or content
        likely = [t for t in content if t.kind == "WRD" and self.formlike(t.text)]
        listed = self.is_verb() and self.entry.forms and len(likely) > 1 and \
            len(content) == sum(t.kind in ("COM", "SEM") for t in words[:-1]) + 1 and \
            all(t.kind == "WRD" and self.hindi[unbroken(t.text)] < 4 for t in content)
        if ready and content and (len(likely) == len(content) or listed):
            stop = self.read_forms(start, [], end if listed else 0)
            return self.classify(stop, end) if stop < end else stop
        if self.is_verb():
            # "… करना पवेज्जइ (…)": the full stop between definition and form was lost.
            tail = len(words)
            while tail > 1 and words[tail - 1].kind in ("WRD", "COM") and (
                    words[tail - 1].kind == "COM" or (
                        self.formlike(words[tail - 1].text)
                        and self.hindi[unbroken(words[tail - 1].text)] == 0
                        and similarity(unbroken(words[tail - 1].text), self.entry.natives[0]) >= 0.6)):
                tail -= 1
            while tail < len(words) and words[tail].kind == "COM":
                tail += 1
            if tail < len(words) and words[tail - 1].text.endswith(("ना", "ना,", ",")):
                cut = self.tokens.index(words[tail])
                self.add_gloss(start, cut)
                self.last = None
                return max(end, self.read_forms(cut, []))
        self.add_gloss(start, end)
        return end

    def add_gloss(self, start, end):
        text = tidy(self.render(start, end), self.hindi)
        if re.fullmatch(rf"[{DEV}]+ ?= ?[{DEV}]+", text):
            self.use(start, end, "crossreference")
            self.sense.crossreferences.append("देखो " + re.sub(r" ?= ?", " = ", text))
            self.entry.issues.append("cross-reference-without-its-word")
            self.last = ("see", None)
            return
        self.use(start, end, "gloss")
        if not text:
            return
        if self.last and self.last[0] == "forms" and all(form.label == "स्त्री" for form in self.last[1]):
            # "इस नाम का एक राजा (…)। स्त्री. °री — अहीरिन (…)": the feminine means something else than its noun, and
            # the work that follows is cited for it
            for form in self.last[1]:
                form.gloss.append(text)
            return
        self.last = ("gloss", None)
        if self.enumerating and self.kind(start) == "NUM":
            self.sense.enumeration.append(text)
            return
        if self.sense.gloss and self.before(start).kind == "DAN":
            sense = self.sense
            sense.cuts.append((len(sense.gloss), len(sense.quotes), len(sense.crossreferences),
                               len(sense.references), len(self.entry.forms)))
        self.sense.gloss.append(text)


# What the ending alone says of a form that is printed without a label.
SHAPES = [(label, re.compile(rf"(?:{ending})$")) for label, ending in (
    ("कवकृ", "[ीई]अंत|[ीई](?:अ|य)माण|िज्ज(?:ंत|माण)|इज्ज(?:ंत|माण)"), ("वकृ", "ंत|माण|मीण"), ("हेकृ", "[िेइए]त्तए"),
    ("संकृ", "ऊणं?|उआणं?|[िेइए]त्ता(?:णं)?|[िेइए]त्तु|ेप्पिणु|ेविणु"), ("कृ", "णिज्ज|णीअ|णीय|यव्व|अव्व"))]

FINITE = re.compile(
    r"(?:[इईए]|[ंन]्?ति|ंती|त्थि|ति|दि|दे|[िे]?सि|से|[ािे]मि|म्मि|म्हि|मो|मु|हि|हु|[ेअ]?ह|उ|तु|न्तु|ज्जा?|ज्जा?सि|"
    r"ज्जए|त्था|त्थ|ंसु|िंसु|सु|ही|ीअ|हीअ|स्सं|हिइ|हिंति|ऊण|ऊणं|उं|त्ता|त्ताणं|त्तु|न्त|ंत|माण|िअ|िय|व्व|णिज्ज)$")


def akshara_onset(text):
    """The consonants before the first vowel sign, or the first vowel letter."""
    match = re.match(r"(?:[क-ह]़?्)*[क-ह]़?|[अ-औ]", text)
    return match.group() if match else ""


def first_akshara(text):
    match = re.match(r"(?:[क-ह]़?्)*[क-ह]़?[ािीुूृेैोौ]?|[अ-औ]", text)
    return match.group() if match else text[:1]


def expand(base, element, tags=(), etyma=()):
    """Write out °X. The mark stands for the headword, or for all of it that X does not repeat."""
    base = base.strip("°")
    body = element.strip("°").replace("°", "")
    if body == base and body in ("अंत", "अत्ता", "पमुह"):
        return "°" + body  # कान्त, यात्रा, प्रमुख as last members of other compounds
    if body.startswith(("।", "|")):
        body = "ा" + body[1:]
    if body[:1] in MATRAS:
        if base[-1:] in MATRAS:
            return base[:-1] + body
        if base[-1:] == "अ":
            return base[:-1] + "आ" + body[1:] if body[0] == "ा" else ""
        return base + body if base[-1:] in CONSONANTS else ""
    return base + body


def abbreviated(bases, element, etyma=()):
    """°री after कुमार: an ending that repeats the last consonant of the word it completes."""
    bases = [bases] if isinstance(bases, str) else bases
    return next(filter(None, (complete(base.strip("°"), element, etyma) for base in bases)), "")


def complete(base, element, etyma=()):
    body = element.strip("°").replace("°", "")
    if body.startswith(base):
        return body
    if body.startswith(("।", "|")) or body[:1] in MATRAS:
        return expand(base, element)
    if base[-1:] in ("अ", "ग", "य") and (re.fullmatch(r"[गयक][ािीुू]?", body) or body in ("आ", "ई")):
        # the suffix -ka: °अ, °ग, °य and their feminines
        return base[:-1] + ("ा" if body == "आ" and base[-2:-1] in CONSONANTS else body)
    if body in ("णी", "णि") and re.search(r"[इिउु]$", base):
        return base + body  # stems in -in: कामि, कामिणी
    if body == "ई" or body == "वी" and base.endswith("ु") or \
            body == "सी" and any(re.search("यस्?$", e) for e in etyma):
        return base + body  # लहु, लहुई, लहुवी; पेअ [प्रेयस्], पेअसी
    onset = akshara_onset(body)
    for start in dict.fromkeys([onset, re.sub(r"^([क-ह])्(?=\1)", "", onset)] if onset else []):
        at = base.rfind(start)
        if at > 0 and base[at - 1] != "्" and (
                body.startswith(base[at:])
                or len(re.findall(r"[क-ह](?!्)|[अ-औ]", base[at:])) <= 2 + (start in VOWELS)):
            return base[:at] + body
    return ""


def seen(text):
    """A cross-reference in Sheth's own notation: "देखो अक्कम = आ + क्रम्"."""
    text = re.sub(rf"(?<![{DEV}])(?:{'|'.join(sorted(SEE, key=len, reverse=True))})(?![{DEV}])[.,]?", "देखो", text)
    text = re.sub(rf"(?<![{DEV}])(?:उपर|नीच|निचे)(?= देखो)",
                  lambda match: "ऊपर" if match.group() == "उपर" else "नीचे", text)
    text = re.sub(rf"(?<=[{DEV}]) [—–] (?=[{DEV}])", "-", text)  # DDSA's long dash for a hyphen
    text = re.sub(r"\s*([=+])\s*", r" \1 ", text).strip(" =+")
    # the first sign is always =, and a preverb is joined to its root with +
    first, *rest = re.split(r" ([=+]) ", text)
    signs, words = ["=", *rest[2::2]], rest[1::2]
    for i, before in enumerate(words[:-1], 1):
        if re.fullmatch(PREVERBS, before):
            signs[i] = "+"
    return first + "".join(f" {sign} {word}" for sign, word in zip(signs, words))


def root(text):
    """The equivalent of a verb: every root in it that ends in a consonant has its virama."""
    if "=" in text or text.startswith("दे") or text == "अनुधावन":  # a noun in the book, beside अणुधावण सक
        return text
    return re.sub(r"(?<![क-ह])(?:अव|अप|उप|प्र)(?=,)|(?<=[क-ह])(?= ?(?:,|$))",
                  lambda m: m.group() or "्", text)


# A hyphen at the end of a printed line either divides a word (सम-|झना) or belongs to a compound, which
# Sheth mostly writes with one (निरंश-|अवयव).  Where the other definitions have the word in neither
# way, these prefixes and suffixes show a divided word and these second members a compound.  Of the
# 2,970 such places all were read where the definitions do not have the chosen spelling twice; the
# words of ``DIVIDED`` are one word whatever the rule says.
PREFIXES = set("अ अधि अनु अप अपरि अभि अव उप परि प्रति यथा".split())
ENDINGS = set("पन कार वाला वाले वाली वालों".split())
DIVIDED = set("""
राजगिर शिलावट बाहुबलि तिर्यग्योनि आज्ञानुसार चूलोपनयन चितकबरी चिल्लाकर खोजवाया जामीनदार टपकाया टपकता
विनाशाभिमुख महाहिमवंत शिरोभूषण
""".split())
MEMBERS = set("""
अपर्याप्त अवयव इन्द्रियवाला कथन कर्ता कर्त्ता कलश कला कल्प काय कारक काल किण किल कृत कोटाकोटी कौरव क्रम
क्रियानुष्ठान खण गमन गामिनी गुण गुम ग्रंथ ग्रंथों ग्रहण घुम घुर चड चलनेवाला जंगम जनन जमाई जातीय ज्ञान टाम
तल तैसे त्रोटन दर्शी दुःखादि देवियां देवों देश देशीय द्रव्य द्रह द्वीप धर्मी धारी नक्षत्र नगर नामक नायक
निकर निकाय निर्मित निवासी पक्षी परम्परा परायणा परिणाम परिमित पर्व पर्वत पात्र पितामह पीटकर पुंज पुत्र पुर
पुरी पौत्रादि प्रचुर प्रणीत प्रतिज्ञ प्रधान प्रवेश प्रसिद्ध प्राप्त प्राभृतों प्रियता प्रोक्त फुटे फूटे
बन्धरहित बहुल बिरंगी बोधक भवन मग्न मत मनोरथ मारण मुख मुनि मूल मूलक मेलक यन्त्र यात्रा युक्त योग्य योनि
रचना रचित रत्न रहित राज वंश वंशीय वक्रीकरण वर्जित वर्धकि वल्ली वाचना वाहक विघात विशिष्ट विशेष विहारी
वैक्रियनामक व्यूह व्रत व्रतवाली शक्तियों शाखा शास्त्र शिखा शील शीलता शुश्रूषा शून्य श्रद्धालु श्रेणीय
श्रेष्ठ संदोह संबन्धवाला संबन्धी संस्थान सप्तशती समुद्र सम्बन्धी सम्मत साधक सुश्रुतादि सूचक स्थान स्थापक
हानिवाला
""".split())


def join_break(match, hindi):
    left, right = match.group(1), match.group(2)
    joined, hyphened = hindi[left + right], hindi[left + "-" + right]
    if left + right in DIVIDED:
        return left + right
    if joined or hyphened:
        return left + right if joined >= hyphened else left + "-" + right
    if left in PREFIXES or right in ENDINGS:
        return left + right
    if hindi[left] > 2 and hindi[right] > 2 and len(left) > 1 and len(right) > 1 \
            or without_false_anusvara(right) in MEMBERS:
        return left + "-" + right
    return left + right


def tidy(text, hindi=None):
    """A definition as one line: page-break hyphens resolved, stray edge punctuation removed."""
    if hindi is not None:
        text = re.sub(rf"([{DEV}]+)- ([{DEV}]+)", lambda m: join_break(m, hindi), text)
        text = without_false_anusvara(text)
    text = re.sub(r"\s*-{2,}\s*", " — ", text)  # the long dash of the book
    text = re.sub(rf"(?<![{DEV}])गु°", "गु०", text)  # गु० for गुजराती: a zero, not the ring of a compound
    text = re.sub(r"\s+([,;:।)\]])", r"\1", text)
    text = re.sub(r"([(\[])\s+", r"\1", text)
    text = re.sub(r"\s+-(?=\S)", "-", text)
    text = re.sub(r"['‘’]\s*([^'‘’]*?)\s*['‘’]", r"'\1'", text)
    if text.count("(") != text.count(")"):
        text = re.sub(r"\((?![^()]*\))|(?<!\()(?:(?<=^)|(?<=[^()]))\)(?=[^()]*$)", " ", text) \
            if text.count(")") > text.count("(") else re.sub(r"\((?![^()]*\))", " ", text)
    return re.sub(r"\s+", " ", text).strip(" ,;:।.—–-|")


def quoted(text):
    text = re.sub(rf"([{DEV}]+)- ([{DEV}]+)", r"\1\2", text).replace("\u093c", "")  # no nukta in Prakrit
    if re.fullmatch("'[^']+' = [^']+", text):
        return text  # "'परियाण' = परिदान"
    lect = LECT.search(text)
    lect = f" {lect.group()}" if lect and lect.end() == len(text) else ""  # "'…' (अप)"
    text = text[:len(text) - len(lect)].strip(" '‘’“”\"|")
    text = re.sub(r"\s+([,;:।)])", r"\1", text).strip(" ,;")
    return f"'{text}'{lect}" if text else ""
