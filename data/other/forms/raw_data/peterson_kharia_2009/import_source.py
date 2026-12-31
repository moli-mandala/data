#!/usr/bin/env python3
"""Install Peterson's Kharia-English Lexicon (2009).

The lexicon is copyrighted, so neither the PDF nor its text is kept here.  extract.py reads the
open-access file; this importer turns its lines into entries::

    pdftohtml -xml -i -hidden -f 16 -l 227 lexicon.pdf lexicon
    python3 -I extract.py lexicon.xml lines.jsonl.gz
    python3 import_source.py --lines lines.jsonl.gz --install

A headword list gives one row and its variants.  Phrases printed under a headword are rows of
their own that name it as parent.  "See ..." entries add nothing unless the entry they point to
does not repeat the form.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[4]), str(HERE.parent / "munda_batch_2026")]

from common import finish, optional, row, sha256, split_top_level, squeeze  # noqa: E402

STEM = "20261231-peterson-kharia"
KEY = "PKED"
PDF_SHA256 = "88713cf50516eb7dd26f750cd38b2d880b21c5037ef27af1230d840ac80a1d7f"

# Headwords the PDF does not set in bold.
UNBOLD = re.compile(
    r"(chabroŋ|ɖeɽeŋ, ɖereŋ|=ga, =gaʔ|ha!, hay!|hapkay|i|iskaʈ, isikaʈ|kublab|puthi|raʔ|ɲoʔna|uwaʔ uwiʔ|-sa, -san₃)(?=\s)"
)
# Headword lists that run on in ordinary type.
RUN_ON = {
    "balay chuʔʈay (ACT) / balay chuʔʈe (MID)": "balay chuʔʈay / balay chuʔʈe",
    "ubroŋ, ubhroŋ, ubhroŋa, ubaroŋ": "ubroŋ, ubhroŋ, ubhroŋa, ubaroŋ",
}
HEADLESS = " hamper; a round basket"  # p. 73 prints this definition without its word
SMALL = "₀₁₂₃₄₅₆₇₈₉"
SIGLA = {
    "HJPa": "Pinnow 1965a", "HJPb": "Pinnow 1965b", "HJb": "Pinnow 1965b", "HJP": "Pinnow 1965", "BG": "Biligiri 1965",
    "RR": "Roy and Roy 1937", "FGD": "Floor et al. 1934", "MCG": "McGregor 1997",
}
DONORS = {"S.": "Sadani", "H.": "Hindi", "Skt.": "Sanskrit", "Skt": "Sanskrit", "Eng.": "English", "Port.": "Portuguese"}


# --- entries ---------------------------------------------------------------------------------

def text_of(line: dict) -> str:
    return "".join(text for _, text in line["runs"])


def assemble(lines: list[dict]) -> list[dict]:
    """Join lines into headword entries and the phrases listed under them."""
    entries: list[dict] = []
    current: dict | None = None
    previous: dict | None = None
    for line in lines:
        text = text_of(line)
        solid = [run for run in line["runs"] if run[1].strip()]
        if not solid:
            continue
        bold = solid[0][0].startswith("b")
        if bold and re.fullmatch(r"\*\S{1,2}\*", text.strip()):  # the letter that opens a section
            previous = line
            continue
        table = current is not None and current["headline"].startswith("-nV-") and line["page"] in (142, 143)
        if table and not bold:  # lists of -nV- derivatives; the words have entries of their own
            current["table"] = current.get("table", 0) + 1
            previous = line
            continue
        if line["level"] == 0:
            if bold and not line["runs"][0][1].startswith(" "):
                kind = "head"
            elif bold or text.startswith(" saharal"):
                kind = "phrase"
            else:
                kind = "head" if UNBOLD.match(text) or text.startswith(HEADLESS) else ""
        elif line["level"] == 1 and text.startswith(("ɲoʔna food", "uwaʔ uwiʔ finish")):
            kind = "phrase"
        elif line["level"] == 1 and bold:
            wrapped = all(run[0].startswith("b") for run in previous["runs"] if run[1].strip())
            cut = text_of(previous).rstrip().endswith((",", "-", "saŋgh(a)"))
            kind = "" if wrapped and cut else "phrase"
        else:
            kind = ""
        if kind:
            current = {"kind": kind, "page": line["page"], "runs": [], "headline": text.strip()}
            entries.append(current)
        runs = current["runs"]
        for index, (style, part) in enumerate(line["runs"]):
            if index == 0 and runs and not runs[-1][1].endswith((" ", "-", "/")):
                part = " " + part
            if runs and runs[-1][0] == style:
                runs[-1][1] += part
            else:
                runs.append([style, part])
        previous = line
    return entries


def split_head(entry: dict) -> tuple[str, str]:
    """The leading bold words, and everything after them."""
    runs = entry["runs"]
    whole = "".join(text for _, text in runs)
    if not runs[0][0].startswith("b") and (match := UNBOLD.match(whole)):
        return match.group(1), whole[match.end():]
    if whole.startswith(" saharal"):
        return "saharal", whole[len(" saharal"):]
    if whole.startswith(HEADLESS):
        return "", whole
    for printed, meant in RUN_ON.items():
        if whole.startswith(printed):
            return meant, whole[len(printed):]
    if whole.startswith("phoron Act:"):  # the label and first words are bold as well
        return "phoron", " ACT:" + whole[len("phoron Act:"):]
    head, index = "", 0
    while index < len(runs):
        style, text = runs[index]
        bridge = re.fullmatch(r"[\s,/ˀʔ₀-₉]+|\s*\([mf]\.\)\s*,?\s*", text)
        after = index + 1 < len(runs) and runs[index + 1][0].startswith("b")
        if style.startswith("b") or not text.strip() or (bridge and after):
            head += text
            index += 1
        else:
            break
    rest = "".join(text for _, text in runs[index:])
    number = re.match(r"\s*([₀-₉]+)\s", rest)
    return (head.rstrip() + number.group(1), rest[number.end():]) if number else (head, rest)


# --- headwords -------------------------------------------------------------------------------

# Hyphens left over from an earlier line break, a missing comma, and a list cut at a bracket.
RESPELL = {
    "cairoca-gurdi": "cairocagurdi", "ceroca-gordi": "cerocagordi", "pono-meswar": "ponomeswar",
    "pono-moswar": "ponomoswar", "yoloʔ-siŋ": "yoloʔsiŋ", "hay re! hayri!": "hay re!, hayri!",
    "saŋghro saŋgh(a) roy": "saŋghro, saŋgh(a)roy", "rani raɳi": "rani, raɳi", "a=ye=bar": "a=ye=bar, a=ye=pe", "a=na": "a=na, a=na=bar", "caʈ … paʈ…": "caʈ … paʈ",
}


def slashes(form: str) -> list[str]:
    """``ghol iʔphon/tham`` varies one word, ``joɽay / joɽe`` and longer pairs vary the whole."""
    parts = [part.strip() for part in form.split("/")]
    if len(parts) == 1:
        return [form]
    words = [part.split() for part in parts]
    if all(len(item) == 1 for item in words) or " / " in form and len({len(item) for item in words}) == 1:
        return parts
    before, after = words[0][:-1], words[-1][1:]
    choices = [words[0][-1], *(" ".join(item) for item in words[1:-1]), words[-1][0]]
    return [" ".join([*before, choice, *after]) for choice in choices]


def headwords(head: str) -> tuple[list[dict], list[str]]:
    """The spellings in a headword list, with notes on what was printed around them."""
    notes: list[str] = []
    text = squeeze(head)
    for printed, meant in RESPELL.items():
        text = re.sub(rf"(?<!\S){re.escape(printed)}(?![^\s,;])", meant, text)
    if "[sic!]" in text:
        text = text.replace("[sic!]", "")
        notes.append("printed with “sic!”")
    for pattern, note in (
        (r"^X=aʔ ", "with a genitive"), (r"^\(gen\+\) ", "with a genitive"), (r"\s*\+ neg\b", "with a negated predicate"),
        (r"^Infinitive \+ ", "after an infinitive"), (r"^Root \+ ", "after a verb root"),
    ):
        if re.search(pattern, text, re.I):
            text = re.sub(pattern, "", text, flags=re.I)
            notes.append(note)
    text = text.replace(" + ", " ").replace("...", "…")
    text = re.sub(r",?\s*etc\.$", "", text)
    forms: list[dict] = []
    for piece in split_top_level(text, ",;"):
        doubtful = "(?)" in piece
        piece = piece.replace("(?)", " ")
        gender = ""
        if match := re.search(r"\(([mf])\.\)", piece):
            gender, piece = match.group(1), piece.replace(match.group(0), " ")
        number = "".join(char for char in piece if char in SMALL)
        piece = re.sub(f"[{SMALL}]", "", piece)
        piece = re.sub(r"(?<=[^\W\d])\d$", "", piece.strip())  # ho1, kosor2
        piece = piece.replace("<", "").replace(">", "")
        for choice in slashes(squeeze(piece)):
            for form in optional(choice):
                form = squeeze(re.sub(r"\s*!", "", form)).strip(" .")
                if form and form not in [item["form"] for item in forms]:
                    forms.append({"form": form, "gender": gender, "number": number, "doubtful": doubtful})
    return forms, notes


# --- definitions -----------------------------------------------------------------------------

LABEL = re.compile(
    r"\b(?:(?P<no>[Nn]o|NO)\s+)?(?P<name>DOUB\.? CAUS(?:ATIVE)?|CAUS(?:ATIVE)?|ACT:? ?/ ?MID|ACT|MID)\b"
    r"(?P<doubt>\s*(?:\(\?\)|\?))?\s*(?P<colon>:)?"
)
SOURCE_REF = r"(?:HJPa|HJPb|HJP|BG|RR|R&R|FGD|MCG)"


# Words that open a remark, also where the full stop before them is missing.
NEW_SENTENCE = (
    r"(?:(?:See|The|This|It|Used|Found|Identity|Also|Given|Unknown|Not|Alternative|Before|Types of|No apparent|"
    r"Exact location|Literally|Probably|Perhaps|Said|Appears|Apparently|Derives|Most commonly)\b|Cf\. )"
)


# Words that the text layer or a line break splits after a bracket.
SPLIT = {"gh(o) rom": "gh(o)rom", "g(h) aɽgaɽay": "g(h)aɽgaɽay", "<ʔ> poˀɖ": "<ʔ>poˀɖ", "(w) ay": "(w)ay",
         "s āmā(n)": "sāmā(n)", "(shoe-) lace": "(shoe-)lace", "‘ pack up": "‘pack up"}


def tidy(text: str) -> str:
    """Repair spacing, letterspaced labels and quotation marks of the text layer."""
    text = re.sub(r"\s+", " ", text)
    for printed, meant in SPLIT.items():
        text = text.replace(printed, meant)
    text = text.replace("A C T :", "ACT:").replace("ACTVE", "ACT").replace("ACTIVE:", "ACT:")
    text = re.sub(r"\bconj\. (?=(?:v|pred)\.)", "conj.", text)
    text = text.replace("HPJ", "HJP").replace("HJP,", "HJPa,").replace("::", ":")
    text = re.sub(r"‚([^‚‘’]*)[‘’]", r"‘\1’", text)  # German quotation marks
    text = re.sub(r"(?<=[\s/,(-])’(?=\w[^‘’]*’)", "‘", text)
    text = re.sub(r"(?<=\w)‘(?=s\b)", "’", text)
    text = re.sub(r"\b(?:[A-Za-z] ){4,}[A-Za-z]\b", lambda match: match.group(0).replace(" ", ""), text)
    text = re.sub(r"\s+([,;.)])", r"\1", text)
    text = re.sub(r"\s*\b\d\.\s*[-−](?=[.;\s]|$)", "", text)
    text = re.sub(rf"(?<![.;:,(“‘!?-]) (?={NEW_SENTENCE})", ". ", text.strip())
    return text.strip()


SHORT = (
    ("DOUB\\.? CAUS", "double causative"), ("CAUS", "causative"), ("ACT", "active"), ("MID", "middle"),
    ("GENER", "generic"), ("ITR", "itr"), ("TR", "tr"), ("GEN", "genitive"), ("SG", "singular"), ("DU", "dual"),
    ("PL", "plural"), ("HON", "honorific"), ("EXCL", "exclusive"), ("INCL", "inclusive"), ("IRR", "irrealis"),
    ("REFL", "reflexive"), ("HAB", "habitual"), ("TEMP", "temporal"), ("OBJ", "object"), ("OBL", "oblique"),
    ("DEM", "demonstrative"), ("MEAS\\.", "measure"), ("INF", "infinitive"), ("FOC", "focus"), ("VOC", "vocative"),
    ("CR", "correlative"), ("INST", "instrumental"), ("PURP", "purpose"), ("NEG\\.3P", "negative, third person"),
    ("ECHO(?: echo)?[- ]?WORD", "echo word"), ("ECHO echo-word", "echo word"), ("ECHO", "echo"), ("OF", "of"),
)


def expand(text: str) -> str:
    """Spell out the abbreviations of the lexicon."""
    text = text.replace("R&R", "RR")
    for short, full in SIGLA.items():
        text = re.sub(rf"\b{short}(?=\W|$)", full, text)
    text = re.sub(rf"\[?\b({TEXTS}), ?(\d+:[^\[\]]*)\]?", r"Peterson 2006, vol. 3: \1, \2", text)
    text = re.sub(r"(\b19\d\d[ab]?): ?(?=\d)", r"\1: ", text)
    for short, full in DONORS.items():
        text = re.sub(rf"(?<![\w.]){re.escape(short)}(?!\w)", full, text)
    for short, full in SHORT:
        text = re.sub(rf"\b{short}(?=\W|$)", full, text)
    text = text.replace("CAUSs", "causatives")
    text = re.sub(r"\b\d(?:ST|ND|RD)\b", lambda match: match.group(0).lower(), text)
    return re.sub(r"\b[A-Z]{3,}[a-z]*\b", lambda match: match.group(0).lower(), text)


def infixes(text: str) -> str:
    """a<ˀb>loŋ is written a⟨ˀb⟩loŋ: angle brackets would read as markup."""
    return re.sub(r"<([^<>\s]{1,6})>", r"⟨\1⟩", text)


def cut_out(text: str, pattern: str, collect: list[str]) -> str:
    """Remove every match of a pattern and keep its first group."""
    def take(match: re.Match) -> str:
        collect.append(match.group(1).strip(" .;,"))
        return " "
    return re.sub(pattern, take, text)


ABBREVIATION = re.compile(
    r"(?:\b(?:S|H|Skt|Engl?|Port|Cf|cf|ca|e\.g|i\.e|etc|fig|vs|s\.o|s\.th|lit|fn|ln|n|v|conj\. ?(?:v|pred)|interj|adj|adv|m|f|St|Dr|Mr|Fr|approx|esp|"
    r"resp|sp|p|pp|D|J|Roxb|Linn|Wall|Lamk|Wight|No|\d))\.[’”)]*$"
)


def sentences(text: str) -> list[str]:
    """Split at full stops that end a sentence, not at those of abbreviations."""
    parts, start = [], 0
    for match in re.finditer(r"\.[’”)]*\s+(?=\S)|[?!][’”)]*\s+(?=[A-Z“‘(][^.\s]|[A-Z]\s)", text):
        before = text[start: match.end()].rstrip()
        if before.count("(") > before.count(")") or before.count("‘") > before.count("’") and "’" not in text[match.end():][:1]:
            continue
        if ABBREVIATION.search(before) and not re.fullmatch(r"[\d,]+\.", before):
            closed = re.search(r"\b(?:etc|s\.o|s\.th|n|v|adj|adv)\.\)?$", before)
            if not closed or not text[match.end()].isupper():
                continue
        parts.append(before)
        start = match.end()
    parts.append(text[start:].strip())
    return [part for part in parts if part.strip(" .;")]


def etymology_end(text: str) -> int:
    """Where the donor forms after ``<`` stop; quoted glosses may hold any punctuation."""
    index, quoted, depth = 0, False, 0
    while index < len(text):
        char = text[index]
        if char == "‘":
            quoted = True
        elif char == "’" and not re.match(r"’\w|’ (?:wife|house|son|daughter|brother|sister)\b", text[index:]):
            quoted = False
        elif char == "(":
            depth += 1
        elif char == ")":
            if not depth:
                return index
            depth -= 1
        elif not quoted and not depth:
            rest = text[index:]
            if char == ";" and not re.match(r";\s*(?:(?:S|H|Skt|cf|also)\b|[^\s;:‘(]+ ‘)", rest):
                return index
            if char == "." and not re.search(r"(?:\b(?:S|H|Skt|Engl?|Port|Cf|cf|v|n|adj|adv|pl|m|f|e\.g|i\.e))$", text[:index]):
                return index
            if re.match(r"\s(?:DOUB\.? CAUS|CAUS|ACT|MID|GENER)\b", rest):
                return index
        index += 1
    return index


TEXTS = r"(?:MS|MT|AK|RK|TK|AA|BB)"  # speakers whose stories fill volume III of Peterson 2006
AUTHORS = r"(?:Ḍuŋɖuŋ|Malhotra|Biligiri|Pinnow|Roy|Sāhu|Kullū|Kerkeʈʈā|Blain|Druart)"
CITES = re.compile(rf"\b{SOURCE_REF}\b(?=\W|$)|\b{TEXTS}, ?\d+:\d|\b{AUTHORS}\b[^()]*\d")


def cut_sources(text: str, refs: list[str]) -> str:
    """Move citations out of the gloss: whole brackets first, then those in the running text."""
    kept, start, depth, opened = [], 0, 0, 0
    for index, char in enumerate(text):
        if char in "([":
            if not depth:
                opened = index
            depth += 1
        elif char in ")]" and depth:
            depth -= 1
            if not depth and CITES.search(text[opened: index + 1]):
                kept.append(text[start:opened])
                refs.append(text[opened + 1: index].strip(" .;,"))
                start = index + 1
    text = "".join(kept) + text[start:]
    comment = r"(?:,? (?:who|where|which|although|but|however|probably|apparently|perhaps|citing|quoting|from)\b[^;]*)?"
    place = r"(?:\d+[\d,.:-]*(?:ff?\b\.?)?|(?:fn|n|ln)\.? ?(?:\d+|[a-z]\b)(?::\d+)?|(?:note|story) \d+|[a-z]:\d+)"
    locus = rf"(?:\b{SOURCE_REF}[:,]? ?{place}(?:[,;]? ?{place})*|\b{TEXTS}, ?\d+:\d+\w*)"
    return cut_out(text, rf"(?<!According to )(?:(?:,? \b(?:described|found|given|mentioned|quoted))? \b(?:in|from|according to) )?({locus}(?:[:,]? ?‘[^’]*’(?:, ‘[^’]*’)*)?{comment})(?=[;.,\s]|$)", refs)


def define(body: str) -> dict:
    """Divide a definition into gloss, causatives, donors, cross-references, sources and remarks."""
    text = infixes(tidy(body))
    out: dict = {"see": [], "refs": [], "donors": [], "causatives": [], "remarks": []}
    body_start = re.match(rf"\(?({SOURCE_REF}[^()]*)\)?[.,;]? (?=See (?!also))", text)
    if body_start:
        text = text[body_start.end():]
    if match := re.match(r"See (?!also)(?:under )?([^.!]*)[.!]?\s*(.*)$", text):
        out["target"] = match.group(1)
        out["rest"] = match.group(2) or ""
        return out
    text = cut_out(text, r"\s\((Engl?\.|Port\.)\)", out["donors"])
    text = cut_out(text, r"\(?\b[Ss]ee also ((?:‘[^’]*’|[^.;<()‘’]|\([^()]*\)|\.(?=\s?[a-zʔ])|;(?=\s(?:[^\s;.]*[₀-₉]|[^\s;.]+(?: / [^\s;.]+)?\.?(?: <|$))))+)\)?\.?", out["see"])
    while match := re.search(r"\s*(?<![-−])[-−]?<\s*", text):
        size = etymology_end(text[match.end():])
        donor = text[match.end(): match.end() + size].strip(" .;,")
        before = text[: match.start()].rstrip()
        if hedge := re.search(r"[.;,]\s*\(?(Probably|Perhaps|Possibly|perhaps|probably)$", before):
            before = before[: hedge.start()]
            donor += " ?" if hedge.group(1).lower() != "probably" and "?" not in donor else ""
        out["donors"].append(donor)
        text = before + text[match.end() + size:]
        text = text.replace("()", " ")
    text = cut_sources(text, out["refs"])
    text = cut_out(text, r"(?:^|(?<=[.;] ))See ((?:[^.;()]|\([^()]*\))+)\.?", out["see"])
    out["text"] = squeeze(re.sub(r"\s+([,;.)])", r"\1", text))
    return out


GENERIC = re.compile(r"\(?\b(?:GENER(?:IC)?|HABITUAL)(?:\s+(?:OF|of)\s+(?:ACT|MID|active|middle))?\b\)?")


def pieces(text: str) -> list[str]:
    """Split at semicolons that stand outside brackets and quotation marks."""
    found, start, depth, quoted = [], 0, 0, False
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(depth - 1, 0)
        elif char == "‘":
            quoted = True
        elif char == "’" and not re.match(r"’\w", text[index:]):
            quoted = False
        elif char == ";" and not depth and not quoted:
            found.append(text[start:index])
            start = index + 1
    found.append(text[start:])
    return [item.strip(" ,") for item in found if item.strip(" ,.-−")]


def lexical(item: str) -> tuple[str, bool]:
    """A sense without the remark that a voice has it as its generic form, and whether it had one."""
    if not GENERIC.search(item):
        return item, False
    if re.match(r"(?:[^:;]{1,40}:\s*|(\S+)-\1\s*)?\(?(?:GENER|HABITUAL)", item):
        return "", True
    item = re.sub(r"\((TR|ITR), GENER\)", r"(\1)", item)
    return squeeze(GENERIC.sub(" ", item)).strip(" ,;:-"), False


def divide(text: str) -> tuple[str, list[str]]:
    """The senses of a definition, and the remarks that follow them in sentences of their own."""
    text = re.sub(r"(?<![.;(])[,.]? (?=No apparent|Also written|Exact location|According to)", ". ", text)
    kept: list[str] = []
    remarks: list[str] = []
    numbered = re.search(r"(?:^|\s)1\s?\.\s", text)
    for chunk in re.split(r"(?:^|(?<=\s))[1-9]\s?\.\s+(?=\S)", text) if numbered else [text]:
        parts = sentences(chunk)
        for index, part in enumerate(parts):
            labelled = any(m.group("colon") or m.group("no") for m in LABEL.finditer(part))
            if index == 0 or labelled:
                kept.append(part.rstrip(" ."))
                continue
            if re.fullmatch(r"[A-Z][^.!?()]{1,30}!", part) and parts[index - 1].endswith("!"):  # "Go away! Get! Shoo!"
                kept[-1] += f" {part}"
                continue
            remark, *more = pieces(part)  # a semicolon after a remark leads back to the senses
            if more and not re.match(r"unknown|gives|\(in|sumaŋ", more[0]):
                remarks.append(remark)
                kept += [item.rstrip(" .") if not item.endswith("etc.") else item for item in more]
            else:
                remarks.append(part)
    return "; ".join(kept), remarks


def senses(text: str) -> dict:
    """Divide the labelled part of a definition by voice; causative forms are set apart."""
    labels = [m for m in LABEL.finditer(text) if m.group("colon") or m.group("no")]
    marks = [(None, 0, labels[0].start() if labels else len(text))]
    for index, match in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(text)
        marks.append((match, match.end(), end))
    out: dict = {"active": [], "middle": [], "": [], "causative": [], "double causative": [], "remarks": []}
    for match, start, end in marks:
        chunk = text[start:end]
        label = "" if match is None else re.sub(r"[:\s]", "", match.group("name"))
        voice = {"ACT": "active", "MID": "middle"}.get(label, "")
        lacking = re.match(r"\s*(?:[-−]\s*(?:;|$)|none\b)", chunk)  # "CAUS:-; very" leads back to the senses
        if voice and re.match(r"\s*[-−]", chunk):
            voice = ""
        for index, item in enumerate(pieces(re.sub(r"^\s*none\b", "", chunk) if lacking else chunk)):
            item = item.strip(" .")
            if "CAUS" in label and not lacking:
                kind = "double causative" if label.startswith("DOUB") else "causative"
                if match.group("no") and index == 0 and re.match(r"/|(?:formations?|forms?)?(?:\s?of \S+)?$|given$", item):
                    continue
                if not match.group("no") and (index == 0 or "⟨" in item or re.match(r"o[ˀʔ]?b?h?-", item)):
                    if re.search(r"[a-zʔ]", item) and not item.startswith("same"):
                        out[kind].append(item)
                    continue
            item, generic = lexical(item)
            if generic:
                voice = ""
            if re.fullmatch(r"\(?\?+\)?|[^\s:]+:\s*[-−]?|\*?(\S+)-\1|same form as simple(?: causative| CAUS)?", item):
                continue
            item = re.sub(r"\s*\(?(?:possible, )?CAUS preferred\)?", "", item).strip()
            item = re.sub(r"^\?\?\s*", "", item)  # doubt about the voice, not about the meaning
            if re.match(r"No apparent|Probably|No\b.*difference|Speakers|However|Most commonly|Combining form me-", item):
                out["remarks"].append(item)
            elif item:
                out[voice].append(item)
    return out


STEM_LABEL = re.compile(r"^\(?([^\s:‘()]+(?:\([^)]*\)[^\s:‘()]*)?(?: ?[/,] ?[^\s:]+)?)\)?\s?:\s+(?=\S)")


def wording(items: list[str], several: bool) -> str:
    """Senses joined by semicolons; a stem named before a sense goes in brackets."""
    result = []
    for item in items:
        if match := STEM_LABEL.match(item):
            stem = match.group(1)
            if stem in ("e.g", "Mid", "Act"):
                pass
            elif several:
                item = f"({stem}) {item[match.end():]}"
            else:
                item = item[match.end():]
        result.append(item)
    return "; ".join(result)


OPENERS = (
    r"(?:Alternative|Combining|Form|Found|From|Instrumental|Marker|Meaning|Name|Now|Participial|PASSive|Telicity|Used|"
    r"Variant|Vocative|Attributivizer)\b(?! \()"
)


HOMONYM = re.compile(r"[₀-₉]+(?:,[₀-₉]+)*")  # the lexicon numbers homonyms; Jambu does not


def balance(text: str) -> str:
    """Drop quotation marks whose partner is missing from the text layer; keep apostrophes."""
    opened: list[int] = []
    stray: list[int] = []
    for index, char in enumerate(text):
        if char == "‘":
            opened.append(index)
        elif char == "’" and not re.match(r"’\w", text[index:]):
            if opened:
                opened.pop()
            elif text[index - 1: index] != "s":
                stray.append(index)
    return "".join(char for index, char in enumerate(text) if index not in opened + stray)


def mend(text: str) -> str:
    """A note or donor statement with the brackets and quotation marks closed that the lexicon leaves open."""
    text = re.sub(r":’(?=\w)", ": ‘", re.sub(r",- (?=\w)", ", -", text)).strip(" ,:;")
    kept, opened = [], []
    for index, char in enumerate(text):
        if char in "(‘":
            opened.append(char)
        elif char == ")":
            if "(" not in opened:
                continue
            opened.remove("(")
        elif char == "’" and "‘" in opened and not re.match(r"’\w", text[index:]):
            while opened.pop() == "(":  # "‘year (of a calendar; era’"
                kept.append(")")
        kept.append(char)
    return "".join(kept) + "".join(")" if char == "(" else "’" for char in reversed(opened))


def plain(text: str) -> str:
    """A gloss without the lexicon's shorthand."""
    text = expand(text)
    text = re.sub(r"\s*\(see there\)|, see there\b", "", re.sub(r"\bconj\. ?(?:v|pred)\.\s*", "", text))
    text = re.sub(r"\bs\.o\.(?=[’'])", "someone", text)
    text = re.sub(r"\bs\.o\.?(?=\W|$)", "someone", text)
    text = re.sub(r"\bs\.th\.?(?=\W|$)", "something", text)
    text = text.replace("(tr)", "(tr.)").replace("(itr)", "(itr.)")
    if text.count("(") > text.count(")"):
        text += ")"
    if text.count(")") > text.count("("):
        text = text[::-1].replace(")", "", 1)[::-1]
    text = re.sub(r"„([^„“”]*)[“”]", r"“\1”", text).replace("(my translation)", "(Peterson’s translation)")
    text = squeeze(balance(HOMONYM.sub("", text))).strip(" ,;")
    text = re.sub(r"^interj\. (?=\w)", "", text)
    text = re.sub(r", see$", "", text)  # its target is a citation, which is a note
    if match := re.match(OPENERS, text):
        text = match.group(0).lower() + text[match.end():]
    if re.fullmatch(r"‘[^‘’]*(?:’\w[^‘’]*)*’(?:[,;] ‘[^‘’]*(?:’\w[^‘’]*)*’)*", text):
        text = re.sub(r"‘|’(?!\w)", "", text)
    return text


def dotted(text: str) -> str:
    """Give abbreviations their full stop back after the splitting."""
    text = re.sub(r"\betc(?=$|[;)])", "etc.", text)
    return re.sub(r"\((tr|itr|pl|sg)\)", r"(\1.)", text)


def meaning(text: str) -> tuple[str, dict, list[str]]:
    kept, remarks = divide(text)
    parts = senses(kept)
    stems = {m.group(1) for voice in ("active", "middle", "") for item in parts[voice] if (m := STEM_LABEL.match(item))}
    voices = [voice for voice in ("active", "middle") if parts[voice]]
    fields = []
    # The other senses come first where two voices are told apart, so that they do not read as middle.
    for voice in ("", "active", "middle") if len(voices) > 1 else ("active", "middle", ""):
        if words := wording(parts[voice], len(stems) > 1):
            fields.append(f"{voice}: {words}" if voice and len(voices) > 1 else words)
    return plain("; ".join(fields)), parts, parts["remarks"] + remarks


# --- rows ------------------------------------------------------------------------------------

# Middle stems printed without a meaning beside the active stem that has it.
STEMS = {(38, "cuʈki"), (104, "komte"), (111, "kuɽmuɽe")}
NAME = re.compile(
    r"\bname of (?!.*\b(?:tree|fruit|flower|bird|plant|grass|fish|vegetable|burial|sacrifice|ceremony|procession|dance|game)\b)|"
    r"\b(?:man|woman|girl|boy|person)’s name\b|\bpersonal name\b|\bplace[- ]name\b|"
    r"\b(?:city|town|village|district|state|river|mountain|country) (?:in|of|near) (?:[a-z]+ ){0,2}[A-Z]|"
    r"^(?:[A-Z][\wõãɳṣāʈ-]+ )+(?:Mountain|River|Field|Village|Forest|Pass|Sea|Fort|Quarter)\b|^one of the original nine|, one of the original nine"
)
# Glosses of capitalized words that are still not names.
COMMON_NOUN = re.compile(
    r"\b(?:Aryan|Brahman|Lent|Easter|Christmas|\w+day|Earth|Israeli|German|Catholic|Catholicism|Christian|Miss|Muslim|Hell|"
    r"Heaven|Pharisee|Rabbi|Son|Lord|Mrs|Mr|Jew|Good|Great|Go|Come|No|Oh|Ah|Alas|Well|Spirit|Emergency|Attributivizer)\b"
)
CLASS = (
    (r"\(n\.?\)", "noun"), (r"\(v\.\)", "verb"), (r"\(adj\.", "adj"), (r"\(adv\.|, adv\.\)", "adv"),
    (r"\(interjection\)|^interj\.", "interj"), (r"\(conjunction\)", "conj"), (r"\bpostposi?tion\b", "postp"),
    (r"onomatopo", "onomatopoeia"), (r"\becho[- ]word\b", "echo"), (r"^\d[\d,]*(?:\b|$)", "num"),
    (r"\bmasdar of\b", "nominalizer"), (r"\bfocus (?:marker|particle)|focal particle", "part"),
)


def slim(text: str) -> str:
    return re.sub(rf"[{SMALL}\s=!?.’‘-]|\(.*?\)", "", text).replace("ˀ", "ʔ")


def bare(text: str) -> str:
    """A spelling without nasalization and length marks, for finding what a reference points to."""
    text = slim(re.sub(r"\((\w+)\)", r"\1", text))
    return "".join(char for char in unicodedata.normalize("NFD", text) if not unicodedata.combining(char))


def remark_notes(remarks: list[str], common: set[str]) -> list[str]:
    """Short remarks on use; discussion stays in the lexicon."""
    notes: list[str] = []
    for remark in remarks:
        text = expand(remark).strip(" .;")
        if re.match(r"No (?:apparent|clear)|no apparent|(?:Found|Used|Described|From|Occurs)(?: in(?: the following forms:?)?)?$",
                    text) or len(text) < 4:
            continue
        text = re.sub(r"^Cf\.", "cf.", text)
        text = re.sub(r"\bI (consulted|questioned|asked|worked)", r"Peterson \1", text)
        if re.match(r"[‘““(\[].*[’”)]$", text) and not re.search(r"\d", text):  # translation of an example
            continue
        if len(text) > 160 or re.search(r"\b(?:I|my|me)\b", text):
            break
        first = re.match(r"[A-Z][a-z]*(?=[ ,:])", text)
        if first and first.group(0).lower() in common:
            text = first.group(0).lower() + text[first.end():]
        notes.append(balance(text))
        if len(notes) == 2:
            break
    return [note.replace(";", ",") for note in notes]


def donor_text(donor: str) -> tuple[str, bool]:
    """The donor statement in words; ``<`` means 'probably borrowed, closest known form'."""
    text = expand(infixes(donor)).strip()
    text = re.sub(r"^Bible$", "the Bible", text)
    text = re.sub(r"\s*<\s*", " from ", balance(HOMONYM.sub("", text))).replace("( from", "(from")
    foreign = re.match(r"(?:Sadani|Hindi|Sanskrit|English|Portuguese|Oriya|Maithili|Sadni|Indo-Aryan|Engl|Eng|S|Skt)\b", text)
    if not foreign:
        return f"From {text}", False
    text = re.sub(r"^S$|^Sadni\b", "Sadani", text)
    text = re.sub(r"^Engl?$|^Engl?\b", "English", text)
    text = re.sub(r"^Skt\b", "Sanskrit", text)
    doubtful = "?" in text.replace("?’", "’")  # ‘when?’ glosses a question word
    text = re.sub(r"\s*(?:\(\?\)|\?)$|(?<=’)\?(?=;)", "", text) if doubtful else text
    lead = "Perhaps" if doubtful else "Probably"
    if " " not in text or re.fullmatch(r"\w+ ‘[^’]*’", text):
        return f"{lead} from {text}", not doubtful
    return f"{lead} borrowed; compare {text}", not doubtful


def build(lines: list[dict], repairs: dict[tuple[int, str], str]) -> tuple[list[list[str]], list[dict]]:
    rows: list[list[str]] = []
    audit: list[dict] = []
    counters: dict[int, int] = defaultdict(int)
    where: dict[str, list[tuple[str, str]]] = defaultdict(list)  # spelling -> (key, homonym number)
    pending: list[tuple[dict, list[dict], str]] = []
    parent = ""
    used: set[tuple[int, str]] = set()
    entries = assemble(lines)
    words = Counter(word for entry in entries for word in re.findall(r"(?<=[a-z,] )[a-z]+", split_head(entry)[1]))
    common = {word for word, count in words.items() if count > 1}
    for entry in entries:
        page = entry["page"]
        counters[page] += 1
        key = f"peterson2009-kharia:p{page:03d}.{counters[page]:02d}"
        head, body = split_head(entry)
        printed = squeeze(head)
        forms, notes = headwords(head)
        if (page, printed) in repairs and (page, printed) not in used:  # the first entry of that name
            body = repairs[page, printed]
            used.add((page, printed))
        item = {
            "id": key.split(":")[1], "raw": printed, "keys": [],
            "definition_sha256": hashlib.sha256(tidy(body).encode()).hexdigest()[:16],
            "_text": f"{printed} | {tidy(body)}",  # for the 20-row sample only
        }
        audit.append(item)
        if entry["kind"] == "head":
            parent = ""
        if not forms:
            item["status"] = "excluded: no headword printed"
            continue
        parsed = define(body)
        if "target" in parsed:
            item["status"] = "cross-reference"
            item["target"] = parsed["target"]
            pending.append((item, forms, key))
            continue
        gloss, parts, remarks = meaning(parsed["text"])
        gloss = re.sub(r"^(?:\?|\(\?\)) (.+)$", r"\1 (?)", dotted(gloss))
        source = f"{KEY}[p. {page}]"
        if not gloss:
            if (page, printed) in STEMS:
                item["status"] = "ingested"
                main = rows[-1][11] or rows[-1][10]
                gloss = next(line[3] for line in rows if line[10] == main)
                rows.append(row("kh", forms[0]["form"], gloss, source, key, variant_of=main, notes="stem of the middle voice"))
                item["keys"].append(key)
            else:
                item["status"] = "excluded: no meaning given"
            continue
        item["status"] = "ingested"
        for kind in ("causative", "double causative"):
            if parts[kind]:
                notes.append(f"{kind} " + ", ".join(expand(text) for text in parts[kind]).replace(";", ","))
        notes += [re.sub(r"\bI (?=consulted|questioned)", "Peterson ", expand(ref)).replace(";", " /") for ref in parsed["refs"] if ref]
        notes += remark_notes(remarks, common)
        if parsed["see"]:
            notes.append("see also " + ", ".join(expand(text) for text in parsed["see"]).replace(";", ","))
        notes = [re.sub(r"\bI (?=consulted|questioned)", "Peterson ", note) for note in dict.fromkeys(map(mend, notes))]
        etymology = [(mend(text), loan) for text, loan in map(donor_text, filter(None, parsed["donors"]))]
        tags = ["loanword"] if any(loan for _, loan in etymology) else []
        for pattern, tag in CLASS:
            if re.search(pattern, gloss):
                tags.append(tag)
        first_sense = pieces(gloss)[0]
        named = re.fullmatch(r"(?:[A-Z][\wõãɳṣā-]+)(?: (?:(?:of|the|and) )?[A-Z][\w-]+)*", gloss) and not COMMON_NOUN.search(gloss)
        if NAME.search(first_sense) or named:
            tags.append("proper-noun")
        if re.search(r"meaning (?:un(?:clear|known))|exact meaning unknown|\(\?\)(?:[,;]|$)|\(uncertain\)", gloss):
            tags.append("uncertain")
        if "!" in printed and "interj" not in tags:
            tags.append("interj")
        if re.search(r"\bconj\. ?(?:v|pred)\.", parsed["text"]):
            tags.append("conjunct-verb")
            *_, verb = forms[-1]["form"].split(" ")
            for form in forms[:-1]:  # "sandeh, sandhe karay": the verb belongs to both spellings
                if " " not in form["form"] and verb != forms[-1]["form"]:
                    form["form"] += f" {verb}"
        for index, form in enumerate(forms):
            text = form["form"]
            own = list(tags)
            if re.match(r"-\S+-$", text):
                own.append("infix")
            elif text.startswith("="):
                own.append("clitic")
            elif text.startswith("-"):
                own.append("suffix")
            elif text.endswith("-"):
                own.append("prefix")
            elif text.endswith("="):
                own.append("clitic")
            if " " in text.replace(" …", ""):
                own.append("multiword-expression")
            if form["gender"]:
                own.append(form["gender"])
            if form["doubtful"]:
                own.append("uncertain")
            row_key = key if index == 0 else f"{key}:v{index}"
            rows.append(row(
                "kh", text, gloss, source, row_key,
                notes=dotted(HOMONYM.sub("", "; ".join(notes))) if index == 0 else "",
                etymology=dotted("; ".join(text for text, _ in etymology)) if index == 0 else "",
                variant_of=key if index else "",
                parents=[parent] if entry["kind"] == "phrase" and parent and not index else [],
                tags=own,
            ))
            item["keys"].append(row_key)
            where[slim(text)].append((key, form["number"]))
        if entry["kind"] == "head":
            parent = key
    if missing := set(repairs) - used:
        raise ValueError(f"repairs that match no entry: {sorted(missing)}")
    resolve(rows, audit, pending, where)
    explain(rows)
    return rows, audit


def explain(rows: list[list[str]]) -> None:
    """Glosses such as "masdar of ol" also get the meaning of the word they refer to."""
    seen: dict[str, list[str]] = defaultdict(list)
    for line in rows:
        gloss = line[3]
        if match := re.match(r"((?:masdar|(?:past )?participle|infinitive) of ([^\s;,()]+))(?=;|$)", gloss):
            if len(meanings := seen[slim(match.group(2))]) == 1:
                line[3] = f"{match.group(1)} ‘{meanings[0]}’{gloss[match.end():]}"
        elif not line[11] and not re.match(r"[-=]|.*[-=]$", line[2]):
            labelled = re.search(r"\b(?:active|middle): ([^;]+)", gloss)
            sense = labelled.group(1) if labelled else pieces(gloss)[0]
            while sense != (sense := re.sub(r"\s*\([^()]*\)|[‘’]", "", sense)):
                pass
            seen[slim(line[2])].append(squeeze(sense))


def resolve(rows, audit, pending, where) -> None:
    """Check that each ``See ...`` entry is spelled out where it points; add the spelling if not."""
    by_key = {line[10]: line for line in rows}
    spelled: dict[str, set[str]] = defaultdict(set)
    children: dict[str, str] = {}
    for line in rows:
        spelled[line[11] or line[10]].add(slim(line[2]))
        if line[13]:
            children[line[10]] = line[13]
    for child, mother in children.items():
        spelled[mother] |= spelled[child]
    extra: dict[str, int] = defaultdict(int)
    for item, forms, key in pending:
        pointed = re.sub(r"‘[^’]*’", "", item["target"]).replace("guɖ₁", "guˀɖ₁")
        names = [name for part in re.split(r"[,/;]| under | and ", pointed) if (name := part.strip())]
        targets = []
        for name in names:
            number = "".join(char for char in name if char in SMALL)
            found = where.get(slim(name)) or [hit for form, hits in where.items() if bare(form) == bare(name) for hit in hits]
            exact = [found_key for found_key, found_number in found if not number or found_number == number]
            targets += exact or [found_key for found_key, _ in found]
        if not targets:
            if not all(slim(form["form"]) in where for form in forms):
                item["status"] = "cross-reference: target not found"
            continue
        absent = [form for form in forms if not any(slim(form["form"]) in spelled[target] for target in targets)]
        if not absent:
            continue
        target = targets[0]
        target = by_key[target][11] or target
        item["status"] = "ingested"
        for form in absent:
            extra[key] += 1
            row_key = key if extra[key] == 1 else f"{key}:v{extra[key] - 1}"
            tags = [tag for tag in by_key[target][14].split() if tag not in ("m", "f", "multiword-expression")]
            if " " in form["form"]:
                tags.append("multiword-expression")
            rows.append(row("kh", form["form"], by_key[target][3], f"{KEY}[p. {int(item['id'][1:4])}]", row_key,
                            variant_of=target, tags=tags))
            item["keys"].append(row_key)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lines", type=Path, default=HERE / "lines.jsonl.gz", help="output of extract.py")
    parser.add_argument("--install", action="store_true", help="write the source CSV, audit, manifest and sample")
    options = parser.parse_args()
    with gzip.open(options.lines, "rt", encoding="utf-8") as stream:
        lines = [json.loads(line) for line in stream]
    repairs = {}
    for line in (HERE / "repairs.tsv").read_text(encoding="utf-8").splitlines()[1:]:
        page, printed, definition = line.split("\t")
        repairs[int(page), printed] = definition
    rows, audit = build(lines, repairs)
    summary = finish(STEM, HERE, "peterson-kharia", rows, audit, seed=2009, install=options.install, inputs={
        "lexicon.pdf (escholarship.org/uc/item/4566c4bw, not kept here)": PDF_SHA256,
        "lines.jsonl.gz (extract.py, not kept here)": sha256(options.lines),
        "repairs.tsv": sha256(HERE / "repairs.tsv"),
    })
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
