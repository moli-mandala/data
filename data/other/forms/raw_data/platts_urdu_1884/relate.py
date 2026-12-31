"""Read the brackets after a headword that derive it from another word of the dictionary.

"(caus. of X, q.v.)", "(rel. n. fr. X)", "[X, q.v.+Y = S. …]", "[X(nā)+Y = Prk. …]".  ``relations(bracket)``
returns what is said and which words are named; the words are looked up in ``entries.py``.  Brackets that
give a form of another language ("[S. …]", "[Prk. …]", "(inf. n. of <Arabic root>)") name no headword.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from parse import plain
from refer import NEXT, TARGET, spellings

WORD = r"(?:\{[pd]:[^{}]*\}[,;]?\s?)?\{i:[^{}]*\}"
PLACE = r"(?:the\s+)?(?:next|above|preceding|foregoing)\b"
OF = r"(?:of|fr\.?|from)\s+(?:the\s+(?=next|above|prec|foreg))?(?:the\s(?:trans|intrans|causal|caus)\.?\s|(?:the\s)?v\.\s?[nt]\.\s)?"
PART = r"(?:(?:act|pass|perf|imperf|pres|past|indef|fut)\.\s?){1,2}(?:conj\.\s?)?part\.\s?(?:(?:act|pass)\.\s?)?"

RELATIONS = [
    ("causative", ["caus"], rf"(?:doub(?:le)?\.?\s)?caus\.\s?{OF}"),
    ("feminine", ["f"], rf"fem\.\s?{OF}"),
    ("diminutive", ["diminutive"], rf"dim(?:in)?\.\s?{OF}"),
    ("plural", ["pl"], rf"(?:orig\.\s)?pl(?:ur)?\.\s?{OF}"),
    ("dual", ["du"], rf"dual\.?\s?{OF}"),
    ("participle", [], rf"{PART}{OF}"),
    ("verbal noun", [], rf"(?:v\.\s?n\.|inf\.\s?n\.|verb\.?\s?n\.)\s?{OF}"),
    ("abstract noun", [], rf"abstr?\.\s?(?:s(?:ubst)?|n)\.\s?{OF}"),
    ("adjective", [], rf"(?:rel|poss)\.\s?(?:n|adj)\.\s?{OF}"),
    ("noun", [], rf"(?:intens\.\s?n|n\.\s?of\s(?:un|unity|ag|agency|agent|place|time|instr|intens)|subst|coll\.\s?n|frequent|intens)\.?\s?{OF}"),
    ("comparison", [], rf"(?:compar|superl)\.\s?{OF}"),
    ("accusative", [], rf"(?:the\s)?acc\.\s?{OF}"),
    ("contraction", [], rf"(?:contrac?|contr|abbrev)\w*\.?\s?(?:of|fr\.|from|for)\s+"),
    ("corruption", [], rf"(?:in)?corr(?:up\w*)?\.?\s?(?:of|fr\.|from|for)\s+"),
    ("same", [], r"(?:i\.\s?q\.|=|for|another form of|(?:old |orig\. |prop\. |poet\. |dialec\. )?form of|var\.? of|variety of)\s*"),
    ("derived", [], r"(?:formed\s|der(?:ived)?\.?\s)?(?:fr\.?|from)\s+(?:the\s(?:trans|intrans|causal)\.?\s)?"),
]
RELATIONS = [(name, tags, re.compile(pattern)) for name, tags, pattern in RELATIONS]
# "(for A. سيالة saiyālat, fem. of saiyāl, q.v.)": the Arabic form first, then what it comes from
ARABIC = re.compile(rf"(?:for|orig\.)\s(?:the\s)?A\.\s(?:\{{p:[^{{}}]*\}},?\s?)?(?:\{{i:[^{{}}]*\}})?,?;?\s*")
PIECE = re.compile(
    r"(?P<word>(?:\{[pd]:[^{}]*\}\s?)?\{i:[^{}]*\})(?P<inf>\s?\(-?\{i:-?n[āa]\}\)|\s?\(-?\{i:-?(?:t?an|dan|tan|īdan)\}\))?"
    r"(?P<seen>,?\s?\(?q\.\s?v\.\)?,?)?(?:\s?['‘][^'’]*['’],?)?"
)
END = re.compile(r"\s*(?:,?\s*\(?qq?\.\s?(?:q\.\s?)?v\.\)?|[;,)\]]|=|$|:|—|\+|\(|and\s=|['‘])")


@dataclass
class Word:
    """A word named in a bracket."""
    roman: str
    deva: str = ""
    arab: str = ""
    seen: bool = False                                 # followed by q.v.
    verb: bool = False                                 # "de(nā)"
    quoted: str = ""                                   # "ghun, 'weevil,' q.v."
    letter: str = ""                                   # "(rel. n. fr. A. saudā)"


@dataclass
class Relation:
    kind: str
    words: list[Word]
    tags: list[str] = field(default_factory=list)
    quoted: str = ""                                   # every translation in the bracket


def inside(bracket: str) -> str:
    text = bracket.strip()
    return (text[1:-1] if text[-1:] in ")]" else text[1:]).strip(" .,;")


QUOTED = re.compile(r"\s*,?\s*['‘]([^'’]+)['’]")
SEEN = re.compile(r"\s*,?\s*(?:['‘][^'’]*['’],?\s*)?\(?q\.\s?v")


def quotations(text: str) -> str:
    return "; ".join(re.findall(r"(?<!\w)['‘]([^'’]+)['’]", plain(text)))


def read_sum(text: str) -> Relation | None:
    """ "{i:X}, q.v.+{i:Y} = S. …": the words that are added up, without endings."""
    left, sign, right = re.match(r"(.*?)\s*(=|;|—|:(?=\s)|$)\s*(.*)", text, re.S).groups()
    pieces = re.split(r"\s*\+\s*", left)
    if len(pieces) < 2:
        return None
    both = bool(re.search(r"qq\.\s?(?:q\.\s?)?v", left))
    left = re.sub(r",?\s*\(?qq\.\s?(?:q\.\s?)?v\.?\)?", "", left)
    pieces = re.split(r"\s*\+\s*", left)
    out = []
    for i, piece in enumerate(pieces):
        match = PIECE.fullmatch(re.sub(r"(?<!v)\.$", "", piece.strip(" ,")))
        if not match:
            continue
        roman, deva, arab = spellings(match.group("word"))
        verb = bool(match.group("inf"))
        if verb:
            roman += re.sub(r"[^\w]|i:", "", match.group("inf"))
        seen = both and len(roman) > 1 or bool(match.group("seen"))
        last = i == len(pieces) - 1 and sign == "="         # "+ {i:āʼī} = Prk. …": an ending and its source
        if "˚" in roman or not seen and (last or len(roman) < 2 or i > 0):
            continue
        found = QUOTED.search(piece)
        out.append(Word(roman, deva, arab, seen, verb, found.group(1) if found else ""))
    return Relation("sum", out, quoted=quotations(text)) if out else None


def word(text: str, target: re.Match) -> Word:
    quoted = QUOTED.match(text, target.end())
    letter = re.match(r"(H|S|P|A|T)\b", target.group())
    return Word(*spellings(target.group("word")), seen=bool(SEEN.match(text, target.end())), quoted=quoted.group(1) if quoted else "",
                letter=letter.group(1) if letter else "")


def relations(bracket: str, word_class: str = "") -> Relation | None:
    """The word or words from which a bracket derives the headword, if they are given in roman."""
    text = inside(bracket)
    start = ARABIC.match(text)
    if start and start.end() < len(text):
        text = text[start.end():]
    text = re.sub(r"^(?:a\s|an\s|the\s)", "", text)
    for name, tags, pattern in RELATIONS:
        match = pattern.match(text)
        if not match or not TARGET.match(text, match.end()):
            continue
        target = TARGET.match(text, match.end())
        if re.match(r"(?:S|Prk|Zend|Pehl)\.", text[match.end():]):
            return None
        if text[target.end():].lstrip().startswith("+"):
            total = read_sum(text[match.end():])
            return total
        if not END.match(text, target.end()):
            return None
        return Relation(name, [word(text, target)], tags, quotations(text))
    if re.match(r"of\s", text):                        # "pl. (of X)": the class stands before the bracket
        target = TARGET.match(text, 3)
        label = word_class.lower()
        for name, tags, pattern in ((k, t, p) for k, t, p in (
                ("plural", ["pl"], r"\bpl"), ("feminine", ["f"], r"\bfem"), ("diminutive", ["diminutive"], r"\bdim"),
                ("causative", ["caus"], r"\bcaus"), ("participle", [], r"\bpart"), ("comparison", [], r"\b(?:compar|superl)"),
                ("noun", [], r"\b(?:n|inf|act|pass|perf|imperf|adj|adv)\b"))):
            if target and re.search(pattern, label) and END.match(text, target.end()):
                return Relation(name, [word(text, target)], tags, quotations(text))
        return None
    if re.match(rf"{PIECE.pattern}\s*\+", text):
        return read_sum(text)
    return None
