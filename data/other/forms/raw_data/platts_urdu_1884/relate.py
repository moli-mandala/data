"""Read the brackets after a headword that derive it from another word of the dictionary.

"(caus. of X, q.v.)", "(rel. n. fr. X)", "[X, q.v.+Y = S. …]", "[X(nā)+Y = Prk. …]", "[X˚, rt. of Xnā+Y = …]",
"[˚pan = Prk. …]".  ``relations(bracket)`` returns what is said and which words are named; the words are looked
up in ``entries.py``.  Brackets that give a form of another language ("[S. …]", "[Prk. …]", "(inf. n. of <Arabic
root>)") name no headword, and what Platts only thinks probable ("prob. fr. X") is not read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from parse import plain
from refer import NEXT, PREVIOUS, TARGET, spellings

WORD = r"(?:\{[pd]:[^{}]*\}[,;]?\s?)?\{i:[^{}]*\}"
PLACE = r"(?:the\s+)?(?:next|above|preceding|foregoing)\b"
OF = r"(?:of|fr\.?|from)\s+(?:the\s+(?=next|above|prec|foreg))?(?:the\s(?:trans|intrans|causal|caus)\.?\s|(?:the\s)?v\.\s?[nt]\.\s)?"
PART = r"(?:(?:redupl|comp|inflec)\.\s|by\sredupl\.\sof\sthe\s)?(?:(?:act|pass|perf|imperf|pres|past|indef|fut)\.?\s?){0,2}(?:conj\.\s?)?part[.,]?\s?(?:(?:act|pass|perf|n)\.\s?)?"

RELATIONS = [
    ("causative", ["caus"], rf"(?:doub(?:le)?\.?\s)?caus(?:al|at)?\.?\s?{OF}"),
    ("feminine", ["f"], rf"(?:contrac\.\s)?f(?:em)?[.,]\s?{OF}"),
    ("diminutive", ["diminutive"], rf"dim(?:in)?\.?\s?{OF}"),
    ("plural", ["pl"], rf"(?:(?:orig|irr|irreg|obl|Ar|prop|format)\.\s|quasi-|barbarous\s)*pl(?:ur)?\.(?:,\s?[^{{}},]*,)?\s?(?:of\smult\.\s)?{OF}"),
    ("dual", ["du"], rf"(?:(?:nom|obl|obliq|m|Ar)\.\s(?:and\s)?)*dual\.?\s?{OF}"),
    ("participle", [], rf"{PART}{OF}"),
    ("imperative", [], rf"(?:2nd\spers\.\s(?:pl|sing)\.\s)?imperat\.\s(?:&\sv\.\s?n\.\s)?{OF}"),
    ("verbal noun", [], rf"(?:v\.\s?n[.,]|inf\.\s?n\.|verb\.?\s?n\.)\s?{OF}"),
    ("root", [], rf"(?:contrac\.\s)?(?:rts?|root|base)\.?\s?{OF}"),
    ("abstract noun", [], rf"abstr?\.\s?(?:s(?:ubst)?|n)\.\s?{OF}"),
    ("adjective", [], rf"(?:rel|poss)\.\s?(?:noun|n\.|adj\.)\s?{OF}"),
    ("noun", [], rf"(?:intens\.\s?n|n\.\s?of\s(?:un|unity|ag|agency|agent|place|time|instr|intens)|subst|coll\.\s?n|frequent|intens)\.?\s?{OF}"),
    ("comparison", [], rf"(?:comp(?:ar)?\.?(?:\s?(?:&|and)\s?superl?\.?)?|superl?\.)\s?{OF}"),
    ("case", [], rf"(?:the\s)?(?:Ar\.\s)?(?:acc|gen|loc|abl|inst)\.\s?(?:(?:sing|case|pl)\.?\s)?{OF}"),
    ("reduplication", [], rf"(?:by\s)?redupl\.\s?{OF}"),
    ("denominative", [], rf"denom\.\s?{OF}"),
    ("contraction", [], rf"(?:contrac?|contr|abbrev)\w*\.?\s?(?:of|fr\.|from|for)\s+"),
    ("corruption", [], rf"(?:in)?corr(?:up\w*)?\.?\s?(?:of|fr\.|from|for)\s+"),
    ("same", [], r"(?:i\.\s?q\.|=|for(?:\sorig\.)?|orig\.|prop\.|another form of|(?:old |orig\. |prop\. |poet\. |dialec\. )?form of|var\.? of|variety of)\s*"),
    ("derived", [], r"(?:formed\s|der(?:ived)?\.?\s|by\simāla,?\s)?(?:fr\.?|from)\s+(?:the\s(?:trans|intrans|causal)\.?\s)?"),
]
RELATIONS = [(name, tags, re.compile(pattern)) for name, tags, pattern in RELATIONS]
# "(for A. سيالة saiyālat, fem. of saiyāl, q.v.)": the Arabic form first, then what it comes from
ARABIC = re.compile(rf"(?:for|orig\.)\s(?:the\s)?A\.\s(?:\{{p:[^{{}}]*\}},?\s?)?(?:\{{i:[^{{}}]*\}})?,?;?\s*")
PIECE = re.compile(
    r"(?P<word>(?:\{[pd]:[^{}]*\}\s?)?\{i:[^{}]*\})(?P<inf>\s?\(-?\{i:-?n[āa]\}\)|\s?\(-?\{i:-?(?:t?an|dan|tan|īdan)\}\))?"
    r"(?:,?\s?['‘][^'’]*['’],?)?(?P<seen>,?\s?\(?q\.\s?v\.\)?,?)?(?:\s?['‘][^'’]*['’],?)?"
)
END = re.compile(r"\s*(?:,?\s*\(?qq?\.\s?(?:q\.\s?)?v\b\.?\)?|[;,)\]]|=|$|:|—|\+|\(|and\s=|(?:and|or|&)\s(?:of\s)?(?=\{)|['‘])")
AND = re.compile(r"\s(?:and|&)\s(?:of\s)?(?=\{)")
ROOT = re.compile(rf"(?:^|[\s(])(?:contrac\.\s)?(?:rt\.|root|base|stem|p\.\s?p\.|{PART}|imperat\.)\s?(?:of|or)\s(?:the\s)?(?P<word>{WORD})")
ROOT_OF = re.compile(r",?\s(?:contrac\.\s)?rt\.\sof\s(?=\{)")
DRAWN = re.compile(rf"{WORD}\s?[,;]?\s?\(?(?:(?:contrac\.\s)?(?:from|fr\.)|contrac\.\sof|for)\s(?P<word>{WORD})")
FROM_ABROAD = re.compile(r",?\s?\(?(?:fr\.|from)\s(?:S|Prk|P|A|T)\.")
FOREIGN = re.compile(r"\(?(?:S|Prk|Prāk|Ap|Zend|Z|Pehl|Old P|P|A|T|Lat|Gr)\.?\s")
DOUBT = re.compile(r"\bprob|\bperhaps|\?")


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
    others: list[str] = field(default_factory=list)    # "ret = reta+…": the other spelling, if the first is no headword

    def spelled(self) -> list["Word"]:
        return [self, *(replace(self, roman=other, deva="", arab="", verb=False, others=[]) for other in self.others)]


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


def stem(piece: str, form: str = "") -> Word | None:
    """The headword behind the first part of a sum: "uṛā, rt. of uṛānā", "ret = reta", "jot˚, q.v.", "kah(nā)"."""
    if "?" in piece:
        return None
    root = ROOT.search(piece) or DRAWN.match(piece)
    if root:
        if DOUBT.search(piece[:root.start("word")]):
            return None
        roman, deva, arab = spellings(root.group("word"))
        return Word(roman, deva, arab, bool(SEEN.match(piece, root.end())), verb=roman.endswith("nā")) if "˚" not in roman else None
    found: list[tuple[str, bool]] = []                      # (word, is it a verb?)
    cut: list[bool] = []                                    # is it only a stem, "jarā˚"?
    items = re.split(r"\s*=\s*", piece)
    for item in items:
        match = PIECE.match(item)
        if not match or FOREIGN.match(item) or DOUBT.search(item):
            break
        roman = spellings(match.group("word"))[0]
        if roman.startswith("˚") or not match.group("seen") and FROM_ABROAD.match(item, match.end()):
            return None                                     # "˚da+ālu" repeats a part of the word; "jhaṅkh˚, fr. S. …"
        name = roman.strip("˚ ") + ("nā" if match.group("inf") else "")
        if match.group("seen"):
            return Word(name, seen=True, verb=bool(match.group("inf")), quoted="".join(QUOTED.findall(item)[:1]))
        found.append((name, bool(match.group("inf"))))
        cut.append("˚" in roman)
        if "˚" in roman and len(items) == 1:                 # "lagā˚+āwa": the stem of a verb
            return Word(name + "nā", verb=True, others=[name])
    if len(found) < 2:                                      # "utar˚ = Prk. …" is the word itself
        return Word(found[0][0], verb=True) if found and found[0][1] else None
    own = found[0][0]                                       # baṛhānā: "baṛhā˚ = baṛhāw˚ = Prk. …" explains the word's own stem
    if own + "nā" == form and (all(cut) or all(name in (own, own + "w") for name, _verb in found)):
        return None
    return Word(found[-1][0], verb=found[-1][1], others=[name for name, _verb in found[-2::-1]])


def read_stems(text: str, form: str = "") -> Relation | None:
    """A sum whose first part is not simply a word: "pel˚, rt. of pelnā, q.v.+ū = Prk. …"."""
    pieces = re.split(r"\s*\+\s*", re.split(r"\s*(?:;|—|:(?=\s))\s*", text)[0])
    if len(pieces) < 2:                                     # "tar, q.v.; īn = Zend aêna"
        whole = re.match(rf"({WORD}),?\s?q\.\s?v\.?[;:,]?\s(?:—\s)?\{{i:[^{{}}]+\}}\s?=", text)
        return Relation("sum", [Word(*spellings(whole.group(1)), seen=True)]) if whole else None
    both = bool(re.search(r"qq\.\s?(?:q\.\s?)?v", text))
    place = re.match(PLACE, pieces[0])
    first = Word(*spellings(place.group()), seen=True) if place else stem(pieces[0], form)
    if not first:
        return None
    first.seen = first.seen or both
    out = [first]
    for piece in pieces[1:]:
        root, whole = ROOT.search(piece), PIECE.fullmatch(re.sub(r"(?<!v)\.$", "", piece.strip(" ,")))
        if root and not DOUBT.search(piece[:root.start("word")]):
            out.append(Word(*spellings(root.group("word")), verb=True))
        elif whole and (whole.group("seen") or both):
            out.append(Word(*spellings(whole.group("word")), seen=True))
        if FOREIGN.search(piece):
            break
    return Relation("sum", [w for w in out if "˚" not in w.roman and (w.roman in (NEXT, PREVIOUS) or len(w.roman) > 1)], quoted=quotations(text))


def read_ending(text: str, form: str) -> Relation | None:
    """ "[˚pan = Prk. …]" in the article ćauṛā-pan: only the ending is explained, the rest is the word before it."""
    match = re.match(r"-?\{i:[-˚]?([^{}˚]+)\}\s?(?:(?:,|and|or|, and)\s\{i:˚?[^{}]+\}\s?)?=\s?(?:Prk|S|Zend|Ap)\.?\s", text)
    if not match or not form.endswith(match.group(1)):
        return None
    rest = form[:-len(match.group(1))]
    if len(rest.rstrip("-")) < (4 if rest.endswith("-") else 3):                            # "nir-has [˚has = S. …]"
        return None
    return Relation("sum", [Word(rest.rstrip("-ʼ "), seen=True)])


def word(text: str, target: re.Match) -> Word:
    quoted = QUOTED.match(text, target.end())
    letter = re.match(r"(H|S|P|A|T)\b", target.group())
    return Word(*spellings(target.group("word")), seen=bool(SEEN.match(text, target.end())), quoted=quoted.group(1) if quoted else "",
                letter=letter.group(1) if letter else "")


def relations(bracket: str, word_class: str = "", form: str = "") -> Relation | None:
    """The word or words from which a bracket derives the headword ``form``, if they are given in roman."""
    text = inside(bracket)
    start = ARABIC.match(text)
    if start and start.end() < len(text):
        text = text[start.end():]
    text = re.sub(r"^(?:a\s|an\s|the\s|i\.\s?e\.\s)", "", text)
    for name, tags, pattern in RELATIONS:
        match = pattern.match(text)
        if not match or not TARGET.match(text, match.end()):
            continue
        target = TARGET.match(text, match.end())
        if re.match(r"(?:S|Prk|Zend|Pehl)\.", text[match.end():]):
            return None
        if text[target.end():].lstrip().startswith("+"):
            return read_sum(text[match.end():])
        if not END.match(text, target.end()):
            return None
        root = ROOT_OF.match(text, target.end())           # "by redupl. of ghūm, rt. of ghūmnā"
        words = [word(text, target)]
        if root:
            words = [replace(word(text, TARGET.match(text, root.end())), others=[words[0].roman])]
        second = AND.match(text, target.end())
        if second and name in {"derived", "participle"} and TARGET.match(text, second.end()):       # "from binnā and hār"
            words.append(word(text, TARGET.match(text, second.end())))
            words[0].seen = words[1].seen = words[1].seen or bool(re.search(r"qq\.\s?(?:q\.\s?)?v", text))
        return Relation(name, words, tags, quotations(text))
    if re.match(r"of\s", text):                        # "pl. (of X)": the class stands before the bracket
        target = TARGET.match(text, 3)
        label = word_class.lower()
        for name, tags, pattern in ((k, t, p) for k, t, p in (
                ("plural", ["pl"], r"\bpl"), ("dual", ["du"], r"\bdual"), ("feminine", ["f"], r"\bfem|^s\.\s?f\.$"), ("diminutive", ["diminutive"], r"\bdim"),
                ("causative", ["caus"], r"\bcaus"), ("participle", [], r"\bpart"), ("comparison", [], r"\b(?:compar|superl)"),
                ("noun", [], r"\b(?:n|inf|act|pass|perf|imperf|adj|adv)\b"))):
            if target and re.search(pattern, label) and END.match(text, target.end()):
                return Relation(name, [word(text, target)], tags, quotations(text))
        return None
    whole = read_sum(text) if re.match(rf"{PIECE.pattern}\s*\+", text) else None
    return whole or read_stems(text, form) or read_ending(text, form)
