"""Read Platts's cross-references: "= X, q.v.", "corr. of X", "See s.v. X", "contrac. of next" …

``read_references(text)`` returns, for the meanings of one article, the references it consists of: what
each says (``kind``) and which words it names (``targets``).  The importer looks those words up; nothing is
decided here.  ``NEXT`` and ``PREVIOUS`` stand for "next, q.v." and "corr. of the above".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from parse import CLASS, ITEM, closing, depths, plain

NEXT, PREVIOUS = "→", "←"

WORD = r"(?:\{[pd]:[^{}]*\}[,;]?\s?)*\{i:[^{}]*\}|(?:\{[pd]:[^{}]*\}\s?)+"
NEAR = r"(?:the\s+)?(?:next|(?:three\s+)?following(?:\s+words?)?)\b|(?:the\s+)?(?:above|preceding|foregoing)\b"
TARGET = re.compile(rf"(?:\(?\d[˚)],?\s?)?(?:(?P<label>H|S|P|A|T|Prk|Hindī|Persian|Arabic|Pers|Ar)\.?\s|\(Old H\.\)\s)?(?P<word>{WORD}|{NEAR})")
LABELS = {"Hindī": "H", "Persian": "P", "Pers": "P", "Arabic": "A", "Ar": "A"}
BETWEEN = re.compile(r"\s*(?:,|;|&|and|or|=|\?|\(\?\)|&c\.?)*\s*(?:(?:,|;)?\s*(?:and|or|&|also|=|prop\.|vulg\.|pop\.|corr\. of|the more com\.|com\.|i\.q\.)\s*)?(?:—\s*(?=\d˚))?")
SEEN = re.compile(r"\s*(?:,|;)?\s*(?:&c\.,?\s*)?(?:\{i:)?q\.?\s?(?:q\.?\s?)?v\.?\}?")
UNDER = re.compile(r"\s*,?\s*(?:s\.?\s?[vr]\.|under)\s*")

QUALITY = (r"(?:(?:(?:[Aa]n?|[Tt]he|another|emphatic|poetical|incorrect|prob|evidently|merely|perhaps|dial(?:ec(?:t(?:ic)?)?)?|poet|old|Old|obs|Braj|Brij|Dakh|vulg|pop|rustic|local|prov|Panj|"
           r"Prk|H|P|arab|Hind[īi]|Hindī|Hind|com|less com|rare|colloq|emphat|obl|orig|prop|more prop|fuller|longer|older|redupl|contracted|format|"
           r"the com|corr|incorr?|in|Urd[uū]|[A-Z]\w+)\b\.?,?\s*(?:\((?:or|and)[^()]*\)\s*)?(?:and|or|but|,|&)?\s*)*)")
KINDS = [
    ("causative", re.compile(r"(?:doub\.\s*)?[Cc]aus\.\s*of\s+")),
    ("form", re.compile(r"(?:the\s)?(?:regular\s|old\s)?(?:past|perf|pres|imperf)\.\s?(?:conj\.\s)?part\.\sof\s+")),
    ("same", re.compile(r"(?:acc|obl)\.\sof,?\s+and\s*=\s*")),
    # "For compounds having {i:āb} for the first member, v.s.v. {i:āb}"
    ("compound", re.compile(r"\(?[Ff]or\s(?:(?:all|this|these|other|and|for|similar|comp\w*\.?|words?|forms?|verbs?|phrases)(?!\w),?\s?)+[^;]*?,?\s?(?:[Ss]ee|v\.)\s?(?:s\.\s?v\.|under the form)\s(?:the past conj\. part\.\s)?")),
    ("compound", re.compile(r"(?:\{i:)?(?:[Ss]ee\s+(?:under\s+(?:the m\.\s+)?|s\.?\s?[vm]\.\s*(?:=\s*)?)|v\.\s?s\.\s?v\.\s*(?:of\s+)?)\}?(?:Braj pron\.\s+)?")),
    ("same", re.compile(r"[Ss]ee\s+(?:the\s+)?(?:(?:more\s+|usual\s+)?(?:pop|com|correct|proper|usual|other|orig|old|regular)\w*\.?\s+)?forms?\s+")),
    ("see", re.compile(r"[Ss]ee\s+(?:also\s+)?(?:the\s+(?:\{i:Hindī\}\s+)?)?")),
    ("corruption", re.compile(rf"{QUALITY}(?:[Ii]n)?[Cc]orr?(?:upt(?:ions?)?|up|ect)?\.?\s*(?:(?:(?:and|or|but)\s+(?:dialec|contrac|com)\.\s*)?(?:forms?|word)\s+)?(?:of|for|from|fr\.|or)\s+(?:\([^()]*\)\s)?(?:the\s+)?")),
    ("corruption", re.compile(r"(?:prob\.\s)?a\s(?:mistake|mistranscription)\sfor\s+")),
    ("contraction", re.compile(rf"{QUALITY}[Cc]ontr(?:ac(?:t(?:ion|ed)?)?)?\.?\s*(?:\([^()]*\)\s*)?(?:forms?\s+)?(?:of|for|from|fr\.)\s+")),
    ("intensive", re.compile(r"[Ii]ntens(?:ives?)?\.?\s*(?:(?:forms? )?of)?\s*,?\s*(?:and|&)?\s*=?\s*")),
    ("same", re.compile(rf"{QUALITY}(?:(?:dialec|corr|or|rustic)\.?\s)*(?:forms?|var(?:iety|iant|s?\.)?)\s+(?:of|for)\s*,?\s*(?:the\s+pron\.\s+)?(?:and|&)?\s*=?\s*")),
    ("feminine", re.compile(r"[Ff]em\.\s*of\s+")),
    ("diminutive", re.compile(r"[Dd]im(?:in)?\.\s*(?:of|fr\.)\s+")),
    ("plural", re.compile(r"(?:;\s)?(?:A\s|a\s)?(?:format\.\s+|[Ii]rreg\.\s)?(?:Ar\.\s|Braj\.?\s)?[Pp]l(?:ur)?\.\s*of\s+(?:the\s)?")),
    ("same", re.compile(rf"{QUALITY}(?:\{{i:)?i\.\s?q\.\}}?\s*")),
    ("same", re.compile(rf"(?:of,?\s+(?:and|&)\s*)?{QUALITY}(?:(?:forms?|var\.),?\s*)?=\s*(?:the\s+)?")),
    ("same", re.compile(r"(?:[Pp]rop|more prop|more com|vulg|pop|com|poet|dialec|rustic|local|used for|used (?:only )?in comp\. for|for|commonly|properly|perhaps|\{i:per met\.\})\.?,?\s+(?:for\s+)?(?=(?:[A-Z]\.\s)?\{)")),
    ("same", re.compile(r"(?:[Cc]ontinuative|[Ff]requentative)\s(?:of(?:\s\(?and\)?)?|and)\s*=?\s*")),
    ("form", re.compile(r"[Oo]f\s+")),
]


@dataclass
class Reference:
    kind: str                                          # one of the names in KINDS
    targets: list[tuple[str, str, str]] = field(default_factory=list)    # (roman, Devanagari, Arabic script)
    under: list[tuple[str, str, str]] = field(default_factory=list)      # the entry that holds the target
    word_class: str = ""                               # class printed before the clause
    quoted: str = ""                                   # "See s.v. nīl, 'blue.'"
    more: bool = False                                 # "= māyā, 'pity,' &c.": the word means this and more
    raw: str = ""
    labels: dict[str, str] = field(default_factory=dict)       # "corr. of S. śailī": word → letter of its language


def spellings(marked: str) -> tuple[str, str, str]:
    if not ITEM.search(marked):
        return (PREVIOUS if re.search("above|preceding|foregoing", marked) else NEXT), "", ""
    roman = deva = arab = ""
    for item in ITEM.finditer(marked):
        kind, value = item.group(1), item.group(2).strip(" .,;")
        if kind == "i":
            roman = value
        elif kind == "d":
            deva = value
        elif kind == "p":
            arab = value
    return roman, deva, arab


def read_targets(text: str, start: int, labels: dict[str, str] | None = None) -> tuple[list[tuple[str, str, str]], int, bool]:
    """Words joined by comma, "and", "or", "=" from ``start``: (words, end, followed by q.v.?)."""
    out, i, seen = [], start, False
    while True:
        match = TARGET.match(text, i)
        if not match:
            break
        roman, deva, arab = spellings(match.group("word"))
        for part in re.split(r",\s*", roman) if roman else [""]:
            out.append((part.strip(), deva, arab))
            if match.group("label") and labels is not None:
                labels[part.strip()] = LABELS.get(match.group("label"), match.group("label"))
        i = match.end()
        mark = SEEN.match(text, i)
        if mark:
            seen, i = True, mark.end()
        step = BETWEEN.match(text, i)
        if not (step and step.end() > i and TARGET.match(text, step.end())):
            break
        i = step.end()
    return out, i, seen


def clauses(text: str) -> list[str]:
    """Split at dashes and numbered senses outside brackets."""
    text = re.sub(r"(\bcaus\. of \{[^{}]*\}[^;—{}]*?),? and (?:also )?(?==)", r"\1; — ", text)       # "caus. of X, and = Y"
    several = re.match(r"((?:corr|contrac|dialec|incorr|var|old H)\.(?: corr\.)?)\s1˚\s?,?\s?(?=of\b)", text)
    if several:                                                  # "corr. 1˚ of X; — 2˚ of Y"
        text = re.sub(r"(\d˚)\s?,?\s?(?=of\b)", rf"\1 {several.group(1)} ", text[several.end(1):].strip())
    level = depths(text)
    cuts = [m.start() for m in re.finditer(r"—|(?<=[;.] )\d˚", text) if level[m.start()] == 0]
    parts, start = [], 0
    for cut in cuts:
        parts.append(text[start:cut])
        start = cut
    parts.append(text[start:])
    return [re.sub(r"^[—\s]+", "", p).strip(" ;,") for p in parts if p.strip(" —;,.")]


REST = re.compile(
    r"\{[ipd]:[^{}]*\}|\b(?:and|or|q|v|qq|s|c|respectively|in all its senses|which see|also|the (?:more )?(?:com|pop|prop|correct|usual)\.? forms?"
    r"|(?:see|cf)(?: also)?|for (?:all |other )?(?:the )?compounds?[^.;]*)\b"
)


def start_of(text: str) -> tuple[str, int, str, str]:
    """(kind, where its targets begin, word class, text without the class) of a clause."""
    text = re.sub(r"^\(?\d[˚)]\s*,?\s*", "", text)
    text = re.sub(r"^(?:&c\.,?\s+(?=[Ss]ee\b|s\.\s?v)|[-?!]\s*(?=\S)|and\s+(?=[a-z]+\.\s))", "", text)
    text = re.sub(r"^\(\s*(?=[^()]*$)", "", text)              # a bracket that is never closed
    word_class = ""
    label = CLASS.match(text)
    if label and label.end() and "." in label.group() and not re.match(r"(?:s|v)\.\s?(?:s\.\s?)?v\.", text):
        rest = text[label.end():].lstrip(" ,")
        if TARGET.match(rest) or any(p.match(rest) and TARGET.match(rest, p.match(rest).end()) for _k, p in KINDS):
            word_class, text = label.group().strip(), rest
    for name, pattern in KINDS:
        match = pattern.match(text)
        if match and match.end() and TARGET.match(text, match.end()):
            return name, match.end(), word_class, text
    return "", 0, word_class, text


def read_clause(clause: str) -> Reference | None:
    """The reference that a clause consists of, or None if it says something of its own."""
    kind, start, word_class, text = start_of(clause)
    labels: dict[str, str] = {}
    found, i, seen = read_targets(text, start, labels)
    if not found or not (kind or seen):
        return None
    under: list[tuple[str, str, str]] = []
    step = UNDER.match(text, i)
    if step and TARGET.match(text, step.end()):
        under, i, _ = read_targets(text, step.end())
    rest = text[i:]
    quoted = re.match(r"\s*[,;(]*\s*['‘]([^'’]+)['’,.]*\)?", rest)
    if quoted:
        rest = rest[quoted.end():]
    more = bool(quoted and re.match(r"[\s,]*&c", rest))
    while True:
        shorter = re.sub(r"^\s*(?:&c\.?)?[\s,;:.]*(?:q\.?\s?q?\.?\s?v\.?)?", "", rest)
        if shorter[:1] in "([" and shorter:
            end = closing(shorter, 0)
            shorter = shorter[end:] if end else ""
        if shorter == rest:
            break
        rest = shorter
    if re.search(r"\w", REST.sub("", rest)):
        return None
    return Reference(kind or "same", found, under, word_class, quoted.group(1).strip(" .,") if quoted else "", more, clause, labels)


def loose_clause(clause: str) -> Reference | None:
    """The same for a clause that says a little more ("contrac. of X (used in comp.)"): its first words count."""
    kind, start, word_class, text = start_of(clause)
    labels: dict[str, str] = {}
    found, i, seen = read_targets(text, start, labels)
    if not found or not (kind or seen):
        return None
    under = []
    step = UNDER.match(text, i)
    if step and TARGET.match(text, step.end()):
        under, i, _ = read_targets(text, step.end())
    return Reference(kind or "same", found, under, word_class, raw=clause, labels=labels)


def read_references(text: str) -> tuple[list[Reference], bool]:
    """The references at the start of an article's meanings, and whether nothing else is said."""
    out: list[Reference] = []
    for part in clauses(text):
        reference = read_clause(part)
        if not reference:
            return out, False
        out.append(reference)
    return out, bool(out)


def leading(text: str) -> list[Reference]:
    """The pointer before a meaning of the article's own: "= X, q.v.; a slip of paper"."""
    match = re.match(r"=\s(?:\(1\)\s)?([^;—]*?q\.\s?v\.(?:\s?s\.\s?v\.\s\{[^{}]*\})?)(?=\s*(?:[;:—(]|$))", text)
    reference = read_clause(f"= {match.group(1)}") if match else None
    return [reference] if reference else []


EQUAL = re.compile(r"(?P<sense>(?:[^=:;—{}]|\{[ipd]:[^{}]*\})*?[^=:;—{}(]\s*)(?:\(\s*|(?<=&c\. ))=\s")


def equals(text: str) -> Reference | None:
    """The word that an article gives with its first sense: "Fire, &c. = āg, q.v.", "Rice, &c. ( = bhāt, q.v.); food"."""
    match = EQUAL.match(text)
    if not match:
        return None
    end = re.compile(r"\)|(?=[;—]|:\s—|$)").search(text, match.end())
    reference = read_clause("= " + text[match.end():end.start()].strip(" .,"))
    if reference:
        reference.quoted = re.sub(r"[\s,]*&c\.?\s*$", "", plain(match.group("sense"))).strip(" ,.")
    return reference


def read_loosely(text: str) -> list[Reference]:
    """References of an article that has no meaning of its own but does not read as references only."""
    return [r for r in map(loose_clause, clauses(text)) if r]
