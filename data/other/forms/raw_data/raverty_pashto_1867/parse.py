"""Split a paragraph of Raverty's dictionary into headword, class, meaning, forms and notes.

``mark`` turns DSAL's markup into one string in which every Pashto word (native script, roman
spelling or both) is a numbered reference ``«n»``, small capitals are ``{X}`` and words in other
scripts ``⟦…⟧``. All later steps work on that string and record the span they use, so that every
character of the paragraph ends up in exactly one part (``Unit.spans``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- marked string

TOKEN = re.compile(r"<(pa|i|smallcaps|d)>(.*?)</\1>|([^<]+)|(<[^>]*>)", re.S)
# Italics that are English or Latin, not Pashto.
ENGLISH_ITALICS = {
    "lit.", "lit", "i.e.", "fig.", "or", "in", "as", "so", "v.", "Roxb.", "vicia sativa",
    "Bombay Geographical Transactions", "os ilium", "un, im, ir, dis, less", "un, in, ir, im",
    "un, in, dis, non", "less", "ness", "un", "nigella", "parganahs", "pice", "boosa",
}


def squeeze(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def mark(html: str) -> tuple[str, list[list[str]]]:
    """Return the marked string and the list of ``[native, roman]`` pairs it refers to."""
    out: list[str] = []
    words: list[list[str]] = []
    for m in TOKEN.finditer(html):
        kind = m.group(1)
        if kind is None:
            if m.group(3) is None:
                raise ValueError(f"unexpected markup {m.group(4)!r}")
            out.append(squeeze(m.group(3)))
            continue
        value = squeeze(m.group(2)).strip()
        if kind == "i":                                  # a word divided at the end of a line
            value = re.sub(r"(?<=\S)- (?=\S)", "-", value)
        tail = ""
        if kind == "i":  # "aṯṯe-ral, or" with the English word inside the italics
            joined = re.fullmatch(r"(.+?)(,? or)", value)
            if joined and value not in ENGLISH_ITALICS:
                value, tail = joined[1], joined[2] + " "
        if kind == "smallcaps":
            out.append("{" + value + "}")
        elif kind == "d":
            out.append("⟦" + value + "⟧")
        elif kind == "i" and value in ENGLISH_ITALICS:
            out.append(value)
        else:
            j = len(out) - 1
            while j >= 0 and not out[j].strip():
                j -= 1
            ref = re.fullmatch(r"«(\d+)»", out[j]) if j >= 0 else None
            last = words[int(ref[1])] if ref else None
            if kind == "i" and last is not None and not last[1]:
                last[1] = value                       # the spelling of the word before it
                del out[j + 1:]
            elif kind == "i" and last is not None and value[-1:] != ".":
                last[1] += " " + value                # one phrase in two pairs of italics
                del out[j + 1:]
            elif kind == "pa" and last is not None and last[0] and not last[1]:
                last[0] += " " + value                # one phrase in two native pieces
                del out[j + 1:]
            else:
                words.append([value, ""] if kind == "pa" else ["", value])
                out.append(f"«{len(words) - 1}»")
        if tail:
            out.append(tail)
    return squeeze("".join(out)).strip(), words


def show(text: str, words: list[list[str]]) -> str:
    """The marked string with its words written out (for reading and for the audit)."""
    return re.sub(r"«(\d+)»",
                  lambda m: "«" + " / ".join(x for x in words[int(m[1])] if x) + "»", text)


# ---------------------------------------------------------------- patterns

WORD = r"«\d+»"
LECT = r"\((?:W|E|w|e)\.?\)"
CLASS = r"\(\d ?(?:st|nd|rd|th|nth|d)\.?(?:(?:,| or| and| or the)+ ?\d(?:st|nd|rd|th))*\.?\)?"
SM = r"s ?[.,]? ?m ?[.,]?(?: prop\.)?(?![a-z])"
SF = r"s ?[.,]? ?f ?[.,]?(?![a-z])"
LABEL = (
    r"(?:" + SM + r" (?:and|or) " + SF + r"|s\. ?m\. (?:and|or) f\.|" + SM + r"|" + SF +
    r"|s\.? ?prop[.,]|s\. ?pl\.|(?:n\.|noun) ?adj\.|adj\. (?:compar|superl)\.|adj ?[.,:;]|adv ?[.,:]"
    r"|(?:sub\. )?verb\.? ?(?:trans|intrans|pass)\b\.?|interj\.|int\.(?= [A-Z])|prep\.|conj\."
    r"|(?:(?:prox|dem|pers|int|interrog|indef|ind|rel|remote|poss)\. )*pron?\.(?! ?p)"
    r"|(?:neg\. )?part\.(?! act)|(?:prep\. or )?post(?:-?pos|-p)?\.(?! ?part)|sub\. verb[,.]?"
    r"|(?:act\.? ?part|part\. act|past\.? ?part|pres\. ?part)\.?|s\.(?= [A-Z(])|\(?Sing\.\)?(?= A ))"
)
# brackets that say something about the word itself, not about its meaning
NOTE = (
    r"\((?:from|From|corrup|Corrup|act\. ?part|part\. ?act|past\.? ?part|pres\. ?part|part\."
    r"|inf\b|dimin|dim\.|Pl\.|pl\.|S\. Pl|s\. Pl|Sing\.|verb\.? ?n|caus|causal|Fem\.|fem\.|Fem\)"
    r"|Masc\.|M\. and F|masc\.|used|in comp|In comp|comp\.|compar|sup\.|superl|adj\.|of |imp\."
    r"|as s\.m|as adj|the dim|vulg?|trans\. of|intrans\. of|\{|\? ?\{|«|s ⟦|for |properly"
    r"|correctly|always|peculiar|Eng\.|com\. of|cont\. of|contract|n\. adj|verb (?:in)?trans\. in)"
    r"(?:[^()]|\([^()]*\))*\)"
)
ALT = WORD + r"(?:,? ?" + LECT + r")?"
JOIN = r"(?:[,;:]? or |, and |; and | and |, |(?<=[WE]\.\)) )"
MARK = r"\((?:\{[A-Z]{1,3}\.?\}|vulg?\.|corrup\.|contract\.)\)"
GROUP = ALT + r"(?:" + JOIN + r"(?:(?:" + LECT + r"|" + MARK + r"),? ?)?" + ALT + r")*"
ORIGIN = re.compile(r"((?:(?:A|P|S|HI|I|T|G|H|C|R|V|PLV)\.? )+)(?=«)")
HEAD_ITEM = re.compile(
    r"[ ,;:.]*(?:(?P<lect>" + LECT + r")|(?P<cls>" + CLASS + r")|(?P<note>" + NOTE + r")"
    r"|(?:(?:and|or|as|as a) )?(?P<label>" + LABEL + r")"
    r"|(?P<phrase>(?:chiefly )?used substantively|(?:chiefly )?used in compos(?:ition|\.)"
    r"|Pl\.(?= The (?:name|people|descend))|in compos(?:ition|\.)?|imp\.(?= of " + WORD + r",(?! which))|of " + WORD + r",|of [a-z]+,(?= [A-Z])|verb\.? ?n\.(?! of)(?:\*|(?= )|,))"
    r"|(?P<nth>6th)(?= The)|(?P<or>or )(?=" + CLASS + r"))"
)
LABELLED = re.compile(
    ALT + r"(?P<items>(?:[,;:.]? ?(?:" + NOTE + r"|" + LECT + r"))*)"
    r"(?:[,:.]|;(?= (?:s\.|ad[jv]\b)))? ?(?:" + LECT + r",? ?)*(?:as )?(?P<label>" + LABEL + r")"
)
BEFORE = re.compile(r"(" + ALT + r")(" + JOIN + r")(?:(?:" + LECT + r"|" + MARK + r"),? ?)?$")
# "; s.f. (6th) «ئِي / a’ī», A female of the above": the class stands before the word
FRONT = re.compile(
    r"(?<=[;.,] )(?:(?P<fem>\(Fem\.\)) )?(?P<label>" + SM + "|" + SF + r"|adj\.) ?(?P<cls>" + CLASS
    + r")? ?(?P<same>Sing\.? and Pl\.? )?(?P<group>" + GROUP + r")"
)
FORM_LABEL = (
    r"(?:S(?:ing)?\.? or Pl[.,]?|Pl[.,]?|Sing\."
    r"|(?:\(Fem\.\)|Fem\.) pl\.|\((?:Fem|fem|Masc|F|M)\.?\)|Fem\.|Masc\."
    r"|Pres[.,]?|Pr\.|pres\.|[Pp]ast|[Ff]ut[.,]?|[Ii]mp[.,]?|[Aa]ct\. ?part\.|[Pp]ast\.? ?part\.|Past part|part part\."
    r"|past\.|[Aa]ct part\.|[Vv]erb[.,]? ?n\.?|[Ii]nf\.|[Aa]or\.|[Pp]res\. part\.)"
)
SAME = r"(?<!both )(?<!person )S(?:ing)?[.,]? and P(?:l\.|l\b|\.)"
FORMS = re.compile(
    r"(?:(?P<l1>" + LECT + r") )?(?:(?P<same>" + SAME + r")(?: (?P<l2>" + LECT + r")(?! ?«))?"
    r"|(?P<label>" + FORM_LABEL + r")(?P<mid>(?: ?(?:" + LECT + r"|" + CLASS
    + r"|\{A\}|as s\.f\.|\(?[Mm]asc\. and [Ff]em\.\)|\(M\. and F\.\)|\(Fem\.\)|\(Masc\.\)))*)"
    r":? (?P<group>" + GROUP + r")|(?P<pres>" + GROUP + r")(?=[;,] past\b))"
)
OR_FEM = re.compile(r" or " + FORMS.pattern.replace("(?P<label>", "(?P<label>(?=\\(Fem)", 1))
SEE = re.compile(
    r"(?:(?:For (?:(?:different|other|various) )?(?:inflect|inflex|conjugat|tense|meaning|combination)[a-z]*,? )?\(?[Ss]ee(?: also| under(?: the same)?| other significations? (?:under|of))?(?: " + LECT + r")? " + GROUP
    + r"(?:,? which see)?\)?|" + GROUP + r",? which see"
    r"|[Ss]ee (?:also )?(?:the )?(?:preceding|following|above)(?: words?)?(?:,? and " + GROUP + r")?"
    r"|[Ss]ee (?:also )?(?:my )?\"?Grammar,?\"?[^.«]*"
    r"|(?:See |see |Read )?(?:other |additional )*(?:signi|mean)[a-z]+(?: under same word)? at p\. ?\d+"
    r"|[Ss]ee p\. ?\d+)\.?"
)
WRITTEN = re.compile(
    r"(?:(?:[Aa]lso|[Ii]t (?:is|may)(?: also| sometimes)*(?: be)?|[Ss]ometimes|[Oo]ften)"
    r"(?: also| sometimes| occasionally| correctly| often)* written(?: occasionally| thus)? "
    r"|(?:(?:\b(?:[Aa]lso|(?<!» )or|and also)|" + LECT + r"|" + MARK + r"|vulg\.),? )+(?=" + GROUP
    + r"(?: ?[.;)]|$| (?:Pl|Sing)\.)))"
    r"(?P<group>" + GROUP + r")"
)
BOTH = re.compile(r"(?<!for the )\(?(?:Masc\. and [Ff]em|M\. and F)\.?\)?")
ETYM = re.compile(
    r"\((?:from|From|corrup|Corrup|\{|\? ?\{|s ⟦|dimin|dim\. of|act\. ?part|past ?part|inf\b|pres\. ?part"
    r"|verb\. ns?\. of|prob\. from|compar\. of|supe?rl?\. of|contract|aorist of|[Pp]l\. of|[Ff]em\. of|dual of"
    r"|act part\. of|p\. part\. of|past tense of|[Tt]he (?:Pl\.|diminutive) of|Panjābī|French)(?:[^()]|\([^()]*\))*\)"
    r"|\bCorrup\. of (?:\{[A-Z]\.?\} )?" + WORD + r"(?:,? which see\b)?"
)
SAMEAS = re.compile(r"Same as (?:the )?(?:preceding|above|following)")


@dataclass
class Alt:
    native: str
    roman: str
    lect: str = ""
    ref: int = -1
    tail: bool = False             # "«a» (W.) or «b» (E.) «c»": c ends both, no "or" before it


@dataclass
class Form:
    label: str
    alts: list[Alt]
    start: int = -1
    end: int = -1


@dataclass
class Head:
    """One spelling group with its own word class: ``«ābādī», s.f. (3rd)``."""

    alts: list[Alt]
    labels: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    lects: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    forms: list[Form] = field(default_factory=list)


@dataclass
class Unit:
    kind: str                      # entry | sub
    start: int
    end: int = 0
    heads: list[Head] = field(default_factory=list)
    joined: str = ""               # the word that ties it to what precedes: or, also, and
    gloss: str = ""
    forms: list[Form] = field(default_factory=list)
    written: list[Alt] = field(default_factory=list)
    see: list[str] = field(default_factory=list)
    front: str = ""                # "(W.)" or "({A})" before the first word
    etym: list[str] = field(default_factory=list)
    spans: list[tuple[int, int, str]] = field(default_factory=list)


@dataclass
class Parsed:
    text: str
    words: list[list[str]]
    origin: str
    units: list[Unit]


# ---------------------------------------------------------------- pieces


def alternants(text: str, words: list[list[str]], native: str = "") -> list[Alt]:
    """``«1» (W.) or «2» (E.)`` as a list; a lone roman form keeps the native spelling before it."""
    out: list[Alt] = []
    at = None
    for m in re.finditer(r"(?:\((W|E|w|e)\.?\),? ?(?=«))?«(\d+)»(?:,? ?\((W|E|w|e)\.?\))?", text):
        n, r = words[int(m[2])]
        native = n or native
        tail = at is not None and not n and not (m[1] or m[3]) and text[at:m.start()] == " "
        out.append(Alt(native, r, (m[1] or m[3] or "").upper(), int(m[2]), tail))
        at = m.end()
    return out


GROUP_RE = re.compile(GROUP)
PUNCT = re.compile(r"[ ,.;:]*")
TIE = re.compile(r"(?:^|[ ,;.(])(or|[Aa]lso|[Aa]nd|[Aa]nd also)(?: (?:" + LECT + r"|" + MARK + r"))? $")
BEHIND = re.compile(r" ?(?:" + CLASS + r")? ?(?:Sing\.? and Pl\.? )?«")
JOINED = re.compile(r"[ ,;:.]*(?:or|and) (?:also )?|\.? ?[,;] ?")
CONTEXT = re.compile(
    r"(?<!and )(?:" + FORM_LABEL + r"|[Ss]ee(?: also)?|of|for|from|to|than|by|with|plural|called) (?:" + LECT + r" )?$"
)
IN_FRONT = re.compile(r"(" + LECT + r"|" + MARK + r"|vulg\.)[ ,]*$")
MORE = re.compile(r"[ ,;:.]*(?:or|also) (?:" + LECT + r",? ?|" + MARK + r" ?)?(?P<group>" + GROUP
                  + r")(?=,? (?:[A-Z(]|a |an |the )|\.? ?$)(?!,? (?:Pl|Sing))")
ITEM_AFTER = re.compile(r"[ ,]*(?:" + LECT + r"|(?P<note>" + NOTE + r"))")


def parse(text: str, words: list[list[str]]) -> Parsed:
    m = ORIGIN.match(text)
    origin = m[1].replace(".", "").split() if m else []
    pos = m.end() if m else 0
    units: list[Unit] = []
    unit = Unit("entry", pos)
    if GROUP_RE.match(text, pos):
        pos = _head(unit, text, words, pos, None)
    while True:
        nxt = _next(text, pos)
        end = nxt[0] if nxt else len(text)
        unit.end = end
        _body(unit, text, words, pos, end)
        units.append(unit)
        if not nxt:
            break
        start, front, joined = nxt
        unit = Unit("sub", start, joined=joined)
        if before := IN_FRONT.search(text, pos, start):
            unit.front = before[1]
        pos = _head(unit, text, words, start, front)
    return Parsed(text, words, " ".join(origin), units)


def _next(text: str, pos: int):
    """Start of the next word with a class: (position, match of FRONT or None, "or"/"also"/"and")."""
    best = None
    for m in LABELLED.finditer(text, pos):
        if BEHIND.match(text, m.end()) and re.search(r"[.;] ?$", text[m.start():m.start("label")]):
            continue                       # "«a». s.f. (3rd) «b»": the class belongs to b
        start = _group_start(text, m.start(), pos)
        before = text[pos:start]
        tie = TIE.search(before)
        joined = tie[1].lower() if tie else ""
        if not joined and CONTEXT.search(before) and not re.match(r"[ .]*To [a-z]", text[m.end():]):
            continue
        best = (start, None, joined)
        break
    for f in FRONT.finditer(text, pos):
        if best and f.start() >= best[0]:
            break
        best = (f.start(), f, "")
        break
    return best


def _group_start(text: str, start: int, floor: int) -> int:
    """Walk back from a word with a class over the spellings joined to it.

    ``Pl. «a», or «b» or «c», s.m.``: a is a plural, b and c share the class.
    """
    chain = [(start, "")]
    while True:
        m = BEFORE.search(text, floor, chain[0][0])
        if not m:
            return chain[0][0]
        if CONTEXT.search(text, floor, m.start()):
            # spellings joined to the form by a bare "or" belong to the form
            chain[0] = (chain[0][0], m[2])
            while len(chain) > 1 and chain[0][1] == " or ":
                chain.pop(0)
            return chain[0][0]
        chain[0] = (chain[0][0], m[2])
        chain.insert(0, (m.start(), ""))


# "«ګډ تیا» s.f. (6th). (E.) Sing. and Pl.; (W.) Pl. «تیاوي»": the dialects differ in the plural
OF_PLURAL = re.compile(r"\([EW]\.\) S(?:ing)?\. and Pl\.(?=[ ;,.)]*(?:or |Also )?\([EW]\.?\))")


def _head(unit: Unit, text: str, words, pos: int, front) -> int:
    """Read the word groups at ``pos`` with their classes; return where the meaning begins."""
    start = pos
    while True:
        if front:
            head = Head(alternants(front["group"], words), [front["label"]])
            if front["cls"]:
                head.classes += re.findall(r"\d", front["cls"])
            if front["same"]:
                head.forms.append(Form("Sing. and Pl.", []))
            pos, front = front.end(), None
        else:
            group = GROUP_RE.match(text, pos)
            head = Head(alternants(group[0], words))
            pos = group.end()
        unit.heads.append(head)
        while True:
            m = HEAD_ITEM.match(text, pos)
            if not m:
                break
            if m["lect"]:
                if not OF_PLURAL.match(text, m.start("lect")):
                    head.lects.append(m["lect"].strip("().").upper())
            elif m["cls"] or m["nth"]:
                head.classes += re.findall(r"\d", m["cls"] or m["nth"])
            elif m["note"]:
                head.notes.append(m["note"])
            elif m["phrase"]:
                head.notes.append(m["phrase"])
            elif m["label"]:
                head.labels.append(m["label"])
            pos = m.end()
        nxt = _next(text, pos)
        limit = nxt[0] if nxt else len(text)
        more = MORE.match(text, pos, limit)
        if more:
            head.alts += alternants(more["group"], words, head.alts[-1].native)
            pos = more.end()
            while m := ITEM_AFTER.match(text, pos):
                if m["note"]:
                    head.notes.append(m["note"])
                pos = m.end()
        # forms printed before the meaning, then perhaps "or" and a second word with its class
        while f := FORMS.match(text, PUNCT.match(text, pos).end(), limit) or OR_FEM.match(text, pos, limit):
            head.forms.append(_form(f, words))
            pos = f.end()
        if nxt and not nxt[1] and (head.labels or head.forms) and JOINED.fullmatch(text, pos, limit):
            pos = limit
            continue
        break
    pos = PUNCT.match(text, pos).end()
    unit.spans.append((start, pos, "head"))
    return pos


def _form(m: re.Match, words) -> Form:
    label = m["same"] or m["label"] or "Pres."
    lect = " ".join(x.strip() for x in (m["l1"], m["l2"] if m["same"] else m["mid"]) if x)
    return Form(squeeze(label + " " + lect).strip(), alternants(m["group"] or m["pres"] or "", words), m.start(), m.end())


def _body(unit: Unit, text: str, words, pos: int, end: int) -> None:
    """Meaning, forms, references and phrases from ``pos`` to ``end``."""
    found: list[tuple[int, int, str, re.Match]] = []
    at = pos
    patterns = (("see", SEE), ("written", WRITTEN), ("form", FORMS), ("etym", ETYM),
                ("both", BOTH), ("same", SAMEAS))
    while at < end:
        best = None
        for name, pattern in patterns:
            m = pattern.search(text, at, end)
            if m and m.end() > m.start() and (best is None or m.start() < best[0]):
                best = (m.start(), m.end(), name, m)
        if not best:
            break
        s, e, name, m = best
        if name == "see" and text[s] == "«" and re.search(r"[^\W\d_]\s*$|--$", text[pos:s]):
            best = (GROUP_RE.match(text, s).end(), e, name, m)
        found.append(best)
        at = best[1]
    stop = next((s for s, _, name, _ in found if name in ("form", "see", "written", "same")), end)
    gloss_end = _meaning_end(text, words, pos, stop)
    # remarks on origin or gender inside the meaning are lifted out
    cursor = pos
    gloss = []
    for s, e, name, m in found:
        if s < gloss_end and name in ("etym", "both"):
            gloss.append(text[cursor:s])
            unit.spans.append((cursor, s, "gloss"))
            unit.spans.append((s, e, "form" if name == "both" else name))
            if name == "etym":
                unit.etym.append(m[0])
            else:
                unit.forms.append(Form(m[0], [], s, e))
            cursor = e
    gloss.append(text[cursor:gloss_end])
    if gloss_end > cursor:
        unit.spans.append((cursor, gloss_end, "gloss"))
    unit.gloss = squeeze(" ".join(x.strip() for x in gloss if x.strip())).strip()
    cursor = gloss_end = max(cursor, gloss_end)
    for s, e, name, m in found:
        if s < gloss_end:
            continue
        if s > cursor:
            _rest(unit, text, words, cursor, s)
        if name == "form":
            unit.forms.append(_form(m, words))
        elif name == "see":
            unit.see.append(m[0])
        elif name == "etym":
            unit.etym.append(m[0])
        elif name == "both":
            unit.forms.append(Form(m[0], [], s, e))
        elif name == "written":
            unit.written += alternants(m["group"], words)
        unit.spans.append((s, e, {"both": "form", "same": "see"}.get(name, name)))
        cursor = e
    if cursor < end:
        _rest(unit, text, words, cursor, end)


LATER_SENSE = re.compile(
    r"[ .;,]*(?=(?:or )?\d\. (?!«)|(?P<tie>(?:(?:and|or|as|[Aa]lso) )*)(?!past|act|pres)" + LABEL + r" ?(?:" + CLASS
    + r")? ?[A-Z(][a-z])")


def _rest(unit: Unit, text: str, words, start: int, end: int) -> None:
    """Text between or after the forms: a further numbered sense belongs to the meaning.

    "(Fem.) «c̱ẖāpa’h». 2. s.f. (3rd) A stamp" is a sense of the feminine and stays with it.
    """
    m = LATER_SENSE.match(text, start, end)
    last = unit.spans[-1][2] if unit.spans else ""
    if last == "etym" and len(unit.spans) > 1 and unit.spans[-2][2] == "gloss":
        # "2. Adj. (corrup. of «farāwān») Much, great": the remark stands between class and meaning
        before = unit.spans[-2]
        if ONLY_LABEL.fullmatch(text, before[0], before[1]):
            m = re.compile(r"[ ,]*").match(text, start)
            stop = _meaning_end(text, words, m.end(), end)
            unit.gloss = unit.gloss + " " + squeeze(text[m.end():stop]).strip()
            unit.spans += [(start, m.end(), "text")] if m.end() > start else []
            unit.spans.append((m.end(), stop, "gloss"))
            if stop < end:
                unit.spans.append((stop, end, "text"))
            return
    if m and (FEMALE.match(text, m.end()) and text.startswith(("(Fem", "(fem", "verb"), _last_form(unit))
              or m["tie"] == "" and last in ("see", "written")):
        m = None
    if m:
        if m.end() > start:
            unit.spans.append((start, m.end(), "text"))
        stop = _meaning_end(text, words, m.end(), end)
        unit.gloss = (unit.gloss.rstrip(" ;,") + " " + squeeze(text[m.end():stop]).strip()).strip()
        unit.spans.append((m.end(), stop, "gloss"))
        start = stop
    if start < end:
        unit.spans.append((start, end, "text"))


ONLY_LABEL = re.compile(r"[ .;,]*(?:\d\. ?)?" + LABEL + r"[., ]*(?:" + CLASS + r")?[ .,]*", re.I)
FEMALE = re.compile(r"(?:\d\. |(?:and|or|as|[Aa]lso) )*" + SF)


def _last_form(unit: Unit) -> int:
    """Where the form begins that was read last; the length of the text would do for none."""
    kinds = [(s, kind) for s, _, kind in unit.spans if kind != "text"]
    return kinds[-1][0] if kinds and kinds[-1][1] == "form" else 1 << 30


CLAUSE = re.compile(r"(?:[^.;(]|\.(?= (?:also )?of\b)|\((?:[^()]|\([^()]*\))*\)|\()*(?:[.;]+|$)")


def _meaning_end(text: str, words, pos: int, stop: int) -> int:
    """The meaning stops where a clause quotes Pashto words, unless the clause opens a sense."""
    at = pos
    opening = True
    while at < stop:
        m = CLAUSE.match(text, at, stop)
        if not m or m.end() == at:
            break
        clause = m[0]
        quoted = any(words[int(n)][0] for n in re.findall(r"«(\d+)»", ETYM.sub("", clause)))
        if quoted and (not opening or re.match(r"[ ,;.]*(?:«|\(?(?:as|or|also|thus)\b)", clause, re.I)):
            return at
        opening = bool(re.fullmatch(r"\s*\d+\.+", clause))
        at = m.end()
        while at < stop and text[at] == " ":
            at += 1
    return stop
