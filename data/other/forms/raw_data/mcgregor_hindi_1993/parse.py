"""Read DSAL's articles of McGregor's Hindi dictionary into words, labels, senses, phrases and compounds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from labels import SUBJECT as FIELDS

SPACE = re.compile(r"\s+")
HEAD = re.compile(r"<hw>\s*(?:<sp>(?P<hom>[^<]*)</sp>)?\s*<deva>(?P<deva>.*?)</deva>\s*,?\s*<tran>(?P<tran>.*?)</tran>\s*</hw>(?P<body>.*)", re.S)
TOKEN = re.compile(r"<shw>.*?</shw>|<deva>.*?</deva>|<i>.*?</i>|<sp>.*?</sp>|<def>|\[|\]|[^<\[\]]+|<[^>]*>", re.S)


@dataclass
class Sense:
    labels: list[str] = field(default_factory=list)
    text: str = ""                                    # the definition, still with DSAL's tags
    origin: str = ""                                  # an etymology that belongs to this sense alone
    doubt: bool = False                               # ‹? a kite›
    examples: list[str] = field(default_factory=list)
    number: int = 0                                   # as printed


@dataclass
class Word:
    """The headword of an article, or a phrase, compound or derived word inside it."""

    printed: str                                      # what stands in <shw>, or the headword's Devanagari
    origin: str = ""                                  # inside the square brackets
    labels: list[str] = field(default_factory=list)
    said: str = ""                                    # between slashes
    senses: list[Sense] = field(default_factory=list)
    lead: Sense | None = None                         # what stands before the first number: ‹the thigh and leg: 1. the body›
    section: str = "head"                             # head, use (after —), compound (after –)


@dataclass
class Article:
    page: int
    entry: int
    hom: str
    deva: str
    tran: str
    head: Word
    subs: list[Word]


HINDI = re.compile(r"(?:<deva>[^<]*</deva>|\((?:U|reg|Brbh|Av)\.\)|(?:, |\()or\b|[~˚°\s()\-–=/?!]|\.\.\.|<i>[^<]*</i>-?(?=,|\s*<deva>))+")


def hindi(text: str) -> int:
    """How far the Hindi words at the beginning of ``text`` go."""
    m = HINDI.match(text)
    return len(re.sub(r"[\s(]+$", "", m.group())) if m else 0


def close(body: str) -> str:
    """``body`` with the </shw> that DSAL sometimes forgets, after the Hindi words."""
    out = []
    for piece in re.split(r"(?=<shw>)", body):
        if piece.startswith("<shw>") and "</shw>" not in piece:
            end = 5 + hindi(piece[5:])
            piece = piece[:end] + "</shw>" + piece[end:]
        piece = re.sub(r"\s+(=[^=]*)</shw>", r"</shw>, \1", piece, count=1)                                 # ‹~ रखना = ~ धरना›
        piece = re.sub(r"\s*((?:<i>\s*)?(?:Pl|HŚS)\b[^<>]*(?:</i>\.?)?|\(U\.\))\s*</shw>", r"</shw>, \1", piece, count=1)
        out.append(piece)
    return "".join(out)


def split_body(body: str) -> list[tuple[str, str]]:
    """(section, text) for the head and for each <shw>, in their order."""
    body = SPACE.sub(" ", body.replace("</span>", "")).strip()
    body = close(body)
    parts, section, start = [], "head", 0
    marks = list(re.finditer(r"\s*([—–])\s*(?=<shw>)|(?=<shw>)", body))
    out, last, kind = [], 0, "head"
    for m in marks:
        if m.start() < last:
            continue
        piece = body[last:m.start()]
        if piece.strip() or last == 0:
            out.append((kind, piece.strip()))
        if m.group(1):
            kind = {"—": "use", "–": "compound"}[m.group(1)]
        elif kind == "head":
            kind = "use"
        last = m.end()
    out.append((kind, body[last:].strip()))
    return [x for x in out if x[1] or x[0] == "head"]


# ----------------------------------------------------------------- labels
CLASS = r"m\.|f\.|exclam\.|interrog\.(?: part\.)?|noun and adj\. formant\.|prefix and adv\.|noun formant\.?|(?:(?:sg|pl|obl|dir)\. )+base\.|base\.(?= (?:see|this|that|the one)\b)|adj\.|adv\.|v\.\s?i\.|v\.\s?t\.|v\.|ppn\.|prep\.|conj\.|interj\.|pron\.|num\.|pref\.|prefix\.|suffix|suff\.|formant|part\.|enclitic|encl\.|abs\.|imp\.|pl\.|sg\.|obl\.|inv\.|dimin\.|voc\.|perf\.|imperf\.|fut\.|inf\.|dir\.|loc\.|instr\.|abl\.|gen\.|acc\.|dat\.|n\.|neut\.|caus\.|pass\.|refl\.|rel\.|interr\.|indef\.|dem\.|def\.|hon\.|neg\.|subj\.-pres\.|subj\.|1st|2nd|3rd|pers\.|dep\. auxil\.|auxil\.|aux\.|emphat\.|prop\. n\.|pr\. n\."
AREA = r"[Rr]eg\.(?:\s?\((?=[?EWNSBRP])[^()]{1,30}\))?|chiefly U\.|U\.|E\.\s?H\.|\((?:E|W|N|S)\.\)|[EWNS]\.(?= (?:[a-z(=]|<def>|$))|Brbh\.|Av\.|S\.H\.|Raj\.|Panj\.|KhB\.|Bihar\."
STYLE = r"(?:usu|often)\. ?inverted\.|arch\.|colloq\.|euphem\.|euph\.|iron\.|joc\.|obs\.|pej\.|pronun\. var\.|sl\.|vulg\.|poet\.|fig\.|corr\.|usu\.|esp\.|metr\.|neol\.|pop\.|incorr\.|freq\.|in comp\.|hon\.|19c\.|20c\.|transf\.|trans\.|rhetor\.|metath\."
SUBJECT = r"(?:mythol|hind|[Mm]usl|gram|math|mus|mil|ling|philos|chem|hist|astron|astrol|med|pros|[Nn]aut|pol|arith|isl|athl|archit|phys|geom|geog|rhet|bot|zool)\."
OTHERS = r"\((?:m|f|n|adj|adv)\.,? ?(?:<i>)?\s*(?:Pl|HŚS)\.?\s*(?:</i>)?\.?\)\.?|\((?:<i>)?\s*(?:Pl|HŚS)\.?\s*(?:</i>)?\.?,? ?(?:m|f|n|adj|adv)\.\)\.?"                     # ‹f. (m., Pl.)›: masculine in Platts
ASKS = r"(?:<deva>[^<]*</deva>|\{[^}]*\}|<i>[^<]*</i>|neg\.|pl\.)"
WITH = rf"\((?:esp\. |usu\. |often )?w\. {ASKS}(?:,? (?:or|and) {ASKS}|, {ASKS})*\.?\)\.?|w\. {ASKS}(?:,? or {ASKS}|, {ASKS})*\."            # ‹w. के.›
CITED = r"<i>\s*(?:Pl|HŚS|HSS|HŚŚ|HṢS)\.?(?:[\s,]*(?:Pl|HŚS|HSS|HŚŚ|HṢS))?\.?\s*</i>\.?(?:\s*\(<i>\s*HŚS\.?\s*</i>\)\.?)?"
NAMES = "|".join([*FIELDS, "sl", "Pl", "HŚS"])
FIELD = rf"<i>\s*(?i:{NAMES})\.?(?:,? (?i:{NAMES})\.?)?\s*</i>\.?"
JOIN = r"[\s,;:]+|&|\band\b|\bor\b|/"
ONE = rf"(?:\(\?\)|prov\.|m\.(?=f\.|pl\.)|f\.(?=pl\.)|(?:\? ?|(?:also|often|chiefly|sometimes) )?(?:{CLASS}|{AREA}|{STYLE}|{SUBJECT})(?![\w])|{FIELD}|{CITED})"
GROUP = rf"\((?:(?:also|often|in|as|sometimes|chiefly|and|or|&)\s+|w\. {ASKS}\.?|{ONE}[\s,;]*|\? )+\)\.?"                                  # ‹(esp. pl.)›, ‹(m., poet.)›
LABEL = re.compile(rf"(?:{CITED}|{OTHERS}|{WITH}|{GROUP}|{ONE})")


def take_labels(text: str) -> tuple[list[str], str]:
    """The abbreviations at the beginning of ``text`` and what follows them."""
    labels, rest = [], text
    while True:
        m = re.match(rf"(?:{JOIN})*", rest)
        after = rest[m.end():]
        n = LABEL.match(after)
        if not n:
            rest = rest if not labels else after if not m.group().strip(" ,;:") else rest
            while labels and labels[-1] in ("esp.", "usu.", "freq."):              # ‹esp. a title›
                rest = f"{labels.pop()} {rest}"
            return labels, rest
        labels.append(n.group())
        rest = after[n.end():]


def own_labels(text: str) -> tuple[list[str], str]:
    """``take_labels`` for a whole meaning: the last label is the meaning itself where nothing follows it, ‹m. iron.›."""
    labels, rest = take_labels(text)
    if labels and labels[-1] in ("arch.", "fig.", "iron.", "prop.") and not rest.strip(" .,;"):
        rest = labels.pop()
    return labels, rest


SAID = re.compile(r"^[\s,;.]*(?:usu\.\s*|often\s+|var\.\s*(?:(?:\(U\.\)|reg\.)\s*)?)?/([^/<>]{1,40}(?:/, /[^/<>]{1,40}){0,2})/")


def cut_senses(text: str) -> tuple[str, list[tuple[int, str]]]:
    """What stands before ‹1.›, and the pieces ‹1. … 2. …›: DSAL puts <def> before the numbers, but also before a number inside a sense."""
    out, last, lead = [], 0, ""
    for piece in re.split(r"<def>", text):
        m = re.match(r"\s*(?:<sp>\s*\*\s*</sp>|\*)?\s*(\d+)\s*([.,])?\s*", piece)
        if m and not last and out and re.search(r"(?:=|\bsee\b|\bcf\.|~)[^;.:]*,\s*$", re.sub("<[^>]*>", "", out[-1][1])):       # ‹= ~ बाँधना, 1.›
            m = None
        if m and (m[2] == "." or int(m[1]) == last + 1) and not (out and re.search(r"[({]\s*[^)}]*$|, *$", re.sub("<[^>]*>", "", out[-1][1])) and int(m[1]) != last + 1):
            if len(out) == 1 and not last and int(m[1]) == 1:
                lead = out.pop()[1]
            out.append((int(m[1]), piece[m.end():]))
            last = int(m[1])
        elif out:
            out[-1] = (out[-1][0], out[-1][1] + piece)
        else:
            out.append((0, piece))
    return lead, out


def read_word(printed: str, text: str, section: str) -> Word:
    printed, text = printed.strip(), text.strip()
    if printed.count("(") > printed.count(")") and re.match(r"\s*\)", text):
        printed, text = printed + ")", re.sub(r"^\s*\)[\s,]*", "", text)
    m = re.match(r"\s*(\((?:<deva>[^<>()]*</deva>|or\b|[\s,])+\))\s*,?\s*", text)
    if m and section != "head" and re.search("ना(?:</deva>)?$", printed):       # ‹~ लगाना› (में), to patch
        printed, text = f"{printed} {m[1]}", text[m.end():]
    m = re.match(r"\s*([?!])(?!\w)", text)
    if m and section != "head":                       # ‹साँच को ~ क्या›? what has truth to fear …
        printed, text = printed + m[1], text[m.end():]
    word = Word(printed, section=section)
    m = re.match(r"^\s*,?\s*\[", text)
    if m:                                             # the bracket, which can hold brackets
        depth, i = 0, m.end() - 1
        for i in range(m.end() - 1, len(text)):
            depth += {"[": 1, "]": -1}.get(text[i], 0)
            if not depth:
                break
        word.origin, text = text[m.end():i].strip(), text[i + 1:]
    text = re.sub(r"^[\s,.;]+", "", text)
    word.labels, text = own_labels(text)
    m = SAID.match(text)
    if m:
        word.said, text = m.group(1).strip().replace("/, /", ", "), text[m.end():]
        more, text = take_labels(text)
        word.labels += more
    text = re.sub(r"^[\s,.;]+", "", text)
    lead, pieces = cut_senses(text)
    if lead.strip(" .,;:"):
        word.lead = sense(lead)
        word.labels += word.lead.labels
        word.origin = word.origin or word.lead.origin
        word.lead.labels = []
        if not word.lead.text.strip(" .,;:"):
            word.lead = None
    for number, piece in pieces:
        if piece.strip(" .,;"):
            word.senses.append(sense(piece))
            word.senses[-1].number = number
    if not word.origin and len(word.senses) == 1 and "(in the sense" not in word.senses[0].origin:        # ‹, f. [P. kargah] a loom›
        word.origin, word.senses[0].origin = word.senses[0].origin, ""
    return word


EXAMPLE = re.compile(r"(?<=[.!?;:)])\s+(?=(?:<deva>|~|˚))")
OPEN = re.compile(r"(?:\b(?:cf|s\.v|e\.g|esp|i\.e|incl|usu|sc|w|viz)\.?|\b(?:see|or|and|of|with|also|by|to)|=|,)\s*$")


INSIDE = re.compile(r"\s*\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\s*")
OWN = re.compile(r"[\s,.;]*\[([^\[\]]*(?:\[[^\[\]]*\][^\[\]]*)*)\][\s,.]*")


def sense(text: str) -> Sense:
    """The labels and the definition; an example begins with Hindi after a full stop: ‹plan. पंचवर्षीय ~, five-year plan›."""
    labels, rest, origin, doubt = [], text.strip(), "", False
    while True:                                       # labels can stand before the bracket, after it, or both
        more, rest = own_labels(rest)
        labels += more
        m = re.match(r"[\s,.;]*\?{1,2}\s+(?=\S)", rest)
        if m and not doubt:
            doubt, rest = True, rest[m.end():]
            continue
        m = OWN.match(rest)
        if not m or origin:
            break
        origin, rest = m[1].strip(), rest[m.end():]
    parts = EXAMPLE.split(rest)
    whole = [parts[0]]
    for part in parts[1:]:
        before = re.sub(r"<[^>]*>", "", whole[-1])
        if before.count("(") > before.count(")") or OPEN.search(before) or whole[-1].endswith(";") and len(whole) == 1 or not HINDI.match(part).group().strip() or whole[-1].endswith(")") and HINDI.fullmatch(whole[-1].strip()):
            whole[-1] += " " + part
        else:
            whole.append(part)
    text = whole[0].strip()
    inside = INSIDE.search(text)
    if inside and not origin:
        after = re.sub(r"^(?:<i>)?(?:iron|reg|prov)[.](?:</i>)?,? *", "", text[inside.end():].strip(" ,.;"))
        part = after and not after.startswith(")") and re.search("[a-z]", re.sub("<deva>.*?</deva>|<[^>]*>", "", text[:inside.start()]))
        origin, text = inside[1].strip() + (f" (in the sense ‘{after}’)" if part else ""), INSIDE.sub(" ", text, count=1)        # ‹silk cloth; [← B. pāṭ] reg. jute›: the origin of one meaning
    return Sense(labels, re.sub(r"\s+(?=[,.;:])|(?<=\s)\s+", "", text).strip(), origin, doubt, [x.strip() for x in whole[1:]])


def example(text: str) -> Word:
    """An example inside a sense, as a phrase of its own."""
    end = hindi(text)
    return read_word(text[:end].strip(" ,"), text[end:], "example")


def read(page: int, entry: int, html: str) -> Article | None:
    m = HEAD.match(html.strip())
    if not m:
        return None
    parts = split_body(m["body"])
    head = read_word(m["deva"], parts[0][1] if parts and parts[0][0] == "head" else "", "head")
    subs, examples = [], []
    for kind, text in parts[1:]:
        n = re.match(r"<shw>(.*?)</shw>(.*)", text, re.S)
        assert n, (page, entry, text[:80])
        printed = re.sub(r"^<sp>\d</sp>\s*", "", n.group(1).strip())                         # ‹¹कामदार … ²कामदार›: two compounds spelt alike
        subs.append(read_word(re.sub(rf"^(?:-\s*)?<deva>-?\s*(?={re.escape(m['deva'].strip('- ')[:2])}|[^<]*~)", "<deva>", printed), n.group(2), kind))    # ‹– -आटा-दाल›: a dash typed twice
    for owner in [head, *subs]:
        for one in owner.senses:
            examples += [example(x) for x in one.examples]
    return Article(page, entry, m["hom"] or "", m["deva"], m["tran"], head, subs + examples)
