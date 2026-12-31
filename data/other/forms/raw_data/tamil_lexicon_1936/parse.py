"""Take one article of the Tamil Lexicon apart.

``mark`` turns DSAL's HTML into one plain string in which ‹…› is Tamil script, _…_ italics and ^…^
small capitals; none of these signs occurs in the book's text. An article then reads

    , _n_. < ‹அகம்¹› +. [M. _akatti_.] 1. (Mus.) Meaning; ‹Tamil definition. quotation› (‹source›, 12). _Loc_. 2. …

that is: word class, origin, cognates in square brackets, and numbered meanings. The parts come in
any order at the start, and a dash with another word class opens a further section.
"""

from __future__ import annotations

import html as _html
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- the marked string

_TAG = re.compile(r"<(tam|i|smallcap)>|</(tam|i|smallcap)>|<(\?)>|<[^<>]{1,40}>")
_MARK = {"tam": ("‹", "›"), "i": ("_", "_"), "smallcap": ("^", "^")}


def mark(source: str) -> str:
    """HTML -> marked string. Where tags are nested, Tamil wins over small capitals and these over italics."""
    source = source.replace("</tam<tam>", "</tam><tam>")
    pieces: list[tuple[str, str]] = []
    stack: list[str] = []

    def add(text: str) -> None:
        if text:
            kind = next((k for k in ("tam", "smallcap", "i") if k in stack), "")
            text = _html.unescape(text)
            if pieces and pieces[-1][0] == kind:
                pieces[-1] = (kind, pieces[-1][1] + text)
            else:
                pieces.append((kind, text))

    position = 0
    for found in _TAG.finditer(source):
        add(source[position:found.start()])
        position = found.end()
        if found[1]:
            stack.append(found[1])
        elif found[2] and found[2] in stack:
            del stack[len(stack) - 1 - stack[::-1].index(found[2])]
        elif found[3]:
            add("⟨?⟩")
    add(source[position:])
    return "".join("{}{}{}".format(*(_MARK[kind][0], text, _MARK[kind][1]) if kind else ("", text, "")) for kind, text in pieces)


# ---------------------------------------------------------------- the headword

_RAISED = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
_NUMBER = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]+")


@dataclass
class Headword:
    tamil: str  # root of a verb, without the ending, homonym number and hyphens
    roman: str  # as printed, with the hyphens between the parts of a compound
    number: int = 0  # raised number of a homonym
    ending: str = ""  # தல் or த்தல் of a verb
    glide: str = ""  # அரள்(ளு)-தல், வா[வரு]-தல்
    full: str = ""  # கள்-தல் [கட்டல்]


def headword(source: str) -> Headword:
    """Read what stands inside <hw>…</hw>."""
    printed = re.search(r"<t>(.*?)</t>", source)
    roman = re.sub(r"<[^>]+>|\s+$|^\s+", "", printed[1]) if printed else ""
    text = re.sub(r"<t>.*?</t>|\(before a vowel <tam>[^<]*</tam>\)|<\?>\s?|</?tam>", "", source)
    text = re.sub(r"\s+", " ", text).strip()
    number = _NUMBER.search(text)
    text = _NUMBER.sub("", text).strip()
    full = re.search(r"\s*\[([^\]]*)\]\s*$", text)
    if full and ("-" in text[:full.start()] or len(full[1]) > 3):
        text = text[:full.start()].strip()
    else:
        full = None
    verb = re.match(r"^(.*?)[-\s]*(?:\((\S{1,3}?)-?\)|\[([^\]]{1,6})\])?\s*-?\s*(த்?\s*-?த?\[?.?\]?ல்)-?$", text)
    ending = glide = ""
    if verb and (roman.rstrip(".,").endswith("-") or re.search(r"-\s*(?:த்)?\s*-?தல்$", text)):
        text, glide, ending = verb[1].strip(" -"), verb[2] or verb[3] or "", re.sub(r"\[.*?\]|[\s-]", "", verb[4])
    text = re.sub(r"^(\S+?)\[(?:ட்|ற்|ட|ற|டி|றி|டு|று)\](.+)$", r"\1\2", text)  # ஆள்தி[டி]ட்டம்
    return Headword(
        re.sub(r"[-\s]", "", text),
        re.sub(r"\s+", "", roman).strip("-.,"),
        int(number[0].translate(_RAISED)) if number else 0,
        ending,
        glide,
        full[1].strip() if full else "",
    )


# ---------------------------------------------------------------- word classes

_CLASS_WORD = (
    r"(?:n|v|tr|intr|adj|adv|int|part|pron|conj|prep|ind|indecl|pple|pref|suff|imp|opt|fin|rel|vbl|aux|caus|p|pr|pl|neg|"
    r"aav|interrog|inter|demonstr?|impers|appel|n\. part|pr\. n|p\.n)"
)
CLASS = re.compile(
    r"\s*[,.]?\s*(?:prob\. )?(\d{{1,2}})?\s*_((?:\d{{1,2}}\s*(?:(?:&|and|,)\s*(?:\(mod\.\) )?\d{{1,2}}\.?)?\s*)?{0}(?![a-z])\.?(?:\s*(?:&|and)?\s*{0}(?![a-z])\.?)*(?: Loc| Colloq| Tinn| Vul)?(?: (?:in)?tr)?)_\s*\.?\s*".format(_CLASS_WORD)
)
SECTION = re.compile(r"\s*[—–-]{{1,2}}\s*_((?:\d{{1,2}}(?:\s*(?:&|and|,)\s*\d{{1,2}})?\s*)?{0}(?![a-z])\.?(?:\s*(?:&|and)?\s*{0}(?![a-z])\.?)*)_\s*\.?\s*".format(_CLASS_WORD))
VOICE = re.compile(r"(?:&\s*)?_((?:in)?tr\.?(?: ?& ?(?:in)?tr\.?)?|n|caus)\.?_\.?\s*")

# ---------------------------------------------------------------- labels of usage

# Printed label (or DSAL's misspelling of it) -> label used here.
LABELS = {
    "Loc": "Loc", "Colloq": "Colloq", "Collaq": "Colloq", "Coḻloq": "Colloq", "Mod": "Mod", "Vul": "Vul", "Vui": "Vul", "Obscene": "Vul",
    "Slang": "Slang", "Cant": "Cant", "Prov": "Prov", "Pro": "Prov", "Nurs": "Nurs", "Child": "Nurs", "Obs": "Obs",
    "Brāh": "Brāh", "Brah": "Brāh", "Brȧh": "Brāh", "Smārta": "Smārta", "Vaiṣṇ": "Vaiṣṇ", "Vaisn": "Vaiṣṇ", "Vaiṣ": "Vaiṣṇ", "Šaiva": "Šaiva",
    "Chr": "Chr", "R. C": "R. C", "R.C": "R. C", "Bible": "Bible", "Muham": "Muham", "Mercant": "Mercant", "Mil": "Mil", "Naut": "Naut",
    "Weav": "Weav", "Oilmonger": "Oilmonger", "Parav": "Parav", "Paṟav": "Parav", "Paṟava": "Parav", "Parava": "Parav",
    "Pariah": "Paṟaiya", "Paṟiah": "Paṟaiya", "Ādidrāviḍa": "Paṟaiya", "Vaḷḷuva": "Vaḷḷuva", "Villi": "Villi", "Kaḷḷar": "Kaḷḷar",
    "Maṟavar": "Maṟavar", "Kuṟava": "Kuṟava", "Kāṭar": "Kāṭar", "Kaṭār": "Kāṭar", "Irular": "Iruḷar", "Iruḷar": "Iruḷar", "Pulaiya": "Pulaiya",
    "Kōmuṭṭi": "Kōmuṭṭi", "Cempaṭava": "Cempaṭava", "Nāṭ. Cheṭṭi": "Nāṭ. Cheṭṭi", "Nāṭ. cheṭṭi": "Nāṭ. Cheṭṭi", "Naṭ. Cheṭṭi": "Nāṭ. Cheṭṭi",
    "Nat. Chetti": "Nāṭ. Cheṭṭi", "Nāṭ": "Nāṭ. Cheṭṭi", "Cheṭṭi": "Nāṭ. Cheṭṭi", "Chetti": "Nāṭ. Cheṭṭi", "Ceṭṭi": "Nāṭ. Cheṭṭi",
    "Madr": "Madr", "Mad": "Madr", "Md": "Madr", "Madu": "Madu", "Tinn": "Tinn", "Tn": "Tinn", "Tj": "Tj", "Tp": "Tp", "Tr": "Tp", "Cm": "Coim",
    "Coim": "Coim", "Sm": "Sm", "Rd": "Rd", "Pudu": "Pudu", "Pd": "Pudu", "C. N": "C. N", "C.N": "C. N", "N. A": "N. A", "N.A": "N. A",
    "S. A": "S. A", "S.A": "S. A", "Cg": "Cg", "Ct": "Ct", "Cd": "Cd", "Nāñ": "Nāñ", "Nañ": "Nāñ", "Nān̄": "Nāñ", "Nān": "Nāñ", "Nan": "Nāñ",
    "Kodai": "Kodai", "Kōḍai": "Kodai", "Koḍai": "Kodai", "Āṉaimalai": "Āṉaimalai", "Tranquebar": "Tranquebar", "Pond": "Pond", "pond": "Pond",
    "Fr. In": "Fr. In", "Fr.In": "Fr. In", "Trav": "Trav", "Ceylon": "Ceylon", "Mahārāṣṭra": "Mahārāṣṭra", "North": "North", "South": "South",
}
_LABEL = "(?:" + "|".join(sorted((re.escape(label) for label in LABELS), key=len, reverse=True)) + ")"
_SPLIT = re.compile(rf"\s*({_LABEL}|(?:in)?tr|v|n|adv|adj|int)(?![^\W\d_])\s*(?:\.|&|,|and\b)*")


def labels(italic: str) -> tuple[list[str], list[str]] | None:
    """(usage labels, word classes) of an italic note such as "Loc. tr", or None if it is something else."""
    usage, classes, i = [], [], 0
    while i < len(italic.rstrip(" .")):
        found = _SPLIT.match(italic, i)
        if not found or not found.end() > i:
            return None
        if found[1] in LABELS:
            usage.append(LABELS[found[1]])
        else:
            classes.append(found[1])
        i = found.end()
    return usage, classes


# ---------------------------------------------------------------- languages named in origins and cognates

LANGUAGES = {
    "Arab": "Arabic", "Bur": "Burmese", "Braz": "Brazilian", "Bra": "Brahui", "Chin": "Chinese", "Chi": "Chinese", "Co": "Coorg",
    "Dut": "Dutch", "Dutch": "Dutch", "E": "English", "F": "French", "Fr": "French", "G": "Gondi", "Ger": "German", "Gk": "Greek",
    "Gr": "Greek", "Guj": "Gujarati", "Heb": "Hebrew", "Hind": "Hindustani", "Hindi": "Hindi", "It": "Italian", "Japanese": "Japanese",
    "Javan": "Javanese", "K": "Kannada", "Konkan": "Konkani", "Kur": "Kurukh", "Lat": "Latin", "L": "Latin", "M": "Malayalam",
    "Mahr": "Marathi", "Malay": "Malay", "Mhr": "Marathi", "O. K": "Old Kannada", "O.K": "Old Kannada", "Pers": "Persian",
    "Persn": "Persian", "Person": "Persian", "Pkt": "Prakrit", "Pali": "Pali", "Pāli": "Pali", "Pāḷi": "Pali", "Port": "Portuguese",
    "S": "Sanskrit", "Sinh": "Sinhala", "Skt": "Sanskrit", "Sp": "Spanish", "Span": "Spanish", "Spt": "Spanish", "Syr": "Syriac",
    "T": "Telugu", "Tib": "Tibetan", "Tu": "Tulu", "Turk": "Turkish", "U": "Urdu", "Vēdic": "Sanskrit",
}
LANG = "(?:" + "|".join(sorted(map(re.escape, LANGUAGES), key=len, reverse=True)) + ")"

# ---------------------------------------------------------------- origin and cognates

_ETYMON = re.compile(r"‹[^›]*›|_[^_]*_")
_KIND = re.compile(
    r"(?:Caus|Fem|Redupl|Corr|Dial\. var|Dial|Var|Neg|Pl|Sing|Imp|Onom|Intens|Dim|Hon|Contr|Abbr|Metath|Pple|Masc|Obl|Voc|Pers|Vbl|Intr|Tr)"
    r"(?:\.(?=\s*(?:of\b|\+|‹|_|\(|;|,|and\b|var\.|corr\.|\d+\.|\[|[A-Z]|$))|(?=\s+of\b))|Onom\.(?=\s*expr\.)|Vulg?\.(?=\s*(?:for|of)\b)"
)
_OPEN = re.compile(
    r"<|prob\b|perh\b|cf\b|id\.|caus\.|fem\.|redupl\.|corr\.|onom\.|dial\. var\.|var\. of|imp\. of|pl\. of|neg\. of|a corr\.|dim\. of|hon\. of|Vulg?\. for"
)
_BARE = re.compile(r"(?:‹[^›]*›|_[a-zāīūēōṭḍṇṅñśšṣṛḷḻṟṉ][^_]*_)\s*(?:\+|neg\.|\.\s*(?:See\b|\d+\.|[A-ZŠ]))")
_JOINED = re.compile(r"(?:‹[^›]*›|_[^_]*_)\s*(?:\+|neg\.|\.?\s*(?:See\b|cf\.|\d+\.|[A-ZŠ(\[—]|_(?:in)?tr))")
_LANGUAGE = re.compile(rf"(?!Person\b(?!\.?\s*_)){LANG}\b(?!;)\.?(?=[\s,;+_‹&)]*(?:_|‹|'|and\b|&|\+|or\b|id\.|{LANG}\b\.?\s*(?:_|‹|and|&|,|{LANG}\b)))")
_DONOR = re.compile(rf"{LANG}\.(?=\s+(?:[A-ZŠ(\[]|\d))")  # "< E. Orange": the English word is the meaning
_ID = re.compile(r"id\b\.?")
_WORD = re.compile(r"[a-zàâāīūēōṭḍṇṅñśšṣṛḷḻṟṉ]+\.?")
_COGNATES = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\s*\.?\s*")
_COGNATE_HEAD = re.compile(rf"\s*(?:\d+(?:\s*(?:to|and|,|-|–|&)\s*\d+)*\s*)?(?:cf\.\s*|_|^)?\s*{LANG}\b")


def closing(text: str, start: int) -> int:
    """Index after the bracket that closes the one at ``start``."""
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "(") - (text[i] == ")")
        if depth == 0:
            return i + 1
    return len(text)


def _origin(text: str) -> int:
    """Length of the origin note at the start of ``text``.

    It runs until a meaning starts (capital letter, number, bracket, label). An etymon has to be joined
    to the one before by a sign or a small word; one that is not opens the meaning ("< id. _Aṅkōla_ bark").
    """
    if text.startswith("Expr") or not (_OPEN.match(text) or _KIND.match(text) or _BARE.match(text)):
        return 0
    i, joined = 0, True
    while i < len(text):
        letter = text[i]
        if letter == "'" and re.match(r"[A-ZŠ]", text[i + 1:]):
            break
        if letter in " ?'-:/":
            i += 1
        elif letter in "<+,;&=":
            i, joined = i + 1, True
        elif letter == ".":
            i += 1
            rest = text[i:].lstrip()
            if rest[:1] in "_‹" and rest:  # "+. _astra_. Missile": the etymon stands after the full stop
                joined = text[:i].rstrip(". ").endswith("+") and bool(_JOINED.match(rest))
        elif found := _ETYMON.match(text, i):
            if not joined or (letter == "_" and labels(found[0][1:-1]) and not text[:i].rstrip().endswith("<")):  # "< _Šaiva_ +."
                break
            i, joined = found.end(), False
        elif letter == "(":
            end = closing(text, i)
            inner = text[i + 1:end - 1]
            etymological = "+" in inner or "<" in inner or re.match(rf"\s*=|[a-zāīūēō]|{LANG}\b\.?\s*(?:_|‹)", inner)
            if not etymological or re.fullmatch(r"[ivxlc]+[^a-z]*", inner):
                break
            i, joined = end, False
        elif found := _LANGUAGE.match(text, i) or (re.search(r"[<+]\s*$", text[:i]) and _DONOR.match(text, i)):
            i, joined = found.end(), True
        elif (found := _KIND.match(text, i)) and (i == 0 or re.match(r"\s*(?:of\b|var\.)", text[found.end():])):
            i, joined = found.end(), True
            if found[0].startswith("Onom") and re.match(r"\s*(?:expr\b|\(|[A-Z])", text[i:]):
                break
        elif found := _ID.match(text, i):
            i, joined = found.end(), False
        elif found := _WORD.match(text, i):
            i, joined = found.end(), True
            if found[0] == "onom." and re.match(r"\s*expr\b", text[i:]):
                break
        else:
            break
    return i


@dataclass
class Head:
    origin: str = ""
    cognates: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    usage: list[str] = field(default_factory=list)  # labels before the first meaning hold for all


_BEFORE = re.compile(r"(\((?:[^()]|\([^()]*\))*\))[\s.,]*(?=_(?:n|v|tr|intr|adj|adv|pron)\b[^_]*_|<|prob\.)")


def heads(text: str, classes: bool = False) -> tuple[Head, str]:
    """Origin, cognates and word class at the start of an article, a section or a meaning, in any order."""
    head, origins, held = Head(), [], ""
    for _ in range(9):
        text = text.lstrip(" .") if classes else text.lstrip()
        if classes and not held and (found := _BEFORE.match(text)):  # "(^W^.) _tr_. To …", "(‹ஆட்டை› in comp.) _n_. < …"
            held, text = found[1] + " ", text[found.end():]
        elif found := re.match(r"\(_([^_()]*)_\s*\.?\)\s*\.?\s*", text):  # "(_Colloq_.)"
            if not (named := labels(found[1])):
                break
            head.usage += named[0]
            text = text[found.end():]
            continue
        if classes and (found := CLASS.match(text)):
            head.classes.append(" ".join(filter(None, (found[1], found[2]))))
            text = text[found.end():]
        elif (found := _COGNATES.match(text)) and _COGNATE_HEAD.match(found[1]):
            head.cognates.append(found[1].strip())
            text = text[found.end():]
        elif found := VOICE.match(text):
            head.classes.append(found[1])
            text = text[found.end():]
        elif (found := re.match(r"_([^_]*)_\s*\.?\s*", text)) and (named := labels(found[1])):
            head.usage += named[0]
            head.classes += named[1]
            text = text[found.end():]
        else:
            if origins and (origins[-1].lower().endswith("onom.") or not _OPEN.match(text)):
                break
            end = _origin(text)
            if not end:
                break
            origins.append(text[:end].strip())
            text = text[end:]
    head.origin = " ".join(origins)
    return head, (held + text).strip()


# ---------------------------------------------------------------- meanings

def _mask(text: str) -> str:
    """``text`` with Tamil, italics and brackets blanked out, so that numbers inside them are not seen."""
    out, depth, quote = list(text), 0, None
    for i, letter in enumerate(text):
        if quote:
            if letter == quote:
                quote = None
            else:
                out[i] = "\0"
        elif letter in "‹_^":
            quote = "›" if letter == "‹" else letter
        elif letter == "(":
            depth += 1
            out[i] = "\1"
        elif letter == ")":
            depth = max(0, depth - 1)
            out[i] = "\1" if depth else ")"
        elif depth:
            out[i] = "\1"
    return "".join(out)


_START = re.compile(r"\s*(?:[A-ZŠŚĀĪŪĒŌÇÉṚṢṬḌ('\"\[_‹<½¼¾=+\d^—-]|prob\b|perh\b|cf\b|id\.|e\. ?g\.|onom\b|q\. ?v|\x01)")


def _find_number(number: int, masked: str, position: int) -> re.Match | None:
    for found in re.compile(rf"(?:^|(?<=[.)›_?!\];:^\x01,]))[\s-]*{number}(?:[.,]|\s(?=[A-ZŠ]))(?!\d)").finditer(masked, position):
        if not _START.match(masked, found.end()):
            continue
        # "See ‹X›, 1. ‹quotation›": the number belongs to the reference
        if number == 1 and found.start() and re.match(r"\s*[‹(\x01]", masked[found.end():]) and re.search(r"[›,]\s*$", masked[:found.start()]):
            continue
        # "‹மகாபூதம்› 5, ‹தன்மாத்திரை› 5, …": a figure of the Tamil definition
        if masked.startswith(",", found.end() - 1) and re.match(r"\s*‹", masked[found.end():]):
            continue
        # "See ‹X›, 2.", "vii, 439.": the same for later numbers
        if number > 1 and re.search(r",\s*$", masked[:found.start()]) and not re.match(r"\s*[A-ZŠ]", masked[found.end():]):
            continue
        return found
    return None


def numbered(text: str) -> tuple[str, list[tuple[int, str]]]:
    """(what stands before "1." and holds for all meanings, [(number, meaning)])

    DSAL lost a few numbers: a list may begin with "2.", and one number may be missing.
    """
    masked, marks, position, number = _mask(text), [], 0, 1
    while True:
        found = _find_number(number, masked, position)
        if not found and marks and (found := _find_number(number + 1, masked, position)):
            number += 1
        if not found:
            if marks or number > 1:
                break
            number = 2
            if not (first := _find_number(2, masked, 0)) or not re.match(r"\s*(?:[A-ZŠ]|cf\.|prob\.)", masked[first.end():]):
                break
            marks.append((0, 0, 1))
            continue
        marks.append((found.start(), found.end(), number))
        position, number = found.end(), number + 1
    if not marks or (len(marks) == 1 and marks[0][0] and not re.match(r"\s*[A-ZŠ]", masked[marks[0][1]:])):
        return "", [(0, text)]
    ends = [start for start, _, _ in marks[1:]] + [len(text)]
    return text[:marks[0][0]].strip(), [(number, text[begin:end].strip()) for (_, begin, number), end in zip(marks, ends)]


def lettered(text: str) -> tuple[str, list[str]]:
    """"Lead: (a) …; (b) …" -> (lead, [part, …]); one part if there are no letters."""
    marks, position = [], 0
    while True:
        letter = "abcdefghijkl"[len(marks)]
        found = re.compile(rf"(?:^|(?<=[\s.;:,›)_])){re.escape('(')}_?{letter}_?\)\s*").search(text, position)
        if not found:
            break
        marks.append((found.start(), found.end()))
        position = found.end()
        if len(marks) == 12:
            break
    if len(marks) < 2:
        return "", [text]
    ends = [start for start, _ in marks[1:]] + [len(text)]
    return text[:marks[0][0]].strip(), [text[begin:end].strip() for (_, begin), end in zip(marks, ends)]


# After these a Tamil word is named inside the English sentence and is not its definition.
_MENTION = re.compile(
    r"(?:^|[\s(])(?:[Ss]ee|as in|as|of|for|viz\.,?|e\. ?g\.,?|i\. ?e\.,?|cf\.|fr\.|from|with|by|to|the|a|an|and|or|in|on|is|"
    r"are|like|than|words?|letters?|term|terms|called|known as|named|calling|syllables?|particles?|vowels?|consonants?|"
    r"vowel-consonants|[Aa]lso|opp\. to|dist\. fr\.|sc\.|[Vv]ar\. of|pl\. of|sing\. of|signs?|symbols?|suffix|meaning|written|"
    r"expressions?|phrase|endings?|prefix|before|after|between|being|use|using|used|roots?|verbs?|nouns?|equivalent|both|"
    r"either|not|say|saying|forms?|pronounced|instead|into|namely|others?|preceding|following|under|its|their|sounds?|name|"
    r"names|insert|having|etc\.,?|crying|[Cc]onsonants|positions,|person\.|classes of|when|where|if|at|which|that|"
    r"(?:_[^_]*_,?))$|[(+=/–—&]$"
)


def _gloss_end(text: str) -> int:
    """Index where the English meaning stops: at its Tamil definition, a quotation, a source or a label."""
    for found in re.finditer(r"‹[^›]*›", text):
        before = text[:found.start()].rstrip()
        if not before:
            return 0
        if before.count("(") > before.count(")"):
            opened = before.rfind("(")
            if opened == len(before) - 1:  # "(‹குறள்›, 253)" is a source, "(‹அ›)" inside a sentence a mention
                end = closing(text, opened)
                if re.match(r"\s*(?:$|[.;:]|\d|—)", text[end:]) and (re.search(r"\d", text[opened:end]) or text[end - 2:end - 1] == "."):
                    return opened
            continue
        named = _MENTION.search(before) or (before.endswith("'") and re.sub(r"(?<=\w)'(?=\w)", "", before).count("'") % 2)
        if before[-1] == ";" or before.endswith((";_", ":_")) or not named:
            return found.start()
    return len(text)


@dataclass
class Meaning:
    number: int
    text: str  # English, still marked
    head: Head
    literal: str = ""  # "Lit., …" before the meaning proper
    tamil: list[str] = field(default_factory=list)  # definition and quotations
    sources: list[str] = field(default_factory=list)
    usage: list[str] = field(default_factory=list)  # italic labels after the definition
    rest: list[str] = field(default_factory=list)  # anything the parser has no place for


_PLAIN = re.compile(r"[\s\d.,;:?!\-–—'\"&\[\]/=½¼¾⅛₀-₉⁰-⁹⁄…)*]*")
# "; 40 " or "; ¹⁄₁₆ " before the Tamil definition; "Rs. 1¼" is English
_FIGURE = "[\\d₀-₉⁰-⁹¹²³⁄½¼¾⅛⅜⅝⅞⅓⅔⅙⅚⅕⅖⅒,.]+"
_FIGURES = re.compile(rf"(?:(?<=[;.])|(?<=;_))(?<!\bRs\.)\s*(?:(?:(?:\({_FIGURE}\)|{_FIGURE})[\s-]*)+|\[)\s*$")
_FINAL = re.compile(r"(?P<text>.*?)[\s.;,]*_(?P<label>[^_]*)_[\s.]*(?P<source>(?:\([^()‹›_]*\)[\s.]*)*)$", re.S)
_LITERAL_ONLY = re.compile(r"\[?\s*[Ll]it[.,]+\s*(?P<english>[^‹\[.]{3,}?)\]?\.\s*(?=[A-ZŠ(][^.])")
_LITERAL = re.compile(
    r"\[?\s*[Ll]it[.,]+\s*(?P<english>(?:[^‹\[.]|\.(?!\s+[A-ZŠ]))*?)[.,;:\s]*(?:\[?\s*‹(?P<tamil>[^›]*)›\s*\.?\s*\]?|\])\s*\.?\s*(?=[A-ZŠ('_])"
)


def _says(text: str) -> bool:
    """Whether more than sources and labels is left."""
    text = re.sub(r"^\s*(?:\([^()‹^]*\)\s*)*['\"]*", "", text)
    found = re.match(r"_([^_]*)_", text)
    return bool(re.match(r"[^\W\d_]", text) or found and not labels(found[1]))


def meaning(number: int, text: str) -> Meaning:
    head, text = heads(text)
    literal = _LITERAL_ONLY.match(text) or _LITERAL.match(text)  # "Lit., kite's feast. [‹…›] Crab"
    if literal and not _says(text[literal.end():]):  # nothing else is said: "Lit., bright forehead, fig., woman; ‹…› (‹…›)"
        literal = None
    if literal:
        text = text[literal.end():]
    end = _gloss_end(text)
    english, tail = text[:end], text[end:]
    if tail.startswith("‹"):  # "; 40 ‹ரூபா எடை›": the figure belongs to the Tamil
        found = _FIGURES.search(english)
        if found:
            english, tail = english[:found.start()], english[found.start():].strip() + " " + tail
    out, i = Meaning(number, "", head, literal["english"].strip() if literal else ""), 0
    while (final := _FINAL.match(english)) and (named := labels(final["label"])) and named[0]:  # no Tamil definition: "Cuscuss grass. _Loc_."
        out.usage[:0] = named[0]
        english = f"{final['text']} {final['source']}".rstrip()
    out.text = english.strip()
    while i < len(tail):
        letter = tail[i]
        if letter == "‹":
            end = tail.index("›", i) + 1
            out.tamil.append(tail[i + 1:end - 1])
        elif letter == "(":
            end = closing(tail, i)
            out.sources.append(tail[i + 1:end - 1])
        elif letter == "_":
            end = tail.index("_", i + 1) + 1
            out.usage.append(tail[i + 1:end - 1])
        else:
            end = re.compile(r"[^‹(_]+").match(tail, i).end()
            if not _PLAIN.fullmatch(tail[i:end]):
                out.rest.append(tail[i:end].strip())
        i = end
    return out


@dataclass
class Section:
    label: str  # the class named after the dash, "" in the first section
    head: Head
    lead: str  # stands before "1." and holds for all meanings
    meanings: list[Meaning]


_FUSED = re.compile(r"_([^_]*[^_\s.])\. (n|adj|adv|int|part|pron|conj|intr|tr)_\.")
_RUN_ON = re.compile(rf"((?:[<+]|\b[Cc]f\.|\bprob\.|\b{LANG}\.)\s*)_([^_.]+)\. ([A-ZŠĀĪŪĒŌṬÑ][^_]*)_")  # "< _kakubha. Terminalia tomentosa_"
_UNMARKED = re.compile(r"(^|[^<])< (?!(?:id|prob|perh|cf|caus|fem|corr|onom|redupl|the|a|imp|neg|pl)\b)([a-zāīūēōṭḍṇṅñśšṣṛḷḻṟṉ][a-zāīūēōṭḍṇṅñśšṣṛḷḻṟṉ-]+)(?=[.\s]+(?:[A-Z+(]|\d))")


def article(text: str) -> list[Section]:
    """The sections of an article; ``text`` is the marked string after the headword."""
    text = _FUSED.sub(r"_\1_. _\2_.", text)
    text = _RUN_ON.sub(r"\1_\2_. _\3_", text)
    text = re.sub(r"_n_\. and _adv_\.", "_n. & adv_.", text)
    text = _UNMARKED.sub(r"\1< _\2_", text)
    text = re.sub(r"'(_[^_]*_)(?!')", r"\1", text)  # "U. '_amal_": the sign for ʿayn
    marks = list(SECTION.finditer(text))
    starts = [0] + [found.end() for found in marks]
    ends = [found.start() for found in marks] + [len(text)]
    sections = []
    for i, (start, end) in enumerate(zip(starts, ends)):
        body = text[start:end].strip().lstrip(",. ") if not i else text[start:end].strip()
        head, body = heads(body, classes=not i)
        lead, parts = numbered(body)
        meanings = []
        for number, part in parts:
            before, pieces = lettered(part)
            if len(pieces) > 1:
                pieces = [f"{before} {pieces[0]}".strip(), *pieces[1:]]
            meanings += [meaning(number, piece) for piece in pieces]
        sections.append(Section(marks[i - 1][1] if i else "", head, lead, meanings))
    return sections
