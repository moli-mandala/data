"""Turn one article of Turner's Nepali dictionary into a structured record.

An article is a bold headword, a run of labels, variant spellings, word classes and inflected
forms, then the meanings with their phrases, and usually a square bracket with Turner's etymology.
While an article is being read, italic text is written ``{like this}``.
"""

from __future__ import annotations

import html
import re
import unicodedata

SUPERSCRIPT = "¹²³⁴⁵"
RAISE, LOWER = "\ue000", "\ue001"                      # raised letters while italics are braces
ITALIC = rf"-?\s?\{{[^{{}}]*\}}(?:\s?[{SUPERSCRIPT}](?:,\s?[{SUPERSCRIPT}])*)?(?:-(?!\s?\{{))?"
QV = r"(?:\(\s*q{1,2}\.? ?v{1,2}\.?\s*\)|q{1,2}\.? ?v{1,2}\.?)"


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def fold(text: str) -> str:
    """Letters without accents, for loose comparison."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c))


# ---------------------------------------------------------------- characters

# Named characters that lost their ampersand or that no browser knows (DSAL's own names).
NAMED = {
    "&oacutetilde;": "ṍ", "&etildecirc;": "ễ", "&jdot;": "j\u0307", "&zacutecaron;": "ž\u0301",
    "&btodline;": "ḇ", "&idotdottilde;": "ï\u0303", "&espilsonacute;": "ɛ\u0301",
    "&agravetilde;": "ã\u0300", "&aacutecirc;": "ấ", "&atildemacrdotdot;": "ä\u0304\u0303",
    "&utildebreve;": "ŭ\u0303", "&nbrevetod;": "n\u0306", "&epsilonmacr;": "ɛ\u0304",
    "&edotacute;": "ė\u0301", "&udotdot;": "<sup>ü</sup>", "aacutebreve;": "ắ", "ubreve;": "ŭ",
    "jdotdot;": "j\u0308", "udotdot;": "<sup>ü</sup>", "mrcircle;": "mr\u0325", "brotherapos;s": "brother's",
}
SPACING = {"ˊ": "\u0301", "˜": "\u0303", "ˋ": "\u0300", "˘": "\u0306"}
LETTERS = {"＜": "<", "˚": "°", "Λ": "ʌ", "∋": "ɛ", "έ": "ɛ\u0301", "ȷ\u0308": "j\u0308", "ₜ": "t"}

SPACES = [                                                           # spaces that DSAL dropped
    (r"=+(?!=)(?=<i>|[^\W\d_])", "= "), (r"==+", "="), (r"(&[lg]t;)(?=<i>|[*(]|[^\W\d_])", r"\1 "),
    (r"(?<=[^\W\d_]\.)(?=<i>|\()", " "), (r"\b(lw|cf|der|prob|perh|contam)\.(?=[^\W\d_])", r"\1. "), (r"\b(Sk|Pk|Pa|H)\.(?=id\.)", r"\1. "), (r"\bRom\.(?=[a-z])", "Rom. "),
    (r"\b(s|adj|adv)\.(?=[A-Z][a-z]{2})", r"\1. "), (rf"(?<=[^\W\d_{SUPERSCRIPT}]),(?=[^\W\d_{SUPERSCRIPT}])", ", "), (r"(?<=\():(?=\S)", ": "),
    (r"(</i>-|-</i>)(?=[mnf]\.)", r"\1 "),
]


def characters(text: str) -> str:
    """One spelling for every letter DSAL keyed in several ways."""
    text = unicodedata.normalize("NFD", text)
    text = re.sub("n(?:\u0311|\u030a)", "n\u0303", text)           # n̑, n̊ stand for ñ
    return re.sub("([rl]\u0301?)\u030a", "\\1\u0325", text)         # ring above for ring below


def normalise(article: str) -> str:
    """Article HTML with only <i>, <b> and <sup>, every character in its usual Unicode form."""
    text = re.sub(r"</?(?:span|at|a)\b[^>]*>", "", article)
    for name, letter in NAMED.items():
        text = text.replace(name, letter)
    out = []
    for piece in re.split(r"(</?(?:i|b|sup)>)", text):
        if re.fullmatch(r"</?(?:i|b|sup)>", piece):
            out.append(piece)
            continue
        piece = html.unescape(piece)
        greek = re.search("[α-ωΑ-Ω]{2}|[α-ω][ἀ-ῼ]|[ἀ-ῼ][α-ω]", piece)
        for old, new in LETTERS.items():
            if not (greek and old == "έ"):
                piece = piece.replace(old, new)
        if greek:
            piece = piece.replace("á", "ά")
        for old, new in SPACING.items():
            piece = piece.replace(old, new)
        piece = re.sub("[\x00-\x08\x0b-\x1f]", "", characters(piece))
        out.append(piece.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    text = nfc("".join(out))
    text = re.sub(r"</i>([aiuwĕ])(?![^\W\d_])", r"</i><sup>\1</sup>", text)   # K. zonᵘ keyed as <i>zon</i>u
    text = re.sub(r"</i>(<sup>[^<]*</sup>)", r"\1</i>", text)       # raised letters belong to the word
    text = re.sub(r"(<sup>[^<]*</sup>)</i><i>", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<i>(\s*)(.*?)(\s*)</i>", r"\1<i>\2</i>\3", text)
    text = re.sub(r"\s*<i></i>\s*", " ", text)
    text = re.sub(r"(?<=[^\W\d_])ʻ (?=[^\W\d_])", "ʻ", text)       # zirāʻat keyed as two words
    text = re.sub(r"</i>(\s*-\s*)<i>", lambda m: m.group(1).strip(), text)   # rāti-geṛi keyed in two parts
    text = re.sub(r"(°|[^\W\d_][\u0300-\u036f]*)</i> <i>(?!-)", r"\1 ", text)
    for pattern, spaced in SPACES:
        text = re.sub(pattern, spaced, text)
    return text.strip()


def flat(text: str) -> str:
    """Italics as {…}, raised letters between markers, everything else plain text."""
    for old, new in (("<sup>", RAISE), ("</sup>", LOWER), ("<i>", "{"), ("</i>", "}")):
        text = text.replace(old, new)
    text = html.unescape(re.sub(r"</?b>", "", text))
    while re.search(r"\{[^{}()]*—[^{}()]*\}", text):                # italics that run over a dash
        text = re.sub(r"\{([^{}()]*?)([.;,]?)\s*—\s*([^{}()]*)\}", r"{\1}\2 — {\3}", text)
    # a dash before a phrase or a new word class that was keyed as a hyphen
    text = re.sub(r"(?<=[a-z)][.;?!])\s?-\s?(?=\{[^{}]*°|(?:s|adj|adv)\. )", " — ", text)
    return text


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(f"[{{}}{RAISE}{LOWER}]", "", text)).strip()


def to_html(text: str) -> str:
    text = html.escape(text, quote=False)
    for old, new in ((RAISE, "<sup>"), (LOWER, "</sup>"), ("{", "<i>"), ("}", "</i>")):
        text = text.replace(old, new)
    return re.sub(r"\s+([,;:.)])", r"\1", re.sub(r"\s+", " ", text)).strip()


# ---------------------------------------------------------------- brackets

def groups(text: str, opener: str, closer: str) -> list[tuple[int, int]]:
    """Outermost (start, end) of every bracketed stretch."""
    spans, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char == opener:
            if depth == 0:
                start = i
            depth += 1
        elif char == closer and depth:
            depth -= 1
            if depth == 0:
                spans.append((start, i + 1))
    return spans


def split_dashes(text: str) -> list[str]:
    """Split at dashes that stand outside parentheses and italics."""
    parts, depth, start = [], 0, 0
    for i, char in enumerate(text):
        if char in "({":
            depth += 1
        elif char in ")}" and depth:
            depth -= 1
        elif char == "—" and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts]


# ---------------------------------------------------------------- labels and word classes

LABELS = {
    "l": "learned", "1": "learned", "i": "learned", "pop": "colloquial", "old": "archaic", "obsol": "archaic",
    "old-fashioned": "archaic", "w": "W", "e": "E", "darj": "Darj", "tarai": "Tarai", "tarāi": "Tarai",
    "vulg": "vulgar", "vulgar": "vulgar", "poet": "poetic", "honor": "honorific", "respectful": "honorific",
    "polite": "polite", "contemptuous": "pejorative", "mil": "military", "gram": "grammar",
    "children": "children's language", "children's language": "children's language",
    "child language": "children's language", "children's speech": "children's language",
    "baby-talk": "children's language", "women": "used by women", "among women": "used by women",
    "obsc": "obscene", "christ": "Christian usage", "slang": "slang", "tea": "tea gardens", "legal": "legal",
    "court language": "court language", "euphemistic": "euphemistic", "used by rānās": "used by the Rānās",
    "police": "police", "indian army": "Indian Army", "med": "medicine", "math": "mathematics", "rare": "rare",
    "rapid": "rapid speech", "in rapid speech": "rapid speech", "incorr": "incorrect",
    "used in abusive language": "abusive", "in obsc. or amorous language": "obscene",
}
TAG_LABELS = {"learned", "colloquial", "archaic", "vulgar", "poetic", "honorific", "polite", "pejorative"}
DIALECTS = {"W", "E", "Darj", "Tarai"}
LABEL_WORD = r"(?:pop\.|l\.|1\.|I\.|old\b|obsol\.|W\.|E\.|Darj\.|Tar[aā]i\b|vulg\.|poet\.|honor\.|respectful|polite|" \
             r"women(?: and old people)?|contemptuous|rapid|incorr\.)"

WORD_CLASSES = [
    (r"vb\. ?tr\. and intr\.|vb\. ?intr\. and tr\.|vb\. ?tr\. or intr\.|vb\. ?intr\. or tr\.", ("verb", "tr", "intr")),
    (r"vb\. ?tr\.", ("verb", "tr")), (r"vb\. ?intr\.", ("verb", "intr")),
    (r"vb\. ?caus\.", ("verb", "caus")), (r"vb\. ?pass\.", ("verb", "pass")), (r"vb\.", ("verb",)),
    (r"interrog(?:ative|\.) (?:pron\.|adv\.|adj\.)", ("interr",)),
    (r"rel\. (?:pron\.|adv\.|adj\.|conj\.)", ("relative",)),
    (r"pronom\. adj\.", ("pron", "adj")), (r"pronom\. adv\.", ("pron", "adv")),
    (r"nom\. prop\.", ("noun", "proper-noun")),
    (r"(?:s|subst)\.|S\.(?= [A-Z][a-z])", ("noun",)), (r"adj\.|adj(?= [A-Z])", ("adj",)), (r"adv\.", ("adv",)), (r"pron\.", ("pron",)),
    (r"interj\.", ("interj",)), (r"conj\.", ("conj",)), (r"postp\.", ("postp",)), (r"prep\.", ("prep",)),
    (r"num\.", ("num",)), (r"tr\.(?= (?:To\b|=))", ("tr",)), (r"intr\.(?= (?:\([a-z.]+\) )?To\b)", ("intr",)),
]
NUMBERS = {"pl": "pl", "f": "f", "m": "m", "sg": "sg", "indecl": "indecl", "invar": "indecl", "absol": "abs", "obl": "obl"}
INFLECTION = re.compile(
    r"(?:usu(?:\.|ally)|the|sing?\.|sg\.|pl\.|obl\.?|dir\.|f\.|fem\.|m\.|past|pass\.|pres\.|fut\.|imperat|caus\.|abs|"
    r"absol\.|emph\.|only|animate|honor\. pl|in pl\.|c\.|with|followed|in |as |at |before|following|used|polite in|"
    r"rarely|less usual|declin|pl\b)")


def take_word_class(text: str) -> tuple[tuple[str, ...], str] | None:
    prefix = ()
    found = re.match(r"(?:interrog(?:ative|\.)|rel\.)\s+(?=(?:pron|adv|adj|conj)\.)", text)
    if found:
        prefix = ("interr",) if found.group(0).startswith("inter") else ("relative",)
        text = text[found.end():]
    for pattern, tags in WORD_CLASSES:
        found = re.match(rf"(?:(?:or|and)\s+)?(?:{pattern})(?![a-zāīū])", text)
        if found:
            return prefix + tags, text[found.end():]
    return None


def label(words: str) -> str | None:
    words = re.sub(r"^(?:chiefly|esp\.|mostly|usu\.)\s+", "", words.strip().lower())
    if words in ("1", "i"):                                          # (1) is a number; (1.) is DSAL's reading of (l.)
        return None
    return LABELS.get(words) or LABELS.get(words.rstrip("."))


def label_words(content: str) -> str:
    """The labels of a parenthesis in words: ``mil.`` is ``military``, ``W.`` is ``western``."""
    key = content.strip().lower().rstrip(".")
    plain_words = {"W": "western", "E": "eastern", "Darj": "Darjeeling", "pejorative": "contemptuous"}
    names = [plain_words.get(name, name) for name in label_set(content) or []]
    return SENSE_LABELS.get(key) or ", ".join(names) or tidy(content)


def label_set(content: str) -> list[str] | None:
    """The labels of a parenthesis such as ``(l. and poet.)``; None when it is not one."""
    content = content.strip().rstrip("?").strip()
    if label(content):
        return [label(content)]
    content = re.sub(r"\bpop\. (?=esp\.|\w)", "pop., ", content)
    parts = [p for p in re.split(r",| and | or |;", content) if p.strip()]
    found = [label(p) for p in parts]
    return list(dict.fromkeys(found)) if parts and all(found) else None


# ---------------------------------------------------------------- cross-references

REFERENCE = re.compile(
    r"(?P<sign>v\.? ?s\.? ?v{1,2}\.|[vV]\.?|=+|more usu\. than|[Ii]ncorr\. for|"
    r"(?:in cmpds?\.?|as the first member of a compound)\s*(?:=|for))\s*"
    r"(?:\(?(?:l|pop|1|usu|more usu)\.\)?\s*|more usual\s*)?(?=\*?-?\s?\{)")
OF_FORM = re.compile(
    r"(?P<what>(?:(?:1st|2nd|3rd|and 3rd|past part[.,]? and|sg|pl|plur|obl|dir|f|m|fem|emph|past|pres|fut|absol|"
    r"absolutive|imperat|part|neg|negative|contracted form|tense|honor)[.,]?\s*(?:and |or )?"
    r"(?:\(but often used as sg\.\)\s*)?)+)of (?P<ref>(?:past part\. of )?\*?\{)")
PHRASE = re.compile(
    r"(?:(?:only|usu\.|esp\.)\s+)?(?:in|with)\s+(?:the\s+)?(?:cmpds?\.|phr\.|polite expression)?\s*(?=-?\{)")
FORM_TAGS = {
    "1st sg": "1sg", "2nd sg": "2sg", "3rd sg": "3sg", "1st pl": "1pl", "2nd pl": "2pl", "3rd pl": "3pl",
    "emph": "emph", "f": "f", "fem": "f", "m": "m", "obl": "obl", "pl": "pl", "plur": "pl", "sg": "sg",
    "pres": "pres", "past": "pret", "fut": "fut", "imperat": "impv", "absol": "abs", "absolutive": "abs",
    "neg": "neg", "negative": "neg", "honor": "honorific",
}


def references(text: str) -> tuple[list[tuple[str, str]], str]:
    """[(form, homonym number)] of a list such as ``{khewā}¹ or {khawā}``, and the text after it."""
    out = []
    while True:
        found = re.match(rf"\s*\*?\s*(-\s?)?\{{([^{{}}]*)\}}\s*([{SUPERSCRIPT}](?:\s?,\s?[{SUPERSCRIPT}])*)?"
                         rf"(\s?-)?([{SUPERSCRIPT}](?:\s?,\s?[{SUPERSCRIPT}])*)?", text)
        if not found:
            return out, text
        dash, form, number, tail, after = found.groups()
        form = ("-" if dash else "") + plain(form) + ("-" if tail and tail.strip() else "")
        numbers = [str(SUPERSCRIPT.index(n) + 1) for n in re.findall(rf"[{SUPERSCRIPT}]", number or after or "")]
        for part in re.split(r",\s*", form):
            out += [(part.strip(), n) for n in numbers or [""]]
        text = text[found.end():]
        more = re.match(r"\s*(?:,?\s*\b(?:or|and)\b|,)\s*(?:(?:l|pop|1)\.\s*)?(?=\*?\s?-?\s?\{)", text)
        if not more:
            return out, text
        text = text[more.end():]


# ---------------------------------------------------------------- the opening of an article

ALTERNATE = re.compile(
    rf"(?:(?:or|and|also|usu\.|rarely|sometimes|less usu\.|more usu\.|more frequently emph\.|emph\.|cmph\.|"
    rf"{LABEL_WORD}|\([^(){{}}]*\))\s*)+(?P<form>{ITALIC})")
BARE_ALTERNATE = re.compile(
    rf"(?P<form>{ITALIC})(?=\s*(?:,|\(|or\b|and\b|q\.|\?|v\.|=|(?:s|adj|adv|vb|pron|postp|prep|conj|num)\.))")
INFLECTED = re.compile(
    rf"(?:(?:usu(?:\.|ally)|more usu\.|honor\.)\s+)?(?:in\s+)?(?:pl|sg|f|obl)\.\s*{ITALIC}(?:\s*(?:or|and|,)\s*{ITALIC})*")
BARE_NUMBER = re.compile(r"(pl|f|m|sg|indecl|invar|absol|obl)\.(?=\s|\()")


def split_article(text: str) -> dict:
    """Headword, homonym numbers and hyphens, and the rest of the flattened article."""
    found = re.match(
        rf"<b>(.*?)</b>\s*(-)?\s*([{SUPERSCRIPT}](?:\s*,\s*[{SUPERSCRIPT}])*)?\s*(-)?\s*[,.]?\s*(.*)$", text, re.S)
    if not found:
        raise ValueError(f"no headword: {text[:80]}")
    head, before, number, after, rest = found.groups()
    head = plain(flat(head)) + ("-" if before or after else "")
    return {"head": head, "rest": flat(rest),
            "homonyms": [str(SUPERSCRIPT.index(n) + 1) for n in re.findall(rf"[{SUPERSCRIPT}]", number or "")]}


def opening(text: str) -> tuple[dict, str]:
    """Read labels, variant spellings, word classes and inflected forms; return what is left."""
    out = {"labels": [], "tags": [], "variants": [], "inflection": [], "synonyms": [], "literal": [], "notes": [], "queried": False}

    def variant(form: str, labels: list[str]) -> None:
        out["variants"].append({"form": form.strip(), "labels": list(dict.fromkeys(labels)),
                                "article": False, "queried": False})

    pending: list[str] = []            # labels printed before a list of variants belong to all of them
    while True:
        text = re.sub(r"^[\s,;.]+", "", text)
        if text.startswith("?"):
            if out["variants"]:
                out["variants"][-1]["queried"] = True
            else:
                out["queried"] = True
            text = text[1:]
            continue
        found = re.match(QV + r"(?=\W|$)", text)
        if found and out["variants"]:
            out["variants"][-1]["article"] = True
            text = text[found.end():]
            continue
        if REFERENCE.match(text) or OF_FORM.match(text) or PHRASE.match(text):
            break
        if text.startswith("("):
            spans = groups(text, "(", ")")
            if not spans or spans[0][0]:
                break
            end = spans[0][1]
            content = text[1:end - 1].strip()
            labels = label_set(content)
            first = re.match(rf"({LABEL_WORD})[\s,;]*", content)
            other = re.match(rf"(?:or|rarely|(?P<label>{LABEL_WORD}))\s*(?P<form>{ITALIC})[\s.]*(?P<qv>{QV})?$", content)
            if labels:
                out["labels"] += labels
            elif re.fullmatch(r"(?:more |less )?(?:usu|freq)\. (?:emph|cmph)\.", content):
                pending = ["emph"]
            elif content == "?":
                out["queried"] = True
            elif content.startswith("lit."):
                out["literal"].append(plain(content[4:]).strip(" '"))
            elif re.match(r"(?:cf|v)\.", content):
                out["notes"].append(content)
            elif other:                                              # (pop. {bādde} q.v.), (W. {jhāmre})
                variant(other["form"], [label(other["label"])] if other["label"] else [])
                out["variants"][-1]["article"] = bool(other["qv"])
            elif "=" in content[:12] and "{" in content:             # (l. = pop. {kāite} q.v.)
                before, after = content.split("=", 1)
                out["labels"] += [label(before.strip(" ,"))] if label(before.strip(" ,")) else []
                out["synonyms"].append(re.sub(rf"\s*{QV}$", "", after.strip()))
            elif content and INFLECTION.match(content):
                out["inflection"].append(re.sub(rf"\s*{QV}$", "", content))
            elif first and label(first.group(1)):                    # (old and in letters)
                out["labels"].append(label(first.group(1)))
                out["inflection"].append(content)
            else:
                break
            text = text[end:]
            continue
        taken = take_word_class(text)
        if taken:
            out["tags"] += taken[0]
            text = taken[1]
            continue
        found = INFLECTED.match(text)
        if found:
            out["inflection"].append(found.group(0))
            text = text[found.end():]
            continue
        found = ALTERNATE.match(text)
        if found and not re.search(r"\{[A-Z]", found["form"]):
            words = text[:found.start("form")]
            labels = [name for content in re.findall(r"\(([^()]*)\)", words) for name in label_set(content) or []]
            outside = re.sub(r"\([^()]*\)", " ", words)
            labels += [label(w) for w in re.findall(LABEL_WORD, outside) if label(w)]
            labels += ["used by women"] if "women" in outside else []
            labels += ["emph"] if re.search(r"emph\.|cmph\.", outside) else []
            if not labels and re.match(r"\s*(?:or|and)\b", words):
                labels = pending
            pending = labels
            variant(found["form"], labels)
            out["variants"][-1]["queried"] = "(?)" in words
            text = text[found.end():]
            continue
        found = BARE_ALTERNATE.match(text)
        if found and not re.search(r"\{[A-Z]", found["form"]):
            variant(found["form"], pending)
            text = text[found.end():]
            continue
        found = re.match(rf"({LABEL_WORD})\s*,?\s*(?=v\.|=|\(|(?:s|adj|vb|adv)\.)", text)
        if found and label(found.group(1)):
            out["labels"].append(label(found.group(1)))
            text = text[found.end():]
            continue
        found = BARE_NUMBER.match(text)
        if found:
            out["tags"].append(NUMBERS[found.group(1)])
            text = text[found.end():]
            continue
        break
    return out, text


# ---------------------------------------------------------------- the meanings and phrases

FRAME = (r"(?:(?:more )?usu\.|\(usu\.\)|usually|esp\.|especially|only|also|common(?:ly)?|chiefly)?\s*(?:in\s+|with\s+)?(?:the\s+)?"
         r"(?:cmpds?\.|compounds?|phrs?\.|phrases?|pvbs?\.|expressions?|c\.|pl\.|Pl\.)?\s*")
USAGE = re.compile(
    r"(?:(?:\? )?[-*]?\s?\{|(?:s\. )?(?:obl|pl|f)\. \{|(?:Pvbs?|Exx?|Phr?|Prov|[Ee]mph|Cmph|Intens|Riddle|[Cc]f)\b|(?:\([^()]*\)\s*)+[-*]?\{|"
    r"and perh\. in \{|" + FRAME + r"\{)")
EMBEDDED = re.compile(r"[,;:.]?\s*\b(?:in\s|only\s|(?:more )?usu\.\s|usually\s|esp\.\s)" + FRAME + r"-?\{")
SHORTENED = "pop usu esp viz opp corr emph vulg poet dir obl absol part partic phr pvb cmpd cmpds".split()
EXAMPLE = re.compile(
    r"[,;:]?\s*(?:\b(?:e\. ?g|ex)\.\s*[-(*'\"]*\{|(?<=[a-z]), as -?\{|(?<=[a-z]):\s*\{|(?<=[a-z)])"
    + "".join(rf"(?<!\b{word})" for word in SHORTENED) + r"(?<!\b[a-z])\.\s*-?\{|\bRiddle\b)")
REMARK = re.compile(
    r"(?:with nomina actionis|The following|In the fol|Frequently|Usually|Used as|Used in|It is|It has|In cmpds|\(In cmpds|A is using|With the |For compounds)")
SENTENCE = re.compile(                                               # a full stop, then a remark on the meaning
    r"(?<=[a-zāīū)'}])(?<!\badv)(?<!\badj)(?<!\bvb)(?<!\bs)(?<!tr)(?<!postp)(?<!interj)\.\s+(?=(?:The|This|These|There|It|One|For|When|If|He|She|They|Each|Two|All|In|See|On|His|Its|Also|Used|Many|"
    r"Some|Three|Every|After|Before|According|From|Arms|Upon|Various)\b|\([A-Z][a-z]* [a-z])")
POINTER = re.compile(
    r"(?:l\. |pop\. |Darj\. |vulg\. |W\. |Tarai |incorr\. )?=|(?:cf\.|v\.|v\.s\.v{1,2}\.|[Ss]ee\b|opposite of|opp\.|"
    r"opposed to|less usual|more usu|emph\.|f\.|obl\.|past|pop\.|W\.|E\.|Darj\.|l\.|also|rapid|contemptuous|polite|same as|"
    r"corr\.|incorr\.|pl\.|usu\. pl\.|smaller|bigger|larger|inferior|usu\. in\b|in cmpds|only in|c\. )[^()]*(?:\{|$)")
EXPAND = [
    (r"\bpartic\.(?= in\b)", "particularly"), (r"\bpartic\b[.,]?|\bpart\.(?= kind)", "particular"), (r"\busu\.", "usually"), (r"\besp\.", "especially"),
    (r"\bopp\. (?=to\b)", "opposed "), (r"\bopp\. (?=of\b)", "opposite "), (r"\bopp\.", "opposed to"), (r"\(w\. ", "(with "), (r"\(tr\.\)", "(transitive)"), (r"\(intr\.\)", "(intransitive)"),
    (r"\bof pron\.", "of pronouns"), (r"\(with adj\.\)", "(with adjectives)"), (r"\badj\. (?=to\b|of\b)", "adjective "), (r"\bas adj\b\.?", "as adjective"), (r"\bin Sk\. ", "in Sanskrit "), (r"\bcmpds\.", "compounds"), (r"\bcmpd\.", "compound"),
    (r"\borig\.", "originally"), (r"\bperh\.", "perhaps"), (r"\bprob\.", "probably"), (r"\blit\.", "literally"),
    (r"\bmetaph\.|\bmet\.", "metaphorically"), (r"\bfollg\.", "following"), (r"\bin (?=(?:pvb|cmpd)\.\s*$)", "in the "), (r"\bpvbs?\.", "proverb"),
    (r"\bphr\.", "phrase"), (r"\bc\. inf(?:\.|initive)", "with the infinitive"),
    (r"\bc\. absol\.", "with the absolutive"), (r"\bc\. nom\.", "with the nominative"),
    (r"\bc\. obl\. inf\.", "with the oblique infinitive"), (r"\bc\. dir\. inf\.", "with the direct infinitive"),
    (r"\bc\. obl\. or dir\.|\bc\. dir\. or obl\.", "with the oblique or direct case"), (r"\bc\. obl\.", "with the oblique"),
    (r"\bc\. dir\b\.?", "with the direct case"), (r"\bc\. ?(?=\S|$)", "with "), (r"\binf\.", "infinitive"),
    (r"\b[Oo]bl\b\.?", "oblique"), (r"\bpop\. (?=name|epithet)", "popular "), (r"\bpop\.", "colloquially"),
    (r"\bl\. (?=\S|$)", "learned "), (r"\bneg\.", "negative"), (r"\bemph\.", "emphatic"), (r"\bpres\. part\.", "present participle"),
    (r"\bpast part\.", "past participle"), (r"\bcont\. pres\.", "continuous present"), (r"\bpres\.(?! part)", "present"), (r"\bfut\.", "future"), (r"\bsg\.|\bsing\.(?= is\b)", "singular"), (r"\bpl(?:ur)?\.", "plural"), (r"\bvulg\.", "vulgar"),
    (r"\bf\.", "feminine"), (r"\bfem\.", "feminine"), (r"\bdir\.", "direct"), (r"\babs(?:ol)?\.", "absolutive"),
    (r"\bimperat\.\.?", "imperative"), (r"(?<=; )pass\.", "passive"), (r"\bcaus\.", "causative"), (r"(?<=\()gram\.", "grammar"),
    (r"\bhonor\.", "honorific"), (r"\bDarj\.", "Darjeeling"), (r"\bcorr\.", "corruptly"), (r"\b[Ii]ncorr\. (?=for\b)", "incorrect "), (r"\bincorr\.", "incorrectly"),
    (r"\bPvbs?\.", "Proverb:"), (r"\bPhr?\.(?= )", "Phrase:"), (r"\bPl\.", "Plural"), (r"\bobsc\.", "obscene"),
    (r"\beuphem\.", "euphemistic"), (r"\bex\.", "e.g."), (r"\brel\.", "relative"), (r"\bpron\.", "pronoun"), (r"\bBh\.", "Bhānubhakta"),
    (r"\bE\.(?= Nepal\b)", "eastern"), (r"\bW\.(?= Nepal\b)|(?<== )W\.", "western"), (r"\bW\.(?= of\b)", "west"), (r"(?<== )N\.", "Nepali"),
    (r"\bmil\.", "military"), (r"\bv\.s\.vv?\.", "see"), (r"(?<![.\w])v\.(?= )", "see"), (r"\bs\.v\.", "under"),
]
RESTRICTION = re.compile(r"(?:c\.|usu\.|only\b|in (?:l\. )?cmpds)")
SENSE_LABELS = {
    "l": "learned", "pop": "colloquial", "mil": "military", "nep. mil": "Nepalese military", "darj": "Darjeeling",
    "w": "western", "e": "eastern", "tarai": "Tarai", "gram": "grammar", "math": "mathematics", "med": "medicine",
    "honor": "honorific", "vulg": "vulgar", "obsc": "obscene", "tea": "tea gardens", "christ": "Christian usage",
    "poet": "poetic", "met": "metaphorically", "metaph": "metaphorically", "esp": "especially", "usu": "usually",
    "prob": "probably", "obsol": "obsolete", "only l. gram": "grammar, learned", "only 1. gram": "grammar, learned",
}


# Words that keep their capital at the start of a meaning; every other first word is printed with a
# capital only because it opens the definition.
NAMES = set(
    "Adam's Aesculus Acacia Alpinia Bengal Bombay Brahma Brahmā Brāhmaṇ British Buddhist Calcutta Cannabis "
    "Cephalanthus Ceylon China Chinese Christ Christian Crotolaria Dalbergia Desmodium Echinocarpus Egypt England "
    "English Englishman Eugenia Eurasian Europe European Evodia Ficus Friday God Greece Hebrew Hindi I India Indian "
    "India-rubber Japan Japanese Jesus Jew Kabul Kathmandu Monday Nepal Nepalese Paraśurāma Persian Photinia Prajñā "
    "Rāma Russia Sambucus Saturday Semecarpus Sunday Śiva Tarai Thursday Tibetan Tuesday Turkestan Venetian Victoria "
    "Wednesday".split()
)
NAME_PHRASES = ("Prime Minister", "King Yama", "Royal Society")


def lower_first(text: str) -> str:
    """``Ascetic, yogi`` as ``ascetic, yogi``, leaving names alone."""
    def word(found: re.Match) -> str:
        first = found.group(2)
        if first in NAMES or (len(first) > 1 and first.isupper()) or text.startswith(NAME_PHRASES, found.start(2)):
            return found.group(0)
        return found.group(1) + first[0].lower() + first[1:]

    return re.sub(r"^((?:\([^()]*\)\s*|⟦[^⟧]*⟧\s*|['‘“\"]\s*)*)([^\W\d_]+(?:['-][^\W\d_]+)*)", word, text)


def spell_out(text: str) -> str:
    """Turner's abbreviations in words, leaving Nepali (italic) text alone."""
    out = []
    for piece in re.split(r"(\{[^{}]*\})", text):
        if not piece.startswith("{"):
            for pattern, words in EXPAND:
                piece = re.sub(pattern, words, piece)
        out.append(piece)
    return "".join(out)


def expand_headword(text: str, head: str) -> str:
    """``a° ko ketu`` under ``akās`` is ``akās ko ketu``; ``m°-jato`` under ``mato-jato`` is just that word."""
    word = head.strip("-")
    first, _, last = word.partition("-")

    def full(found: re.Match) -> str:
        if not fold(word).startswith(fold(found.group(1))):
            return found.group(0)
        return first if last and re.match(rf"-{re.escape(last)}(?!\w)", text[found.end():]) else word

    return re.sub(r"(?<![^\W\d_])([^\W\d_][^\W\d_]{0,3})°", full, text)


def tidy(text: str) -> str:
    text = plain(text)
    text = re.sub(r"(?<![^\s(])' ([^']+) '(?![^\s.,;)])", r"'\1'", text)
    text = re.sub(r"\s+([,;:.!?)\]])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"(?<=[a-z]{4})\.\)$", ")", re.sub(r"\(\s*[,;:]?\s*\)", "", text))
    return re.sub(r"\s+", " ", text).strip(" ,;")


def sentences(text: str) -> list[str]:
    """A meaning, then the sentences that follow it; ``X (used of a slave. If … he.)`` is cut inside its parenthesis."""
    first, *further = SENTENCE.split(text)
    if first.count("(") > first.count(")"):
        first += ")"
    elif further:
        further[0] = further[0].removeprefix("(")
    if further and "".join(further).count(")") > "".join(further).count("("):
        further[-1] = re.sub(r"\)(?=[^()]*$)", "", further[-1])
    return [first, *(sentence.strip(" .") for sentence in further)]


def sense(text: str, head: str) -> dict:
    """One meaning: its words, with the examples and pointers in parentheses taken out."""
    out = {"tags": [], "usage": [], "notes": [], "literal": [], "limits": []}
    text = text.strip()
    limited = re.match(r"\(([^(){}]*)\)\s*(?=(?:s|adj|adv|vb|interj|pron|conj|postp|tr|intr)\.)", text)
    if limited:                                                      # — (gram.) s. The predicate
        text = text[limited.end():]
        limited = label_words(limited.group(1))
    while taken := take_word_class(text):                            # adj. or s.
        out["tags"] += taken[0]
        text = taken[1].strip(" ,")
    text = re.sub(r"^pl\.\s+(?=[^\W\d_])", "(plural) ", text)        # s. pl. Cattle, quadrupeds
    if limited:
        text = f"({limited}) {text}"
    text = re.sub(r"^Exclam\.\s+(?!of)", "exclamation: ", text)
    governs = re.match(r"c\. (?:(?:obl|dir|gen)\.(?: or )?)*(?:\{[^{}]*\}(?:,? (?:or|and) )?)*[.,]?\s*(?=\S)", text)
    if governs:                                                      # postp. c. {ko}. Besides, in addition to
        out["limits"].append(governs.group(0).strip(" ,."))
        text = f"⟦0⟧ {text[governs.end():]}"
    text, *further = sentences(text)
    kept, last = [], 0
    for start, end in groups(text, "(", ")"):
        content = text[start + 1:end - 1].strip()
        example = re.search(r"(?:^|[,:—]?\s*(?:usu\. |as )?)e\. ?g\. ?[-*'\"]?\{", content)
        same = re.search(r"[;:,]?\s*(=\s*(?:usu\.|more usu\.|l\.|pop\.)?\s*[-*]?\{.*)$", content)
        if example:                                                 # (of water: e.g. {…} …)
            out["usage"].append(content[example.start():].strip(" ,:—"))
            content = content[:example.start()].strip(" ,:—")
        elif same and same.start() and not POINTER.match(content):   # (usu. built of stone: = {pāṭi})
            out["notes"].append(same.group(1))
            content = content[:same.start()].strip()
        words = f"({content})" if example or same else None
        if not content or re.fullmatch(QV, content):
            words = ""
        elif label_set(content) or content.lower().rstrip(".") in SENSE_LABELS:
            words = f"({label_words(content)})"
        elif POINTER.match(content) and RESTRICTION.match(content):  # be necessary (c. inf.)
            out["limits"].append(content.strip(" ;,"))
            words = f"⟦{len(out['limits']) - 1}⟧"
        elif POINTER.match(content):
            out["notes"].append(content.strip(" ;,"))
            words = ""
        elif content.startswith("lit."):
            out["literal"].append(plain(content[4:]).strip(" ';—"))
            words = ""
        if words is not None:
            kept.append(text[last:start] + words)
            last = end
    text = "".join(kept) + text[last:]
    found = re.search(r"[.;,]?\s*=+\s*((?:usu\.|more usu\.|l\.|pop\.)?\s*[-*]?\{[^{}]*\}.*)$", text) or re.search(
        r"[.;,:]?\s*(v\.\s?(?:s\.v{1,2}\.)?\s*-?\{[^{}]*\}[\s.]*)$", text)
    if found:                                                        # a meaning given as "= X q.v.", or a pointer
        out["notes"].append(("" if found.group(1).startswith("v") else "= ") + found.group(1))
        text = text[:found.start()]
    for pattern in (EXAMPLE, EMBEDDED):                              # Half, in {a° kapāl dukhnu} the head to ache
        found = pattern.search(text)
        if pattern is EMBEDDED and found:                            # the third highest throw in {khope}
            phrase = re.match(r"[^{}]*\{([^{}]*)\}", text[found.start():]).group(1)
            if "°" not in phrase and fold(head.strip("-"))[:3] not in fold(phrase):
                found = None
        if found and not any(a < found.start() < b for a, b in groups(text, "(", ")")):
            out["usage"].insert(0, text[found.start():].strip(" ,;:."))
            text = text[:found.start()]
    text = re.sub(rf"\s*{QV}(?=\W|$)", " ", text)
    out["usage"] += further
    text = re.sub(r"^\? (?=\w)", "(?) ", tidy(spell_out(text)).lstrip(" .,;:"))
    text = re.sub(r"(?<!etc)(?<!A\.D)(?<!B\.C)\.*$", "", text).strip(" ,;:")
    if re.fullmatch(r"\([^()?]*\)", text):                          # (mil.) = {naik}: the label belongs to the synonym
        named = next((i for i, note in enumerate(out["notes"]) if note.startswith("=")), None)
        out["notes"].append(f"{text} {out['notes'].pop(named)}" if named is not None else text[1:-1])
        text = ""
    out["text"] = "" if text == "(?)" or not re.sub("⟦[^⟧]*⟧", "", text).strip() else lower_first(text)
    if not out["text"]:
        out["notes"] += out["limits"]
        out["limits"] = []
    out["text"] = re.sub("⟦([0-9])⟧", lambda m: f"⟦{plain(spell_out(out['limits'][int(m.group(1))]))}⟧", out["text"])
    return out


def definition(text: str, head: str, started: bool = True) -> dict:
    """Meanings, phrases and remarks of the text after the opening (``started``: a meaning comes first)."""
    out = {"senses": [], "usage": [], "notes": [], "literal": [], "tags": [], "limits": []}
    mode, previous = "sense", ""
    for i, part in enumerate(split_dashes(text)):
        if not part.strip(" .;,"):
            continue
        if i == 0 and started:
            pass
        elif REMARK.match(part):
            out["usage"].append(part)
            previous = part
            continue
        elif (USAGE.match(part) and not re.match(r"\([^()]*\)\s*(?:s|adj|adv|vb)\.", part)) \
                or re.fullmatch(r"\([A-Z].*[a-z)]\. [A-Z].*\)[\s.]*", part):
            mode, previous = "usage", part
            out["usage"].append(part)
            continue
        elif mode == "usage" and previous.endswith(";") and (        # a second meaning of the same phrase
                take_word_class(re.sub(rf"^(?:{ITALIC}[\s,]*)+", "", previous)) if take_word_class(re.sub(r"^\([^()]*\)\s*", "", part))
                else re.match(r"[a-z(\"']", part)):
            out["usage"][-1] += " " + part
            previous = part
            continue
        mode, previous = "sense", part
        read = sense(part, head)
        if read["text"]:
            out["senses"].append(read["text"])
        for key in ("usage", "notes", "literal", "tags", "limits"):
            out[key] += read[key]
    if len(out["senses"]) == 1 and ";" not in re.sub("⟦[^⟧]*⟧", "", out["senses"][0]):
        out["senses"] = [lower_first(tidy(re.sub("⟦[^⟧]*⟧", "", out["senses"][0])))]
        out["notes"] = out["limits"] + out["notes"]
    out["senses"] = [text.replace("⟦", "(").replace("⟧", ")") for text in out["senses"]]
    return out


# ---------------------------------------------------------------- a whole article

def phrase_list(text: str) -> tuple[list[str], str]:
    """The phrases at the start of ``{ukhaṇḍa garnu} or {dinu} to do one's utmost``."""
    out = []
    while True:
        found = re.match(r"\s*(-?\{[^{}]*\})", text)
        if not found:
            return out, text
        out.append(plain(found.group(1)))
        text = text[found.end():]
        more = re.match(r"\s*(?:,|\bor\b|\band\b|\bra\b)\s*(?=-?\{)", text)
        if not more:
            return out, text
        text = text[more.end():]


def read_article(article: str) -> dict:
    """Everything the importer needs from one article of the dictionary or of its addenda."""
    text = split_article(normalise(article))
    rest = text["rest"]
    spans = groups(rest, "[", "]")
    body = rest[:spans[0][0]] if spans else rest
    body = re.sub(r"\{[^{}]*\}", lambda m: re.sub(r"(?<=[\w°]) - ?(?=\w)", "-", m.group()), body)    # {m° -gāi}
    found, left = opening(body)
    record = {
        "head": text["head"], "homonyms": text["homonyms"], "kind": "entry", "targets": [], "what": "",
        "labels": list(dict.fromkeys(found["labels"])), "tags": found["tags"], "variants": found["variants"],
        "inflection": found["inflection"], "synonyms": found["synonyms"], "queried": found["queried"],
        "senses": [], "usage": [], "notes": [], "literal": found["literal"], "phrases": [],
        "etymology": [rest[a + 1:b - 1].strip() for a, b in spans],
        "after": rest[spans[-1][1]:].strip(" .") if spans else "",
    }
    started = True
    if found["variants"] and found["variants"][-1]["article"] and re.match(r"[\s.]*(?:—|$)", left):
        record["kind"] = "see"                                       # X, l. {Y} q.v.
        record["targets"] = references(found["variants"][-1]["form"])[0]
        started = False
    match = REFERENCE.match(left) or OF_FORM.match(left)
    if match:
        if "what" in match.groupdict():
            record["kind"], record["what"] = "form", match["what"].strip(" ,")
            left = left[match.start("ref"):]
            left = re.sub(r"^past part\. of ", "", left)
        else:
            sign = match["sign"]
            record["kind"] = "see" if sign.lower().startswith("v") else "equals"
            record["what"] = sign
            left = left[match.end():]
        record["targets"], left = references(left)
        started = False
        left = re.sub(rf"^\s*[,.]?\s*{QV}(?=\W|$)", "", left)
        deeper = re.match(r"\s*,?\s*(?:v\.? ?s\.? ?v{1,2}\.|v\.|s\.v\.)\s*", left)
        if deeper:                                                   # = {andejā}, v.s.v. {andeśa}
            beyond, left = references(left[deeper.end():])
            record["further"] = beyond
        deeper = re.match(r"\s*,?\s*(?:past|obl\. and pl\.|pl\.)\s*of\s*", left)
        if deeper:
            beyond, left = references(left[deeper.end():])
            record["further"] = beyond
        left = re.sub(rf"^\s*{QV}(?=\W|$)", "", left)
        if left.strip(" .,;") and not re.match(r"\s*[.;,]*\s*—", left):
            left = "— " + left.lstrip(" .,;")
    elif PHRASE.match(left):
        match = PHRASE.match(left)
        record["kind"], record["what"] = "phrase", left[:match.end()].strip()
        left = left[match.end():]
        number = rf"\s?[{SUPERSCRIPT}](?:\s?,\s?[{SUPERSCRIPT}])*"
        listed = re.fullmatch(rf"((?:\s*-?\{{[^{{}}]*\}}(?:{number})?[\s.,;—]*(?:or |and |ra )?)+)(?:{QV}|v\.\s?s\.v{{1,2}}\.?)?[\s.]*", left)
        if listed:                                                   # in {luṭ-pāṭ}. — {piṭ-pāṭ} qq.v.
            record["phrases"] = [plain(f) for f in re.findall(r"-?\{[^{}]*\}", listed.group(1))]
            record["targets"] = references(listed.group(1))[0] if re.search(rf"\}}{number}", listed.group(1)) else []
            left = ""
        else:
            record["phrases"], left = phrase_list(left)
            more, left = opening(left)                               # in {tane boṛi}, s. A kind of bean
            record["tags"] = record["tags"] + more["tags"]
            record["labels"] += more["labels"]
            record["inflection"] += more["inflection"]
            record["literal"] += more["literal"]
            record["phrases"] += [v["form"].strip("{} ") for v in more["variants"]]
        record["phrases"] = [expand_headword(p, text["head"]) for p in record["phrases"]]
        pointer = REFERENCE.match(left)
        if pointer:                                                  # in {lumre jhumre} v. {lumre}
            record["targets"], left = references(left[pointer.end():])
        elif re.match(rf"\s*(?:{QV}|v\.s\.v{{1,2}}\.?)(?=\W|$)", left) or not left.strip(" .,;"):
            record["targets"] = record["targets"] or [(phrase, "") for phrase in record["phrases"]]
        if record["targets"]:
            started = False
            left = re.sub(rf"^[\s,]*(?:{QV}|v\.s\.v{{1,2}}\.?)(?=\W|$)", "", left)
            if left.strip(" .,;") and not re.match(r"\s*[.;,]*\s*—", left):
                left = "— " + left.lstrip(" .,;")
    remark = re.fullmatch(r"\W*(\((?!l\.|pop\.|mil\.|only)[^()]*\{.*\))[\s.]*", left) if not started else None
    if remark:                                                       # {māgnu} q.v. (the form {māṅnu} is used …)
        record["usage"].append(remark.group(1).strip("()"))
        left = ""
    read = definition(left, text["head"], started) if left.strip(" .,;") else {}
    record["notes"] += found["notes"]
    for key in ("senses", "usage", "notes", "literal", "tags"):
        record[key] = [expand_headword(value, text["head"]) for value in record[key] + read.get(key, [])]
    record["tags"] = list(dict.fromkeys(record["tags"]))
    return record
