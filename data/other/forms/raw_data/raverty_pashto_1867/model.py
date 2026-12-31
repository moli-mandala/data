"""Turn a parsed paragraph into rows, entry texts and an audit line."""

from __future__ import annotations

import re
import unicodedata as ud
from collections import Counter, defaultdict
from dataclasses import dataclass

import parse as P
import transcribe as T

SOURCE_ID = "raverty1867"
LANGUAGE = "Psht"

# ---------------------------------------------------------------- Pashto spelling

NATIVE = str.maketrans({
    "ك": "ک", "گ": "ګ", "ٿ": "ټ", "ڙ": "ړ", "ڑ": "ړ", "ڐ": "ډ", "ڈ": "ډ", "ڻ": "ڼ", "ځ": "څ",
    "ې": "ي", "\u200c": "", "\u200d": "", "]": "", "<": "", ">": "", "?": "",
})


#: The letters that Raverty's printer used for Urdu, and DSAL's Pashto gāf in a Persian word.
FOREIGN = str.maketrans({"ٿ": "ٹ", "ڐ": "ڈ", "ڙ": "ڑ", "ګ": "گ", "ك": "ک", "\u200c": "", "\u200d": ""})


def foreign(text: str) -> str:
    """An Urdu, Persian or Arabic word in the letters that are used for these languages today."""
    return ud.normalize("NFC", text).translate(FOREIGN).strip(" .,;")


def native(text: str) -> str:
    """One code for each letter of the print; a vowel sign stands on its letter."""
    text = ud.normalize("NFC", text).translate(NATIVE)
    text = re.sub(r"\s+(?=[\u064b-\u0652])", "", text)
    text = re.sub(r"\u064d(?=\u0650)|\u064d(?=ي)", lambda m: "" if text[m.end():m.end() + 1] == "\u0650" else "\u0650", text)
    text = re.sub(r"([\u064b-\u0652])\1+", r"\1", text)
    return re.sub(r"\s+", " ", text).strip(" .,:;")


# ---------------------------------------------------------------- word classes

CLASS_TAG = "Pashto-noun-class-{}"
_LABELS = [
    (r"s[.,]? ?prop|s[ .,]*m[ .,]*prop", "noun proper-noun"),
    (r"s[ .,]*m[ .,]*(?:and|or) (?:s[ .,]*)?f", "noun mf"),
    (r"s[ .,]*m", "noun m"), (r"s[ .,]*f", "noun f"), (r"s\. ?pl", "noun pl"),
    (r"s\.?", "noun"), (r"Sing\.?", "noun sg"),
    (r"(?:n\.|noun) ?adj", "adj"), (r"adj", "adj"), (r"adv", "adv"),
    (r"(?:sub\. )?verb\.? ?trans", "verb tr"), (r"(?:sub\. )?verb\.? ?intrans", "verb intr"),
    (r"(?:sub\. )?verb\.? ?pass", "verb pass"), (r"sub\. ?verb", "verb copula"),
    (r"int\.? pron?|interrog\. pron?", "pron interr"), (r"int", "interj"),
    (r"prep\. or post", "prep postp"), (r"prep", "prep"), (r"post", "postp"), (r"conj", "conj"),
    (r"prox\. dem\. pron?", "pron demonstrative prox"),
    (r"(?:rem|remote)[a-z.]* dem\. pron?", "pron demonstrative dist"),
    (r"dem\. pron?", "pron demonstrative"), (r"pers\. pron?", "pron personal"),
    (r"(?:indef|ind)\. pron?", "pron indef"), (r"rel\. pron?", "pron relative"),
    (r"poss\. pron?", "pron poss"), (r"pron?", "pron"),
    (r"neg\. part", "part neg"),
    (r"act\.? ?part|part\. act", "participle"), (r"past\.? ?part", "participle pp"),
    (r"pres\. ?part", "participle pres"), (r"part", "part"),
]
_LABELS = [(re.compile(pattern, re.I), tags) for pattern, tags in _LABELS]


def label_tags(label: str) -> list[str]:
    label = re.sub(r"\s+", " ", label).strip(" .,:;()")
    for pattern, tags in _LABELS:
        if pattern.match(label):
            return tags.split()
    raise ValueError(f"unknown word class {label!r}")


def merge(*groups) -> list[str]:
    out = list(dict.fromkeys(tag for group in groups for tag in group))
    if "mf" in out or ("m" in out and "f" in out):
        out = [t for t in out if t not in ("m", "f", "mf")]
        out.insert(out.index("noun") + 1 if "noun" in out else 0, "mf")
    return out


# ---------------------------------------------------------------- meanings

SENSE = re.compile(r"(?:^|(?<=[\s.;,?!)]))(?<!\d, )([1-9]|1[0-2])\. ?(?=\S)")
_LABEL = re.compile(
    r"\s*(?:(?:as|also|or|and|used(?: as)?|vocative) )*(?P<label>" + P.LABEL + r")(?: ?(?P<cls>" + P.CLASS
    + r"))?(?:,? (?:and|or) (?P<label2>" + P.LABEL + r")(?: ?" + P.CLASS + r")?)?[,.]?\s*(?:" + P.LECT
    + r")?\s*", re.I)
# "…, inaccurate; adv. Inopportunely, improperly"
_INNER = re.compile(
    r"(?<!\d)[;:,.]\s*(?:and )?(?=(?:as |also )?(?:adv|adj|s\.m|s\.f|interj)\.,? ?(?:" + P.CLASS
    + r")? ?[A-Z])|(?<=!) (?=Part\.)")
# "Pl. Muddy, or turbid water": the word is used in the plural only
_NUMBER = re.compile(
    r"\s*(?P<pl>Pl\.(?: ?" + P.CLASS + r")? ?)?(?P<lect>" + P.LECT + r")?,? ?(?=[A-Z(])")
_ENG = re.compile(r"\(Eng\.,?[^()]*\)\s*")
WORD = re.compile(r"«(\d+)»")
# ⁅5⁆: the piece of the paragraph that follows a meaning directly ("Also written «…»")
LINK = re.compile(r"⁅(\d+)⁆")


class Lexicon:
    """The headwords by Pashto spelling, to read a word that a meaning quotes in script only."""

    def __init__(self) -> None:
        self.by_native: dict[str, dict[str, None]] = defaultdict(dict)

    def add(self, spelling: str, roman: str) -> None:
        if spelling and roman:
            self.by_native[spelling][T.house(spelling, roman)] = None

    def read(self, spelling: str) -> str:
        found = list(self.by_native.get(native(spelling), ()))
        return found[0] if len(found) == 1 else ""


def quoted(text: str, words, lexicon: Lexicon | None = None, script: bool = False,
           modern: bool = True) -> str:
    """The marked string as plain text: Pashto words in Jambu's letters, English names plain.

    With ``script`` the Pashto spelling stands before the reading.  ``modern=False`` is for the
    words of an Urdu, Persian or Arabic origin.
    """

    def word(m: re.Match) -> str:
        spelling, roman = words[int(m[1])]
        spelling = native(spelling) if modern else foreign(spelling)
        said = T.house(spelling, roman[0].lower() + roman[1:]) if roman else (lexicon.read(spelling) if lexicon else "")
        if roman[:1].isupper():
            said = said[:1].upper() + said[1:]
        if script:
            return f"{spelling} {said}".strip()
        return said or spelling

    text = re.sub(r"\{([^}]*)\}", r"\1", text)
    text = text.replace("⟦", "").replace("⟧", "")
    out, at = [], 0
    for m in WORD.finditer(text):
        out += [T.english(text[at:m.start()]), word(m)]
        at = m.end()
    out.append(T.english(text[at:]))
    return "".join(out)


class Names:
    """Which words keep their capital at the beginning of a meaning.

    Every meaning starts with a capital in the book. A word is a name when the book prints it with
    a capital elsewhere too, inside a sentence, and more often than without one.
    """

    ALWAYS = set("""
        I Alexander Alexandria Antichrist Aristotle Chrysanthemum Easter Egypt Europe Friday Gog Greece Jehovah
        Monday Nimrod Pharoah Plato Rome Saturday Solomon Sunday Syria Thursday Tuesday Wednesday
    """.split())
    NEVER = {"Oh", "Pewter", "Vermicelli", "Faintness", "Thoughtlessness", "The", "We", "Assisting"}
    # words divided at the end of a line that the book has nowhere else
    ONE_WORD = set("""
        backgammon background blackhead braggadocio deflower dockyard doorway footstep ingraft outstretched outwork
        overbalanced overdone overshoot pasteboard quicksilver ramrod reinstate reinstated stepmother
        thoroughfare wardrobe
    """.split())

    def __init__(self, texts, whole=()) -> None:
        self.upper: Counter = Counter()
        self.lower: Counter = Counter()
        self.words: Counter = Counter()                       # how often the book has "handmaid", "hand-maid"
        for text in texts:
            for m in re.finditer(r"(?<=[a-z,;)'’ʼ] )([^\W\d_][^\W\d_'’ʼ-]*)", text):
                (self.upper if m[1][0].isupper() else self.lower)[m[1].lower()] += 1
        for text in whole:
            self.words.update(re.findall(r"[a-z]+(?:-[a-z]+)*(?![a-z]*- )", text.lower()))

    def rejoin(self, text: str) -> str:
        """``out- cry``, divided at the end of a line: ``outcry``; ``looking- glass``: ``looking-glass``."""

        def joined(m: re.Match) -> str:
            one, two = (m[1] + m[2]).lower(), f"{m[1]}-{m[2]}".lower()
            return m[1] + ("" if one in self.ONE_WORD or self.words[one] > self.words[two] else "-") + m[2]

        return re.sub(r"\b([A-Za-z]+)- (?!(?:and|or|to)\b)([a-z]+)", joined, text)

    def keeps(self, word: str) -> bool:
        low = word.lower()
        return word not in self.NEVER and (word in self.ALWAYS or self.upper[low] > self.lower[low])

    def lower_first(self, text: str) -> str:
        m = re.match(r"([\"“‘ʻ(\[]*)([^\W\d_][^\W\d_'’ʼ]*)", text)
        if not m or self.keeps(m[2]) or (len(m[2]) > 1 and m[2].isupper()):
            return text
        return text[:m.start(2)] + m[2][0].lower() + text[m.start(2) + 1:]

    def lower_all(self, text: str) -> str:
        """The capitals with which a meaning begins, also behind "(fig.)", "(E.)" or "(lit. …),"."""
        text = _BRACKET.sub(lambda m: m[1] + self.lower_first(m[2]), self.lower_first(text))
        if m := re.match(r"(\([^()]*\)),? (?=[^\W\d_])", text):
            text = f"{m[1]} {self.lower_first(text[m.end():])}"
        return text


_BRACKET = re.compile(r"(\((?:(?:lit|met|fig)\.? (?!To\b.*\) To\b)|(?:lit|met|fig|[mnv]|Eastern|Western|adj|adv|interj|part|in comp|in medicine"
                      r"|in law sense|in composition)\.?\),? ))([\"“‘ʻ]*[^\W\d_]+)")
# what is left of a printed form at the end of a meaning: "…, a boar; (Fem.)", "…, amiable. Pl.", "… . 2."
# A full stop before a small letter is a comma ("A run. a gallop"), except after these.
_STOP = re.compile(r"\b(?!(?:etc|lit|met|fig|pec|viz|lbs|Matt|dimin|corrup|compos|comp|adj|adv|trans|intrans|neut)\."
                   r"|[Pp]ush\. and Pers)([A-Za-z]{3,})\. (?=[a-z])")
_LEFT_OVER = re.compile(r"(?:[;,.]? \(?(?:Pl|Sing|Fem|Masc)\.?\)?\.?|[.;,] \d|,? ?\(?which see\)?|\bPl)$")


# A full stop after these does not end a sentence.
_ABBREVIATION = re.compile(
    r"(?:\b(?:St|No|lit|met|[Ff]em|[Mm]asc|dimin|dim|corrup|s\.m|s\.f|s|i\.e|e\.g|adj|adv|v|Eng|Roxb|Rox|Buch|sing|pl|trans|intrans|comp"
    r"|compos|S(?:ing)?|Pl|pers|part|interj|prep|vol|Capt|Phr|Ex|[A-Z])|\d(?:st|nd|rd|th))$")
_REMARK = re.compile(
    r"\(?(?:It|This|They|These|There|Its|Used|Sometimes|Applied|Particularly|According|See|For|When|During"
    r"|Some|If|His|He|English|Only used|May also|On the|At these|Amongst them|In (?!composition, )"
    r"|Also(?! used substantively, A)|The (?:sing|Sing|plural|inflections|infinitive|other|sound|word|term"
    r"|verb|mode|people|Afg|president|former|corresponding|cake|past|public|singular|name also|president)"
    r"|S(?:ing)?[.,]* (?:and|not|form)|Sing\.|With other|A word used)\b")


_SUBSTANTIVE = re.compile(r"(?:Also )?[Uu]sed (?:substantively|as (?:a )?subs[a-z.]*),? ?(?P<label>" + P.LABEL
                          + r")? ?(?P<cls>" + P.CLASS + r")?[ .,;]*$")


# "To gather, etc. (applied to grain)": the sentence goes on behind "etc."
_GOES_ON = re.compile(r"\((?!(?:adj|adv|n|v|s|m|f|interj|prep|met|fig|lit|pl|sing|fem|masc|act|past|pres|from|corrup)\b)[a-z]")


def sentences(text: str) -> list[str]:
    """Split at full stops outside brackets, but not after an abbreviation."""
    out, depth, start = [], 0, 0
    for m in re.finditer(r"[()]|\.\s+(?=[A-Z(\"“ʻ«])", text):
        if m[0] == "(":
            depth += 1
        elif m[0] == ")":
            depth = max(0, depth - 1)
        elif not depth and not _ABBREVIATION.search(text, start, m.start()) \
                and not (text.endswith("etc", 0, m.start()) and _GOES_ON.match(text, m.end())):
            out.append(text[start:m.start() + 1])
            start = m.end()
    out.append(text[start:])
    return [x for x in out if x.strip(" .,;:")]


@dataclass
class Meaning:
    senses: list[str]
    tags: list[str]
    remarks: list[str]             # marked text, still to be written out

    @property
    def text(self) -> str:
        return "; ".join(self.senses)


def split_senses(gloss: str) -> list[str]:
    """``1. … 2. … 3. …`` (the Addenda go on with the number that the entry had reached)."""
    out, at = [], 0
    for m in SENSE.finditer(gloss):
        out.append(gloss[at:m.start()])
        at = m.end()
    out.append(gloss[at:])
    return [x.strip() for x in out if x.strip(" .,;")]


_POS = ("noun", "adj", "adv", "verb", "interj", "prep", "postp", "conj", "pron", "part", "participle")
_SHOWN = {"noun": "n.", "verb": "v.", "participle": "part.", "interj": "interj.", "part": "part."}


def shown_class(tags: list[str], of_word: list[str]) -> str:
    """``(adj.) `` before a sense whose word class is not that of the headword."""
    own = [t for t in tags if t in _POS]
    if own and own[0] not in of_word:
        return f"({_SHOWN.get(own[0], own[0] + '.')}) "
    gender = [t for t in tags if t in ("m", "f")]
    if gender and own and gender[0] not in of_word and "mf" not in of_word:
        return f"({gender[0]}.) "
    return ""


#: Labels before a sense, as they read once the capitals are lowered.
_BESIDE = (("(pushto)", "(in Pashto)"), ("(push. and Pers.)", "(Pashto and Persian)"))


def tidy(text: str) -> str:
    text = re.sub(r" ?-- ?", "—", re.sub(r"\s+", " ", text)).strip(" ,;:")
    while m := _LEFT_OVER.search(bare := text.rstrip(" .,;:")):
        text = bare[:m.start()]
    for short, long in (("(E.)", "(Eastern)"), ("(W.)", "(Western)")):
        text = text.replace(short, long)
    text = re.sub(r"ʻ([^ʻʼ]+)ʼ(?!\w)", r"“\1”", text)
    text = re.sub(r"[.,;:]? (?:as|as also|or|and|also)$", "", text)
    text = _STOP.sub(r"\1, ", text)
    text = re.sub(r" (?=[,.;:?!)])|(?<=\() ", "", text)
    text = re.sub(r"\.\s*\.$|[.,]+(?=[;,])", lambda m: m[0][-1] if m[0].endswith(".") else "", text)
    text = re.sub(r"(?<!etc)(?<!\b[A-Z])\.$", "", text).strip(" ,;:")
    return re.sub(r"\betc(?![.\w])", "etc.", text)


def meaning(gloss: str, words, names: Names, lexicon: Lexicon, of_word: list[str] = ()) -> Meaning:
    out = Meaning([], [], [])
    for part in split_senses(_ENG.sub("", gloss)):
        for piece in _INNER.split(part):
            for n, sentence in enumerate(sentences(piece)):
                tags = []
                while True:
                    m = _LABEL.match(sentence)
                    # "part" and "int" are also English words: only as a label with a full stop
                    if not m or not (m["label"].strip()[-1:] in ".,:" or m["cls"]):
                        break
                    tags += label_tags(m["label"]) + (label_tags(m["label2"]) if m["label2"] else [])
                    if m["cls"]:
                        tags += [CLASS_TAG.format(x) for x in re.findall(r"\d", m["cls"])]
                    sentence = sentence[m.end():]
                if n and not tags and _REMARK.match(sentence):
                    m = _SUBSTANTIVE.match(sentence)
                    if m:
                        out.tags += ["noun", *(label_tags(m["label"]) if m["label"] else []),
                                     *(CLASS_TAG.format(x) for x in re.findall(r"\d", m["cls"] or ""))]
                    else:
                        out.remarks.append(sentence)
                    continue
                if m := _NUMBER.match(sentence):
                    tags += ["pl"] if m["pl"] else []
                    sentence = sentence[m.end():]
                out.tags += tags
                text = tidy(quoted(LINK.sub("", sentence), words, lexicon))
                if text.strip(" ()"):
                    text = names.lower_all(names.rejoin(text))
                    for short, long in _BESIDE:
                        text = text.replace(short, long)
                    out.senses.append(shown_class(tags, of_word) + text)
    return out
