"""Take one entry apart: spellings, meanings, equations, origins, comparisons, participles and run-on compounds.

An entry reads "ālisu. 1. = ಆಲಯಿಸು, etc. to listen (My.; Te. ಆಲಿಂಚು). P. p. ಆಲಿಸಿ. ಕಿವಿಯಿಂದ ಆಲಿಸಿದನು (Bp. 3, 4). 2, …": English is
meaning, Kannada is a word named or a quotation, and what stands in parentheses are references, comparisons or remarks.
``Reader`` goes through it from left to right and keeps in ``mode`` what the next Kannada words belong to. Quotations are
dropped. README.md lists the fields of the result.
"""

from __future__ import annotations

import difflib
import re

from kannada import roman, sounds, syllables
from markup import KANNADA, KN, compound_starts, depths, flat, headword, plain
from references import AUTHORITY, NUMBERED, REFERENCE, SENSE, WORK, cited, named, senses_named, skip_references

LETTER = r"[A-Za-zÀ-ɏḀ-ỿ]"
INDIAN = "(?:T|M|Te|Tu|Mhr|H|Sk)"
LANGUAGE = "(?:T|M|Te|Tu|Mhr|H|Sk|Br|E)"
REGION = r"My|C|S\. ?Mhr|Bḍ|Mg|Mḍb"
BOOK = "book"                                                    # stands among the regions of a sense that a book quotes


def _roman(kannada: str) -> str:
    return roman(re.sub(r"\s+", " ", kannada))


def _words(kannada: str) -> list[str]:
    """The words of a list: "ಆಡು, ಆಟ." gives ಆಡು and ಆಟ, "ಪಂ -, ಪಸು" ಪಂ- and ಪಸು."""
    parts = (re.sub(r"^[\s.\-–]+(?=.)|[\s.,;!?]+$", "", part).strip() for part in re.split("[,;/]", kannada))
    return [re.sub(r"[\s-]*-$", "-", part) for part in parts if re.search(KANNADA, part)]


# ------------------------------------------------------------------------------------------------- parentheses


class Token:
    """Kannada words (K), the inside of a pair of parentheses (P) or other text (T), with the style of each character."""

    __slots__ = ("kind", "text", "style")

    def __init__(self, kind: str, text: str, style: str):
        self.kind, self.text, self.style = kind, text, style


def _closing(text: str, at: int) -> int | None:
    depth = 0
    for end in range(at, len(text)):
        depth += (text[end] == "(") - (text[end] == ")")
        if depth == 0:
            return end
    return None


def _is_aside(bracket: Token) -> bool:
    """Square brackets are additions of the revised edition. A list of cognates or references in them is no meaning."""
    if re.match(r"\s*(?:(?:T|M|Te|Tu|Mhr|H|Sk|E)\b|(?:too )?colloq)", bracket.text):
        return True
    only = all(kind in ("reference", "region", "cognate") for kind, _ in pieces(bracket))
    return only and not re.match(rf"\s*[—-]?\s*{KANNADA}", bracket.text)


MOVED = "m"                                                      # the style of a comma that stood in the Kannada tag before it


def tokens(text: str, style: str) -> list[Token]:
    out: list[Token] = []
    at, size = 0, len(text)
    while at < size:
        if text[at] == "(":
            end = _closing(text, at)
            if end is None:                                      # never closed: it ends with its sentence
                stop = re.search(r"\.(?=\s|$)", text[at:])
                end = at + stop.start() if stop else size - 1
                out.append(Token("P", text[at + 1 : end], style[at + 1 : end]))
                at = max(end, at + 1)
            else:
                out.append(Token("P", text[at + 1 : end], style[at + 1 : end]))
                at = end + 1
            continue
        if text[at] in "[]":
            end = text.find("]", at) if text[at] == "[" else -1
            if end > 0 and _is_aside(inside := Token("P", text[at + 1 : end], style[at + 1 : end])):
                out.append(inside)
                at = end + 1
            else:
                at += 1
            continue
        kind, end = "K" if style[at] == "k" else "T", at + 1
        while end < size and text[end] not in "([]" and (style[end] == "k") == (kind == "K"):
            end += 1
        if kind == "K" and "=" in text[at:end]:
            start = at
            for sign in re.finditer(r"\s*=\s*", text[at:end]):
                if at + sign.start() > start:
                    out.append(Token("K", text[start : at + sign.start()], style[start : at + sign.start()]))
                out.append(Token("T", " = ", "ttt"))
                start = at + sign.end()
            if start < end:
                out.append(Token("K", text[start:end], style[start:end]))
        else:
            out.append(Token(kind, text[at:end], style[at:end]))
        at = end
    for word, after in zip(out, out[1:]):                        # "<kn>ಸರಭಸಂ,</kn> with great speed": the comma is English
        if word.kind != "K" or after.kind != "T" or re.match(r"\s*(?:\d|etc)", after.text):
            continue
        mark = re.search(r"\s*[,;]\s*$", word.text)
        if mark and mark.start():
            after.text, after.style = mark[0] + after.text, MOVED * len(mark[0]) + after.style
            word.text, word.style = word.text[: mark.start()], word.style[: mark.start()]
    return out


# words that say nothing about the meaning
SMALL_WORDS = set(
    """cf. see also as or and of in only not etc. etc one occasionally rare rarely q. v. s. the a an fr. from by sum. twice
    under is to fem. adj. o. r. rs. e. g. i. for with at on perhaps probably No. no. Nos. sic ! ? & which used it p. n. m. f.
    ps. P. other reading readings mss. MS. MSS. both two instead cf = abbr. I II III IV V VI VII VIII IX X XI B A commentary
    Cm. text .""".split()
)
# "an inner (under) garment", "to put to (or in)": such words belong to the meaning if nothing else stands in the bracket
ONLY_SMALL_WORDS = re.compile(r"(?!(?:twice|occasionally|rarely|rare|sic|text|commentary)\b)[a-z]+(?: [a-z]+)*(?: etc\.)?")
VERSE = re.compile(
    r"\s*(?:[IVX]+,\s*)?\d+[a-z]?(?:[\s,.:&–-]+\d+[a-z]?)*\.?\s*(?:va\.?|seq\.?|sum\.?|v\.)?(?=\W|$)"
    # but "(24 minutes)", "(1 Rupee 7 As.)", "(4 and two-third āṇas)" count something
    r"(?!\s*(?:Rupee|minutes|rudras|aṇes|and two-third))"
)
LEADS = (
    ("participle of", re.compile(r"P\. ?ps?\.? of ")),
    ("see", re.compile(r"cf\.|cf\b|see\b|compare\b|s\. ")),
    ("from", re.compile(r"fr\. ")),
    ("tadbhava of", re.compile(r"(?:Tbh|Tadbhava)\.? of ")),
    ("equals", re.compile("=")),
)
GRAMMAR = re.compile(r"v\. ?[ti]\.?|adj\.?|fem\.?|masc\.?|neut\.?")
COGNATE = re.compile(
    rf"(?:My\.|C\.|S\. ?Mhr\.|[\s,])*((?:T|M|Te|Tu|Mhr|H|Sk|Br|E)\.,?\s*(?:(?:and|or|&|also)?\s*(?:T|M|Te|Tu|Mhr|H|Sk|Br|E|R|Si"
    rf"|My|C|S\. ?Mhr|Z)\.,?\s*)*)(?:also )?[-(]?({KANNADA}.*)?$",
    re.S,
)
COGNATE_MEANING = re.compile(r"(?:My\.,?\s*|C\.,?\s*)*(?:(?:T|M|Te|Tu|Mhr|H|Sk|Br)\.,?\s*)+(?:also )?[a-z(]")


def pieces(token: Token) -> list[tuple[str, object]]:
    """The parts of a parenthesis, which semicolons divide: [(kind, value)]."""
    if not re.match(r"\s*\[[^\]]*$", token.text):                 # brackets inside only mark the revised edition's additions
        kept = [at for at, char in enumerate(token.text) if char not in "[]"]
        token = Token("P", "".join(token.text[at] for at in kept), "".join(token.style[at] for at in kept))
    out: list[tuple[str, object]] = []
    inside = depths(token.text)
    cuts = [-1, *(at for at, char in enumerate(token.text) if char == ";" and inside[at] == 0), len(token.text)]
    last = ""
    for start, end in zip(cuts, cuts[1:]):
        part, style = token.text[start + 1 : end], token.style[start + 1 : end]
        if label := re.match(rf"\s*({GRAMMAR.pattern}),\s*(?=\S)", part):   # "(v. i., as the skin of animals, My.)"
            out.append(("grammar", label[1]))
            part, style = part[label.end() :], style[label.end() :]
        if not part.strip():
            continue
        kind, value = _piece(part, style, last)
        if kind in ("text", "reference"):
            regions = re.findall(rf"(?:^|[\s,;])({REGION}|colloq)\.", part)
            regions += [BOOK] if AUTHORITY.search(part) else []
            out += [("region", regions)] if regions else []
        else:
            last = kind
        out.append((kind, value))
    return out


def _piece(part: str, style: str, last: str) -> tuple[str, object]:
    text = part.strip()
    if LEADS[0][1].match(text):
        return "participle of", re.sub(r"^.*? of\s+", "", text)
    continues = not REFERENCE.match(text) and not re.match(r"(?:cf\b|see\b|fr\.|Tbh|=)", text)
    if last == "cognate" and re.search(LETTER + "{2}", text) and continues:
        return "cognate", text
    named_language = COGNATE.match(text)
    if named_language and re.match(LANGUAGE + r"\.", named_language[1]):
        return "cognate", text
    if COGNATE_MEANING.match(text) and not re.match(r"\S+ (?:va|v|seq|o|p|and|in|twice)\b", text):
        return "cognate", text
    for kind, lead in LEADS[1:]:
        if lead.match(text):
            cut = {"from": 4, "equals": 1}.get(kind, 0)
            value = re.sub(r"^\S+ of\s+(?:the )?", "", text) if kind == "tadbhava of" else text[cut:].strip()
            return kind, value
    if GRAMMAR.fullmatch(text):
        return "grammar", text
    if text == "?":
        return "doubt", text
    if ONLY_SMALL_WORDS.fullmatch(text):
        return "text", (part, style)
    # what is left after the references and the Kannada words?
    verse = VERSE.match(part)
    at, left = verse.end() if verse else 0, ""
    while at < len(part):
        end = skip_references(part, at, False) if at == 0 or not part[at - 1].isalpha() else at
        if end > at:
            at = end
            continue
        left += part[at] if style[at] != "k" else ""
        at += 1
    says = [
        word
        for word in re.findall(r"[^\s,;:]+", left)
        if word not in SMALL_WORDS and re.search("[A-Za-z]", word) and not re.fullmatch(r"[\d.,\-–]+[a-z]?", word)
    ]
    return ("text", (part, style)) if says else ("reference", text)


def explanation(part: str, style: str) -> str:
    """A parenthesis that explains the meaning, without its references and with Kannada words in roman."""
    verse = VERSE.match(part)
    at = verse.end() if verse and len(part) > verse.end() else 0
    see = re.search(r",?\s*(?:but |also )?\b(?:see|cf\.?)(?=\s)", part)
    if see and re.search(LETTER + "{2}", part[: see.start()]):
        part = part[: see.start()]
    out = ""
    while at < len(part):
        end = skip_references(part, at, False) if at == 0 or not re.match(LETTER, part[at - 1]) else at
        if end > at:
            at = end
            out += " "
        elif style[at] == "k":
            end = at
            while end < len(part) and style[end] == "k":
                end += 1
            out += _roman(part[at:end])
            at = end
        else:
            out += part[at]
            at += 1
    return re.sub(r"\s+", " ", out).strip()


# ----------------------------------------------------------------------------------------------- the entry text

ABBREVIATION = re.compile(
    r"(?:e\. ?g|e|g|i\. ?e|i|q|v|q\. ?v|No|Nos|N|cf|fr|v\. ?[ti]|P|p|ps|Tbh|o\. ?rs?|o|r|s|viz|St|Dr|pl|sing|gen|dat|acc|abl|loc"
    r"|instr|voc|fem|masc|neut|imp|pres|rel|Pers|pers|part|abbr|lit|Prv|Prvs|Sk|Mhr|Te|Tu|T|M|H|K|Lin|Roxb|Retz|Linn|Willd"
    r"|Juss|Wall|Spr|Burm|Hook|Benth|L|W|DC|A|D|Wight|Swartz|Thunb|Lam|Schreb|Gærtn|Gaertn|Ham|Forst|Desf|Vahl|Br|R|Sm|Don"
    r"|Heyne|Rottl|Miq|Kunth|Nees|Koen|Salisb|Jacq|Cav|Poir)$"
)
# "Calotropis gigantea R. Br.", "200 B. C.": the second initial is no label of a language, a region or a book
INITIALS = r"(?:[a-z],? (?:R\. Br|D\. C|R\. W|H\. B|W\. (?:& )?A|Nab\. E)|\d B\. C)\.$"
# after these an English sentence goes on with the Kannada word: "an affix used in …", "the sound of …"
LEADS_TO_A_WORD = set(
    """of in letter letters syllable syllables or final with and also the for as initial from into called a an by is participle
    to becomes present form forms before word words like vowel vowels frequently once verb verbs pronoun pronouns augment
    particle under when has thus commonly use say noun nouns than that this on between saying affix suffix suffixes prefix base
    term terms root theme name named either reading preceding following consonant consonants e.g. i.e. g. e. viz. means at after
    its his their it but only mostly generally sometimes always not used stands meaning crying cry sound sounds utters uttering
    calls instead if""".split()
)
_FORM = (
    "feminines?|plurals?|genitives?|datives?|accusatives?|locatives?|ablatives?|instrumentals?|nominatives?|imperfects?"
    "|imperatives?|futures?|negatives?|infinitives?|relative|present (?:relative )?(?:participles?|rel\\. P\\.)|declension"
    "|conjugation|singular|1st|2nd|3rd|1\\. |2\\. |3\\. |causal|neuter|masculine|Gen\\."
)
NAMES_A_FORM = re.compile(rf"(?:its |the )?(?:{_FORM})[^.;]*$", re.I)
NAMES_A_FORM_LAST = re.compile(
    r"(?:^|[;.] )((?:its |the )?(?:feminines?|plurals?|genitive|dative|imperfect|imperative|future|negative|infinitive"
    r"|present (?:relative )?participle|ablative|locative|declension|conjugation)[^.;]*)$"
)
TADBHAVA_REMARK = re.compile(
    r"(?:^|[;.,(]\s*)((?:\b(?:it|this|which|is|are|a|an|the|probably|perhaps|possibly|considered|supposed|said|to|be|seems"
    r"|appears|may|might|could|or|and|also|called|as|word|its|being|not|really|scarcely)\b[\s,]*)+)$"
)
OTHER_FORM = re.compile(
    r"(?:an |another |the )?(?:o\. ?r\.|other reading|wrong reading|mistake|abbreviation|vulgar form|colloquial form|corruption)"
    r" (?:of|for)\s*(?:the )?(?=$|-$)"
)
COMMON_FORM = re.compile(
    r",?\s*(of which it[^.,;]*?\b(?:(?:form|reading|word|term|spelling|abbreviation|contraction|corruption)\b[^.,;]*|o\. ?r\.)"
    r"|(?:is |and also |also )?one of the [Tt]atsamas)[.;]?\s*"
)
_NO_MEANING = (
    r"(?:etc|q|see|cf|and|or|of|is|in|for(?! (?:ever|so|a|the)\b)|as|under|has|also|which|where|appears|fr|have|are|i|e|va|rel|instead|used|when|occurs"
    r"|once|forms?|may|might|asks|takes|seems|rep|dupl?|reit|stands|means|the (?:plural|genitive|present|past|imperative))\b"
    r"|(?:to be read|third person|3rd person)"
)
# the English after a form that has a meaning of its own; after a phrase it is a meaning only when it does not translate a sentence
FORM_MEANS = re.compile(rf",?\s*(?!{_NO_MEANING}|with\b(?<!, with))(?=[a-z]{{2,}}|a )|,\s*(?=(?:on|by|at|in|with)\s[a-z]{{3,}})")
PHRASE_MEANS = re.compile(r",\s*(?=(?:to|a|an|the|at)\s(?!be read)[a-z]{2,})")
# a semicolon after a quotation: the next meaning follows ("[… Pb. 4, 39; Ap. 5, 81]; to set, as the sun"); its translation
# would stand after a comma or in parentheses
_NOT_THE_MEANING = (
    r"(?:cf|see|also|where|which|and|but|when|for|in|the|with|etc|it|this|as|so|note|pl|sing|gen|dat|acc|fem|masc|prvs?|rep)\b"
)
GOES_ON = re.compile(rf"[^.\s;]*;\s*(?:—\s*(?=the [a-z])|(?:—\s*)?(?=[a-z]{{2,}}|a |N\. of)(?!{_NOT_THE_MEANING}))")
# "; = ತುಲೆ, etc., a Rupee's weight": what follows an equation inside the meanings
EQUATED_MEANS = re.compile(rf"\s*\d*\s*(?:,?\s*Nos?\.\s*\d+)?(?:,?\s*etc\.)?,\s*(?!{_NO_MEANING})(?=[a-z]{{2,}}|a )")
QUOTATION_MARK = "\x01"                                          # stands where a quotation was left out
BREAK = "\x02"                                                   # after a full stop: something was left out here


def _similar(one: str, other: str) -> bool:
    a, b = _roman(one).strip(" -."), _roman(other).strip(" -.")
    if not a or not b:
        return False
    if a.endswith(b[-3:]) and len(b) < len(a) or b[:2] == a[:2]:
        return True
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.6


def _until_stop(kannada: str) -> tuple[str, str, str]:
    """(the words before a stop, the stop, what follows it)"""
    return re.match(r"([^.?!]*)([.?!]?)(.*)$", kannada, re.S).groups()


def _reference(text: str, number: str = "") -> list:
    """[the word that is named, the number of the homonym, whether "etc." follows, the meanings that are meant]"""
    return [text, number, False, []]


def _numbered(words: list[str], following: Token | None) -> list[str]:
    """ "an abbreviation of ಅಯ್ದು 1": with the number of the homonym that stands after the last word."""
    number = re.match(r"\s*(\d)(?=[\s,.;:)-]|$)", following.text) if words and following and following.kind == "T" else None
    return [*words[:-1], f"{words[-1]} {number[1]}"] if number else words


def _empty() -> dict:
    lists = "spellings equals tadbhava_of tadbhava_remark from cognates see participles participle_of regions grammar remarks"
    return {name: [] for name in f"{lists} doubts relations repeated forms derived".split()} | {
        "senses": [""],
        "equals_in": {},
        "explained_by": {},
        "is_tadbhava": False,
        "participle_kind": "",
    }


class Reader:
    def __init__(self, text: str, style: str, head: str = "", in_compound: bool = False):
        self.head, self.in_compound, self.out = head, in_compound, _empty()
        self.mode, self.clause, self.sense = "meaning", "", 1
        self.after_word = False                                  # was the last thing read a Kannada word?
        self.in_sentence = False                                 # has an English sentence named a Kannada word?
        self.left_out = False                                    # was anything left out since the last word of the meaning?
        self.same_senses = 0                                     # "= X 1-3.": the number of senses taken from X
        self.seen: list[str] = []                                # the words after the last "see" or "cf."
        self.form: list[str] | None = None                       # "ಶೀಘ್ರಂ, quickly": the English belongs to this form
        text, style = self._editor(text, style)
        self.tokens = tokens(text, style)

    def read(self) -> dict:
        for at, token in enumerate(self.tokens):
            following = self.tokens[at + 1] if at + 1 < len(self.tokens) else None
            if token.kind == "K":
                self._kannada(at, token, following)
            elif token.kind == "P":
                self._parenthesis(token)
            else:
                self._other(at, token, following)
                self.after_word = False
        self.out["senses"] = [tidy(sense) for sense in self.out["senses"]]
        self.out["derived"] = [[form, meaning, label] for form, text, label in self.out["derived"] if (meaning := tidy(text))]
        self._divide_misnumbered()
        self.out["participles"] = _own_participles(self.out["participles"], self.head)
        return self.out

    def _divide_misnumbered(self) -> None:
        """Divide a meaning at the numbers inside it: the book skips and repeats numbers ("5, … 5, …"; "2, … 4, …")."""
        for at in range(len(self.out["senses"]), 0, -1):
            parts = divided_at_numbers(self.out["senses"][at - 1], at)
            if len(parts) == 1:
                continue
            self.out["senses"][at - 1 : at] = map(tidy, parts)
            more = len(parts) - 1
            for field in ("equals_in", "explained_by"):
                self.out[field] = {number + more * (number > at): value for number, value in self.out[field].items()}
            for region in self.out["regions"]:
                region[1] += more * (region[1] > at)

    # ------------------------------------------------------------------ small steps

    def _editor(self, text: str, style: str) -> tuple[str, str]:
        """Take out the remarks of the revised edition's editor, which follow an "@"."""
        mark = re.search(r"[\[(]?@\s*", text)
        if not mark:
            return text, style
        opening = text[mark.start()]
        closing = {"[": "]", "(": ")"}.get(opening)
        end, depth = mark.end(), 0
        while end < len(text):
            if closing and text[end] == opening:
                depth += 1
            elif text[end] == (closing or "]"):
                if depth == 0:
                    break
                depth -= 1
            end += 1
        self.out["remarks"].append(explanation(text[mark.end() : end].strip(), style[mark.end() : end]))
        after = end + 1 if closing and end < len(text) else end
        return text[: mark.start()] + text[after:], style[: mark.start()] + style[after:]

    @property
    def meaning(self) -> str:
        return self.form[1] if self.form else self.out["senses"][-1]

    @meaning.setter
    def meaning(self, text: str) -> None:
        if self.form:
            self.form[1] = text
        else:
            self.out["senses"][-1] = text

    def _add(self, text: str) -> None:
        if not self.clause and self.meaning and not self.meaning.endswith(" "):
            self.meaning += " "
        if re.search(LETTER, text):
            if self.left_out and re.search(r"[a-z)]\.\s*$", self.meaning):
                self.meaning += BREAK
            self.left_out = False
        self.meaning += text
        self.clause += text

    def _end(self) -> None:
        self.left_out |= self.mode in ("quotation", "see", "skip")
        self.mode, self.clause, self.form = "meaning", "", None

    def _see(self, lead: str) -> None:
        self.seen, self.mode = [lead], "see"
        self.out["see"].append(self.seen)

    def _new_sense(self, number: int) -> None:
        self.out["senses"] += [""] * (number - len(self.out["senses"]))
        self.sense = number
        self._end()

    def _nothing_yet(self) -> bool:
        return len(self.out["senses"]) == 1 and not self.out["senses"][0].strip()

    def _equals(self, create: bool = False) -> list | None:
        if self.sense == 1:
            return self.out["equals"]
        return self.out["equals_in"].setdefault(self.sense, []) if create else self.out["equals_in"].get(self.sense)

    # ------------------------------------------------------------------ Kannada words

    def _kannada(self, at: int, token: Token, following: Token | None) -> None:
        text, out = token.text, self.out
        if not re.search(KANNADA, text):                         # a stop that was typed as Kannada
            if re.search("[.?!]", text):
                self._end()
            return
        self.after_word = True
        if self.mode in ("equals", "tadbhava of", "participles"):
            words, stop, rest = _until_stop(text)
            if self.mode == "equals":
                self._equals(create=True).extend(map(_reference, _words(words)))
            elif self.mode == "tadbhava of":
                out["tadbhava_of"] += map(_reference, _words(words))
            else:
                out["participles"] += _words(words)
            if rest.strip() and self._derived(at, rest):
                return
            word = re.fullmatch(rf"\s*({KANNADA}+)\.\s*", rest)
            if word and self.mode == "equals" and self.sense == 1 and _similar(self.head, word[1]):
                out["spellings"].append(word[1])                 # "= X, Y. Z. the meaning": Z is another spelling
                self._end()
                return
            self.mode = "quotation" if rest.strip() else f"{self.mode}, done" if stop else self.mode
            return
        first = re.split("[.?!]", text)[0]
        if self.mode == "relation":
            out["relations"][-1] += _numbered(_words(first), following)
            self.mode = "quotation"
            return
        if self.mode in ("participle of", "from"):
            out[self.mode.replace(" ", "_")] += map(_reference, _words(first))
            return
        if self.mode in ("meaning", "equals, done", "tadbhava of, done", "spelling, done"):
            if not self.meaning.strip() and not self.clause.strip():
                out["explained_by"].setdefault(self.sense, []).append(text.strip())
        if self.mode in ("see", "quotation", "skip"):
            if self.mode == "see":
                self.seen += _words(text)
            if re.search(r"[.?!]\s*$", text):
                self._end()
            return
        if self._other_spellings(at, text, following) or self._inflected(at, text) or self._derived(at, text):
            return
        if self._another_word(text, following):
            return
        self._word_or_quotation(text, following)

    def _another_word(self, text: str, following: Token | None) -> bool:
        """The word or the division that a later meaning belongs to: "2, ದಯಾ-ಕರ, showing pity"."""
        if self.mode != "meaning" or self.sense == 1 or self.meaning.strip() or self.clause.strip():
            return False
        return self._has_meaning(text, following)

    @staticmethod
    def _has_meaning(text: str, following: Token | None) -> bool:
        if following is None or following.kind != "T" or re.search("[.?!]", text):
            return False
        divided = re.search(rf"{KANNADA}-\s?{KANNADA}", text) is not None
        means = FORM_MEANS.match(following.text)
        return means is not None and len(_words(text)) == 1 and (divided or "," in means[0] and len(text.split()) <= 2)

    def _other_spellings(self, at: int, text: str, following: Token | None) -> bool:
        """Spellings that stand beside the headword before anything else."""
        before = all(t.kind == "P" or not t.text.strip(" -.,") for t in self.tokens[:at])
        if self.clause.strip() or not self._nothing_yet() or self.out["equals"] or self.out["spellings"] or not before:
            return False
        first = re.match(r"([^?!]*?)(\.(?=\s|$)|$)(.*)$", text, re.S)
        listed, rest = (first[1], first[3]) if first else ("", text)
        words = _words(listed)
        more = following is not None and following.kind == "T" and re.match(r"\s*\d*,?\s*(?:etc\.|q\. ?v)", following.text)
        if not words or any(" " in word for word in words):
            return False
        if more:
            self.out["equals"] += map(_reference, words)
            self.mode = "equals"
        elif all(_similar(self.head, word) for word in words):
            self.out["spellings"] += words
            self.mode = "quotation" if rest.strip() else "spelling, done"
        else:
            return False
        return True

    def _derived(self, at: int, text: str, label: str = "") -> bool:
        """A form of the word, or a phrase with it, that has a meaning of its own: "ಶೀಘ್ರಂ, quickly"."""
        if not label and (self._bare() or not re.search(r"(?:^|[;.!?]\s*)$", self.clause)):
            return False
        label_or_blank = re.compile(r"(?:adv\.|dual)?\s*")
        after = [token for token in self.tokens[at + 1 :] if token.kind == "K" or not label_or_blank.fullmatch(token.text)]
        english = after[0] if after else None
        form = re.sub(r"\s+or\s+", ", ", re.split(r"[.?!]\s*", text)[-1].strip(" ,"))
        if not form or english is None or english.kind != "T":
            return False
        stem, words = re.sub("[\u0cbe-\u0ccd]$", "", self.head.strip(" -")), re.findall(f"{KANNADA}+", form)
        if not words or form.startswith("-") or form == self.head.strip(" -") or len(stem) < 2 and not label:
            return False
        if re.search(r"(?:ಿತು|ಿದೆ|ಅದೆ)$", form):                 # a sentence: "ಏಟು ತಪ್ಪಿತು, the shot missed"
            return False
        if " " in re.sub(r",\s+", ",", form):
            meant = len(words) <= 4 and any(stem in word for word in words) and PHRASE_MEANS.match(english.text)
        else:
            meant = (label or words[0].startswith(stem)) and FORM_MEANS.match(english.text)
        if not meant:
            return False
        self._end()
        self.form = [form, "", label]
        self.out["derived"].append(self.form)
        for token in self.tokens[at + 1 : self.tokens.index(english)]:
            token.text = token.style = ""
        english.text, english.style = english.text[meant.end() :], english.style[meant.end() :]
        self.after_word = False
        return True

    def _bare(self) -> bool:
        """Whether nothing but the headword has been read."""
        out = self.out
        return self._nothing_yet() and not (out["equals"] or out["tadbhava_of"] or out["participles"] or out["cognates"])

    def _inflected(self, at: int, text: str) -> bool:
        """A form of the word that the English before it names: feminine, plural …"""
        clause = self.clause.strip()
        whole = NAMES_A_FORM.fullmatch(clause)
        if not whole and not (NAMES_A_FORM_LAST.search(clause) and len(re.findall(f"{KANNADA}+", text)) <= 8):
            return False
        label = clause if whole else re.search(r"(?:^|[;.] )([^.;]*)$", clause)[1]
        meaning = self.meaning.rstrip()
        self.meaning = meaning[: len(meaning) - len(label)] if meaning.endswith(label) else meaning
        if self._derived(at, text, label.strip(" :,")):
            return True
        text, following = text.strip(), self.tokens[at + 1] if at + 1 < len(self.tokens) else None
        named = _numbered([text], following)[0] if re.search(r"\bof\b", label) else text
        self.out["forms"].append([label.strip(" :,"), named])
        self.clause, self.mode = "", "skip"
        if re.search(r"[.?!]\s*$", text):
            self._end()
        return True

    def _word_or_quotation(self, text: str, following: Token | None) -> None:
        clause, count = self.clause.strip(), len(re.findall(f"{KANNADA}+", text))
        hyphen = re.search(r"(?:^|\s)-$", clause) is not None
        before = re.findall(r"\S+", re.sub(r"\s*-$", "", clause) if hyphen else clause)
        lead = before[-1].lower().strip("\"“‘'(,)") if before else ""
        goes_on = (
            following is not None
            and following.kind == "T"
            and re.match(r"\s*(?:\d+\s*-?\s*)?[a-z]{2,}", following.text[following.style.count(MOVED) :])
            and not re.match(r"[,;\s]*(?:etc|see|cf)\b", following.text)
        )
        in_sentence = (
            re.search(LETTER, clause)
            and not re.search(r"[.?!;:]$|(?<!\bof)(?<!\bwith)(?<!\bfor)(?<!\bby)(?<!\bto)\)$", clause)
            and not re.search(r"[?!]|\.\.", text.rstrip(" .?!"))
            and (count <= 6 if lead in LEADS_TO_A_WORD else count <= 2 and goes_on)
        )
        if in_sentence:
            self.in_sentence = True
            word = _roman(re.sub(r"\s*\.\s*$", "", text)).strip()
            self._add(("" if hyphen else " ") + word + (" " if text.endswith(" ") else ""))
            if re.search(r"\.\s*$", text):
                self.meaning += "."
                self._end()
            return
        if clause:
            self.meaning += QUOTATION_MARK
        self.mode, self.left_out = "quotation", True
        if re.search(r"[.?!]\s*$", text):
            self._end()

    # ------------------------------------------------------------------ parentheses

    def _parenthesis(self, token: Token) -> None:
        out, explains = self.out, []
        for kind, value in pieces(token):
            if kind == "cognate":
                out["cognates"].append(value)
            elif kind == "see":
                out["see"].append(value)
            elif kind in ("from", "participle of", "tadbhava of"):
                out[kind.replace(" ", "_")].append(_reference(value, "()"))
            elif kind == "equals":
                if self.mode in ("meaning", "spelling, done") and self._nothing_yet():
                    reference = _reference(re.sub(r",?\s*q\. ?v\.", "", value), "()")
                    reference[2] = "etc." in value
                    out["equals"].append(reference)
                else:
                    out["see"].append("= " + value)
            elif kind == "grammar":
                out["grammar"].append(value)
            elif kind == "region":
                out["regions"] += [[region, self.sense] for region in value]
            elif kind == "text":
                explains.append(value)
            elif kind == "doubt":
                if self.mode == "meaning" and re.search(r"[a-z)]\s*$", self.clause):
                    self._add(" (?)")                             # "2, hiding (?)"
            elif not self.meaning.strip():
                word = re.search(KANNADA + r"[^A-Za-z;()]*", value)
                if word:
                    out["explained_by"].setdefault(self.sense, []).append(word[0].strip())
        if explains and self.mode in ("meaning", "equals, done", "tadbhava of, done"):
            text = "; ".join(explanation(*value) for value in explains).strip(" ,;")
            if text:
                if self.mode != "meaning":
                    self._end()
                self._add(f" ({text})")
        else:
            self.left_out = True
        self.after_word = False

    # ------------------------------------------------------------------ everything else

    def _other(self, at: int, token: Token, following: Token | None) -> None:
        text, here = token.text, 0
        while here < len(text):
            here = self._step(at, text, here, following)

    def _step(self, at: int, text: str, here: int, following: Token | None) -> int:
        """Read one thing at ``here`` and return the place after it."""
        rest, end = text[here:], len(text)
        kannada_follows = following is not None and following.kind == "K"
        same = re.match(r"\s*(?:Nos?\.\s*)?1\s*-\s*(\d{1,2})(?=[\s.,;])", rest)
        if same and self.mode in ("equals", "equals, done") and self.sense == 1 and int(same[1]) > 1:
            self.same_senses, self.after_word = int(same[1]), False
            self.out["equals"][-1][3] = list(range(1, self.same_senses + 1))
            return here + same.end()
        if self.after_word:
            length = self._homonym_number(rest)
            if length:
                return here + length
            length = self._senses_named(rest)
            if length:
                self.after_word = False
                return here + length
            if self.mode in ("equals", "tadbhava of", "from") and re.match(r"-(?:[,.;]|$|\s+(?:[-(\d]|etc\b|q\. ?v))", rest):
                return here + self._open_end(rest)
        space = re.match(r"\s+", rest)
        if space:
            if self.mode == "meaning" and self.clause:
                self._add(" ")
            return here + space.end()
        self.after_word = False
        if self._another_spelling(rest, following):
            return end
        length = self._in_list(text, here, rest, following)
        if length is not None:
            return here + length
        length = self._numbers_and_labels(at, text, here, rest, following, kannada_follows)
        if length is not None:
            return here + length
        return here + self._meaning(text, here, rest)

    def _homonym_number(self, rest: str) -> int:
        """The number of a homonym right after the word: "= ಆಡು 1"."""
        number = re.match(r"\s*(\d{1,2})(?!\d)(?!, [a-z=(]\w+ )", rest) or re.match(r"\s*(\d{1,2})(?=,\s*$)", rest)
        if not number and self.mode == "participle of":
            number = re.match(r"\s*(?:No\. )?(\d{1,2})(?=,? in\b)", rest)
        if not number:
            return 0
        if self.mode == "see" and int(number[1]) == self.sense + 1 and re.match(", (?:an? |N\\. of)", rest[number.end() :]):
            return 0                                             # "see X 2, a grandmother": the next sense
        if self.mode in ("equals", "tadbhava of", "from", "participle of", "see", "quotation", "participles"):
            words = self._equals() if self.mode == "equals" else self.out.get(self.mode.replace(" ", "_"))
            second = re.match(r"\s*(?:&|and)\s*(\d{1,2})(?=[\s.,;]|$)", rest[number.end() :])     # "= ಪಣವ 1 & 2."
            if words and self.mode in ("equals", "tadbhava of", "from", "participle of"):
                words[-1][1] = number[1]
                if second:
                    words.append(_reference(words[-1][0]))
                    words[-1][1] = second[1]
            elif self.mode == "see" and len(self.seen) > 1:
                self.seen[-1] += " " + number[1] + (f" & {second[1]}" if second else "")
            if second:
                return number.end() + second.end()
            return number.end() + self._open_end(rest[number.end() :])
        return number.end() if self.mode == "meaning" and self.in_sentence else 0

    def _open_end(self, rest: str) -> int:
        """The hyphen after a bound word or after the first part of a compound: "= ಕೆನ್-, ಚನ್ 1-"."""
        hyphen = re.match(r"\s*[-—](?=[,.\s;]|$)", rest)
        words = self._equals() if self.mode == "equals" else self.out.get(self.mode.replace(" ", "_"))
        if hyphen and self.mode in ("equals", "tadbhava of", "from") and words and not words[-1][0].endswith("-"):
            words[-1][0] += "-"
        return hyphen.end() if hyphen else 0

    def _senses_named(self, rest: str) -> int:
        """ "= ಕರಿಸು 1, No. 2": the reference is to the second meaning of the word."""
        mode = self.mode.removesuffix(", done")
        if mode not in ("equals", "tadbhava of", "from", "participle of"):
            return 0
        numbers = SENSE.match(rest)
        words = self._equals() if mode == "equals" else self.out[mode.replace(" ", "_")]
        if not numbers or not words:
            return 0
        words[-1][3], self.mode = senses_named(numbers[1]), mode
        count = len(words[-1][3])
        if mode == "equals" and self.sense == 1 and count > 1 and words[-1][3] == list(range(1, count + 1)):
            self.same_senses = count
        return numbers.end()

    def _another_spelling(self, rest: str, following: Token | None) -> bool:
        """ "or ಆಟ" right after the headword """
        if not (re.fullmatch(r",?\s*(?:or|also)\s*", rest) and following is not None and following.kind == "K"):
            return False
        if self.mode not in ("meaning", "spelling, done") or self.clause.strip() or not self._nothing_yet():
            return False
        if self.out["equals"] or any(" " in word for word in _words(following.text)):
            return False
        words, _, left = _until_stop(following.text)
        self.out["spellings"] += _words(words)
        following.style = following.style[len(following.text) - len(left) :]
        following.text = left
        self.mode = "quotation" if left.strip() else "spelling, done"
        return True

    def _in_list(self, text: str, here: int, rest: str, following: Token | None) -> int | None:
        """What stands between and after the words of a list; None if the mode is another."""
        out, everything = self.out, len(rest)
        kannada_follows = following is not None and following.kind == "K"
        source = re.match(r",?\s*of which it is (?:a |the )?Tbh\.", rest)
        if source and out["equals"]:                             # "= X, of which it is a Tadbhava"
            out["tadbhava_of"] += out["equals"]
            out["equals"] = []
            self._end()
            return source.end()
        mark = re.match(r"[.,;]\s*", rest)
        if self.mode == "spelling, done":
            self._end()
            return mark.end() if mark else 0
        if self.mode in ("equals", "equals, done"):
            return self._in_equals(text, here, rest, following, kannada_follows, mark)
        if self.mode in ("tadbhava of", "tadbhava of, done", "from", "participle of", "participles", "participles, done"):
            more = re.match(r",?\s*etc\.?,?", rest)
            if more:
                return more.end()
            between = r"[,;]?\s*(?:or|and)?(?:\s*(?:also|perhaps|rather|probably))?(?:\s*of)?\s*-?\s*"
            if kannada_follows and self.mode in ("tadbhava of", "from", "participle of", "participles"):
                if re.fullmatch(between, rest):
                    return everything
            if re.fullmatch(r"\?\s*", rest):
                out["doubts"].append(self.mode)
                return everything
            mark = re.match(r"[.,;?]\s*", rest)
            if mark and "?" in mark[0]:
                out["doubts"].append(self.mode)
            self._end()
            return mark.end() if mark else 0
        return None

    def _in_equals(self, text, here, rest, following, kannada_follows, mark) -> int:
        words = self._equals()
        dash = re.match(r"-(?=[\s.,;]|$)", rest)
        if dash:
            return 1
        if words and kannada_follows and self.mode == "equals" and re.fullmatch(r"q\. ?v\.(?:\s*,|\s*,?\s*(?:&|and|or))\s*", rest):
            return len(rest)                                     # "= X q. v., Y": the list goes on
        more = re.match(r",?\s*etc\.?,?", rest)
        if more and words:
            words[-1][2] = True
            goes_on = more[0].endswith(",") and kannada_follows and not text[here + more.end() :].strip()
            self.mode = "equals" if goes_on else "equals, done"
            return more.end()
        if re.match(r"\s*Tbh\.\s*$", rest) and kannada_follows and not words:
            self.out["is_tadbhava"] = True
            return len(rest)
        if re.fullmatch(r"[,;]?\s*of\s*", rest) and kannada_follows and words and self.sense == 1:
            self.mode = "participle of"
            return len(rest)
        doubt = re.match(r"\?\s*", rest)
        if doubt and words:
            self.out["doubts"].append("equals")
            self._end()
            return doubt.end()
        if re.fullmatch(r"[,;]?\s*(?:or|and)?\s*-?\s*", rest) and following is not None and self.mode == "equals":
            if kannada_follows or following.kind == "P" and re.match(rf"\s*-?{KANNADA}", following.text):
                if following.kind == "P" and re.fullmatch(rf"[{KN}\s,\d.-]+", following.text):
                    self.out["equals"] += [_reference(word, "()") for word in _words(re.sub(r"\d+", "", following.text))]
                    following.text = following.style = ""
                return len(rest)
        self._end()
        return mark.end() if mark else 0

    def _numbers_and_labels(self, at, text, here, rest, following, kannada_follows) -> int | None:
        """The number of a sense, "P. p.", "rep.", references, "=", "Tbh. of", "fr.", "see" …; None if it is meaning."""
        out, clause, everything = self.out, self.clause, len(rest)
        more = re.match(r"etc\.,?\s*", rest)
        if more and not clause.strip() and self.mode in ("meaning", "quotation", "skip", "see"):
            return more.end()
        number = re.match(r"(\d{1,2})([,.])\s*(?=\S|$)", rest)
        between = self.mode in ("meaning", "quotation", "see", "skip")
        if number and self.same_senses and int(number[1]) == self.same_senses + 1 and (between or self.mode == "equals, done"):
            self._new_sense(self.same_senses + 1)
            self.same_senses = 0
            return number.end()
        before = text[:here].rstrip()
        after_letter = re.search(LETTER + "$", before or self.meaning.rstrip()) and not re.search("etc$", before)
        if not before and at and self.tokens[at - 1].kind == "P" and number and number[2] == ",":
            after_letter = None                                  # "the body (Te.) 2, a bundle": the full stop is missing
        if number and int(number[1]) == self.sense + 1 and between and not after_letter:
            self._new_sense(self.sense + 1)
            return number.end()
        length = self._participle(at, here, rest, following, kannada_follows)
        if length is not None:
            return length
        if kannada_follows and not clause.strip():
            other = OTHER_FORM.match(rest)
            if other:
                out["relations"].append([re.sub(r"\s*(?:of|for)\s*(?:the)?\s*$", "", other[0]).strip()])
                self.mode = "relation"
                return everything
        common = COMMON_FORM.match(rest)
        if common and self._nothing_yet():
            out["relations"].append([common[1]])
            self._end()
            return common.end()
        repeated = re.match(r"(rep|dupl?|reit|redupl)\b\.?(?: or dupl\.)?(?: of\s*$)?[,;.]?\s*", rest)
        if repeated and not clause.strip() and not self.meaning.strip():
            if self.in_compound or not (out["equals"] or out["spellings"]):          # "= ಅಂಗಂಗಲು. rep.": not this word
                out["repeated"].append(repeated[1][:3])
            return repeated.end()
        metre = re.match("[⏑–]*⏑[⏑–]*", rest)
        if metre:                                                # the scheme of a metrical foot: "––⏑–"
            self._add(metre[0])
            return metre.end()
        if rest[0] in "—–":
            if re.search(r"\b(?:of|with|by|for|to|in|on|from|a|the)\s*$", clause) and re.match(r"\s*(?:[.,;)]|$)", rest[1:]):
                self._add("…")
            elif clause.strip() and not re.search(r"[;.:]\s*$", clause):
                self.meaning = self.meaning.rstrip() + "; "
            return 1
        length = self._reference(text, here, rest, following)
        if length is not None:
            return length
        languages = re.match(rf"{INDIAN}\.,?\s*(?:(?:and |or |also )?{INDIAN}\.,?\s*)*-?$", rest)
        if languages and kannada_follows:
            out["cognates"].append(rest.strip() + " " + following.text.strip())
            following.text = following.style = ""
            self.mode, self.clause = "skip", ""
            return everything
        if rest[0] == "=" and self.mode in ("meaning", "quotation", "see"):
            if self.mode == "meaning" and clause.strip() and re.match(r"=\s*(?:[¹½¼¾]|\d+/)", rest):
                self._add("=")                                   # "a measure of time = ¹/₆₀ of a sidereal day"
                return 1
            if self.meaning.strip():
                self._see("=")
                after = self.tokens[self.tokens.index(following) + 1 :] if kannada_follows else []
                means = after and after[0].kind == "T" and EQUATED_MEANS.match(after[0].text)
                if means and len(_words(following.text)) == 1 and not re.search("[.?!]", following.text):
                    number = re.match(r"\s*(\d*)", after[0].text)[1]
                    self.seen.append(f"{following.text.strip(' ,')} {number}".strip())
                    following.text = following.style = ""
                    after[0].text, after[0].style = after[0].text[means.end() :], after[0].style[means.end() :]
                    self._go_on()
                    return 1
            else:
                self.mode = "equals"
            self.clause = ""
            return 1
        source = re.match(r"(?:Tbh|Tb\.? ?h)\.?\s*of\.?\s*(?:the )?", rest)
        if not source and kannada_follows:
            source = re.match(r"Tbh\.\s*or\s*$", rest)
        if source:
            remark = TADBHAVA_REMARK.search(self.meaning)
            if remark:
                out["tadbhava_remark"].append(remark[1].strip())
                self.meaning = self.meaning[: remark.start(1)]
            self.mode = "tadbhava of"
            return source.end()
        source = re.match(r"fr\.\s*", rest)
        if source and not clause.strip():
            self.mode = "from"
            return source.end()
        see = re.match(r"(?:see\b|cf\b\.?|compare\b)(?! to\b)", rest)
        if see and (
            kannada_follows
            and re.fullmatch(r"(?:see|cf\.?)(?:\s+(?:also|s\.|e\. g\.))*\s*-?", rest)
            or re.match(rf"see\s+(?:also\s+)?(?:Prvs?|{WORK})\.\s", rest)
            or not clause.strip()
            or re.search(r"[;.,:)]\s*$|and\s*$|\betc\.?\s*$", clause)
        ):
            self._see("see" if rest[0] == "s" else "cf.")
            return see.end()
        return None

    def _participle(self, at, here, rest, following, kannada_follows) -> int | None:
        out, clause = self.out, self.clause
        of = re.match(r"P\. ?ps?\.?\s*of\s*", rest)
        words_before = r"(?:a|an|the|another|also|and|as|is|short|shortened|abbreviated|common|relative|,|\s)*"
        if of and re.fullmatch(words_before, clause):
            if clause and self.meaning.endswith(clause):
                self.meaning = self.meaning[: len(self.meaning) - len(clause)]
            kinds = ("short", "shortened", "abbreviated", "common", "relative")
            out["participle_kind"] = " ".join(word for word in re.findall("[a-z]+", clause) if word in kinds)
            self.mode, self.clause = "participle of", ""
            return of.end()
        label = re.match(r"P\. ?p(s?)\.?\s*", rest)
        if label and clause.strip() and not re.search(r"[.;:,)]\s*$", clause):
            if label.end() == len(rest) and kannada_follows and not re.search(r"\b(?:a|the|once|see|relative)\s*$", clause):
                remark = re.search(r"\s*\b(?:(?:old|and|common|irregular)\s*)+$", clause)
                if remark and self.meaning.endswith(clause):
                    self.meaning = self.meaning[: len(self.meaning) - len(remark[0])]
                self.mode, self.clause = "participles", ""
                return label.end()
            self._add(f"past participle{label[1]} ")
            return label.end()
        if out["tadbhava_of"] and not clause.strip() and self._nothing_yet() and kannada_follows:
            if re.fullmatch(r"(?:or )?of\s*", rest):
                self.mode = "tadbhava of"
                return len(rest)
        label = re.match(r"P\. ?ps?\.\s*", rest)
        if not label:
            return None
        nothing = not any(sense.strip() for sense in out["senses"])
        first = nothing and not (out["equals"] or out["tadbhava_of"] or out["spellings"]) and at == 0 and here < 3
        self.mode, self.clause = "participle of" if first else "participles", ""
        return label.end()

    def _reference(self, text: str, here: int, rest: str, following: Token | None) -> int | None:
        clause, limit = self.clause, len(rest)
        same_word = re.match(r"q[.,] ?v\.,?\s*", rest)
        if same_word:
            return same_word.end()
        own = re.search(rf"(?:^|[.;:)\]])(?<!No\.)(?<!Nos\.)\s*({self.sense + 1}),\s*$", rest)
        if own and own.start(1) and following is not None:
            after = self.tokens[self.tokens.index(following) + 1 :]
            if following.kind == "P" or following.kind == "K" and self._has_meaning(following.text, after[0] if after else None):
                limit = own.start(1)                             # "… 56). 2, (ಘಟ್ಟಿ), a lump": the number of the next sense
        numbers = re.match(r"[\d\s,.;:&–-]*\d[a-z]?(?=[\s,.;:]*(?:$|see\b|cf\.))", rest)
        if numbers and not clause.strip():
            return min(numbers.end(), limit)
        verse = re.match(
            r"\d{1,3}, \d+[a-z]?(?:[\s,.;:&–-]+\d+[a-z]?(?!, (?:[a-z=(]|N\. of)))*\s*(?:va\.|seq\.|sum\.)?(?=[\s.;,)]|$)[.;,]?", rest
        )
        if verse and (not clause.strip() or re.search(r"[.;)]\s*$", clause)):
            return min(verse.end(), limit)
        number = re.match(r"(\d{1,2}),\s+(?=[a-z=(]|$)", rest)
        if number and int(number[1]) == self.sense + 1 and self.sense >= 2 and self.mode == "meaning":
            counted = r"(?:^|\s)(?:of|and|or|to|the|Nos?\.|about|than|from|with|by)$"
            if not re.search(counted, self.meaning.rstrip()):
                self._new_sense(self.sense + 1)
                return number.end()
        initial = re.match(r"(?:Br|[ABCEW])\.", rest)
        if initial and re.search(INITIALS, f"{self.meaning.rstrip()} {initial[0]}"):
            self.meaning = self.meaning.rstrip()
            self._add(" " + initial[0])
            return initial.end()
        in_word = here > 0 and re.match(LETTER, text[here - 1])
        if in_word or clause.strip() and self.mode == "meaning":
            if in_word or not re.search(r"[;.:)]\s*$", clause) and not NUMBERED.match(rest):
                return None
        end = min(skip_references(text, here, True), here + limit)
        if end == here:
            return None
        self.left_out = True
        for region in re.findall(rf"(?:^|[\s,;])({REGION})\.", text[here:end]):
            self.out["regions"].append([region, self.sense])
        if AUTHORITY.search(text[here:end]):
            self.out["regions"].append([BOOK, self.sense])
        if self.mode in ("quotation", "see", "skip") and text[here:end].rstrip().endswith(";"):
            if re.match(rf"\s*(?=[a-z]{{2,}}|a |N\. of)(?!{_NOT_THE_MEANING})", text[end:]):
                self._go_on()                                    # "see Bp. 2, 22; J. 28, 55; uttering stammering sounds"
        return end - here

    def _go_on(self) -> None:
        """The meanings go on after a quotation or references."""
        before = self.meaning.rstrip(QUOTATION_MARK + " ")
        if re.search(r"[^.;:?!]$|\betc\.$", before) and not re.search(r"\bor$", before):
            self.meaning = self.meaning.rstrip() + "; "
        self._end()

    def _meaning(self, text: str, here: int, rest: str) -> int:
        if self.mode in ("quotation", "see", "skip"):
            goes_on = GOES_ON.match(rest)
            if goes_on:
                self._go_on()
                return goes_on.end()
            word = re.match(r"[^.\s]*", rest)
            if word[0]:
                return word.end()
            before = re.search(r"\S+$", text[:here])
            if not (before and ABBREVIATION.search(before[0])):
                self._end()
            return 1
        word = re.match(r"[^\s.]+", rest)
        if word:
            self._add(word[0])
            return word.end()
        if self.clause.strip():                                  # a full stop
            before = re.search(r"\S+$", self.meaning)
            self._add(".")
            if not (before and ABBREVIATION.search(re.sub(r"^[('\"]+", "", before[0]))):
                self._end()
        return 1


# ----------------------------------------------------------------------------------------------- clean-up

_CONNECTIVE = r"(?:as|e\. ?g|i\. ?e|viz|and|or|in|like|also)"
_CONNECTIVE_LAST = r"(?:as|e\. ?g|i\. ?e|viz|and|or|also)"


INNER_NUMBER = re.compile(r"(?<!No\.)(?<!Nos\.)(?<!&) (\d{1,2})([,;]?) (?=[a-z(=]|[A-ZŚṚĀĪŪṆṬḌ][a-zāīūēōṛṁṣśṇṭḍ]{2})")


def divided_at_numbers(sense: str, number: int) -> list[str]:
    """The meanings in a text in which the numbering of the book jumps."""
    out, start, found = [], 0, list(INNER_NUMBER.finditer(sense))
    for at, inner in enumerate(found):
        here, before = int(inner[1]), sense[: inner.start()]
        marked = inner[2] and before[-1:] in tuple(".;,)") and 1 < here <= number + 8
        goes_on = here == number + 1 and any(int(later[1]) == here + 1 and later[2] for later in found[at + 1 :])
        if marked or goes_on:
            out.append(sense[start : inner.start()])
            start, number = inner.end(), max(number, here) if marked else here
    return [*out, sense[start:]]


_IN_A_REFERENCE = r"(?:va|seq|sum|after|and|vs?|w|o|rs?|ct|one of its|R ām|[A-ZŚ]\w{0,4}|[IVX]+|\d+[a-z]{0,2})(?!\w)"
_REFERENCES_LEFT = [
    (rf"\s*\((?=[^()]*\d)(?!\d+\))(?:{_IN_A_REFERENCE}[\s.,;:&/-]*|[&\s.,;:-]+)+\)", ""),               # "(& 44 va.)"
    (r"[\s;,.]*(?:[IVX]+,\s)?(?:\d+[;,]\s)*\d*[ab]?,?\s*\b[IVX\d]*,?\s?o\. ?rs?\.?$", ""),               # "268, o. r."
    (r"(?<=[a-z]{3}\.)\s+\d{1,3}\.?$", ""),                                                         # "a goldsmith. 3"
    (r"(?:,|(?<=[a-z]))\s\d{1,2},\s\d{1,3}[a-z]?(?:[.,]\s\d{1,3}[a-z]?)*(?=\s*(?:[;),]|\.?$))", ""),         # "as a shop, 5, 273;"
    (r"\s*\((?:an?|one|'s)?\s*(?:as |of )?(?:its )?v\. \d+\)", ""),                                    # "(one its v. 27)"
    (r"\s*\((?:Mangalore )?[Mm]oral [Cc]lass-book p\. \d+\)", ""),
    (r"(?<=[a-z;.])[\s.,]+(?:\d{2,3}(?:\. \d{2,3})+|\d{3}; s|[IVX]+, \d+(?:, originally)?|\d+ ?va)\.?$", "."),     # "to make. 14. 18"
    (r"[\s,;]*(?:\b[Cc]f\. s\.|\b(?:see )?e\. g\.)$", ""),
    (r"^(?:also:\s+|\d{1,2}[.,](?:\s+|$)|2 (?=a )|s\.$)", ""),
    (r"\?\.$", "?"),
    (r"\.\.$", "."),
    (r"\betc\.,? (?=etc\b)", ""),
    (r"^(?:double |a kind of )?(?:rep|dupl|reit)\.(?: |$)|(?<=[.;!?])\.? (?:rep|dupl|reit)\.$", ""),
    (r"\. rep\. ", ". repeated, "),
    (r"\s*\((?:of|Of)\.[^()]*\)", ""),                                                                 # "(of. X 2)", for "cf."
    (r"^(?:[Pp]l|Nom|s|\(?fem(?:inine)?\)?)\.\s+(?=[a-z(])", ""),
    (r"^(?=\S*[āīūṛṝḷēōṁṃḥṅñṭḍṇśṣ\u0324])[a-z\-āīūṛṝḷēōṁṃḥṅñṭḍṇśṣ\u0324]+\.\s+(?=[a-z])", ""),          # "mahā-aśōka. a large …"
    (r"^([a-z-]+)\. (?=\()", r"\1 "),                                                                 # "paddy. (Oryza sativa L.)"
    (r"^(.+?)\.;? \1(?=\.?$)", r"\1"),                                                               # "gold. gold."
]
# what led to a list of forms at the end of a meaning: "to strut. present rel.", "greatness. s."
_FORMS_LEFT = re.compile(
    r"(?:(?<=[.;)?!])|(?<= etc)|,(?= also fem| plural))\s*(?:(?:(?:also |its |exceptional )?(?:fem|feminines?|pl|plural|genitve|genitive|accusative)"
    r"|(?:Nom|Gen|Dat|Acc|Loc|Abl)(?:(?:\.? and |\. )(?:Nom|Gen|Dat|Acc|Loc|Abl|pl|sing))*|p\. ?[Pp]s?|p\. v|va|fr|s|(?:\d+, )?& s"
    r"|declension|conjugation|present rel|3rd pers\. sing|often)\.?)$"
)


_WORD_DIVIDED = re.compile(r"\b([A-Za-z]{2,})- (?!and\b|or\b|to\b|in\b)([a-z]{2,})")                    # "a hand- box": at the end of a line
SOLID = set(                                                     # those of them that the book writes as one word elsewhere
    """antidysenterica backgammon backside beforehand blacksmiths childbirth cobweb cockroach flittermouse forefinger foresight
    grasshopper grindstone horseback inclose inclosed intertwining ironsmith legerdemain matchlock miscarrying nightfall
    offspring overcoming overspread overstepping overthrow overturned predestined remarried stronghold thunderbolt transmigration
    undergarment upbraiding upside whitewash""".split()
)


# after these a full stop only shortens the word; botanists' names among them
SHORTENED = re.compile(
    r"(?:^|[^\w])(?:g|e|viz|cf|esp|opp|v|t|i|q|o|p|rs?|s|Nos?|lbs|ozs|sing|plur|pl|pers|gen|dat|nom|masc|fem|cm|part|imp|var|lit|vulg"
    r"|syn|seq|vs|sc|dist|adv|rep|dupl?|reit|Śmd|MSS?|Mss|Reg|Nom|Gen|Dat|Acc|Loc|Abl|Instr|Pl|[A-Z]\w?|\d+)$"
)
BOTANISTS = re.compile(
    r"\b(?:Ach|Ait|Arn|Beauv|Benth|Berg|Blum|Bronn|Burm|Cass|Cav|Clarke|Colebr|Collad|Corr|Dalz|Dec|Decaisn|Del|Desv|Endl|Fenzl|Flemm"
    r"|Forsk|Forst|Gaertn|Gmel|Griff|Ham|Hassk|Herit|Heyne?|Hook|Hortul|Jacq|Juss|Koen|Kunth|Lam|Linn?|Lour|Mart|Medik?|Meisn|Miers|Mill"
    r"|Moench|Murr|Nees|Nutt|Oliv|Pers|Planch|Poir|Raddi|Retz|Rich|Rosc|Roth|Rottl|Roxb|Royle|Rumph|Salisb|Sch|Schott|Schrad|Schreb|Schult"
    r"|Scop|Ser|Sering|Shakesp|Shult|Sieb|Spreng|Spr|Stapf|Steud|Stocks|Swartz|Sw|Thunb|Thw|Trin|Vahl|Vent|Wall|Wight|Willd|Zoll)$"
)
GOES_ON_AFTER_STOP = re.compile(                                 # what goes on with the words before the stop
    r"(?:about|above|across|after|against|among|and|are|around|as|at|before|belonging|between|but|by|consisting|during|etc|for|from|in|into"
    r"|is|made|of|off|on|or|out|over|produced|round|than|that|through|together|under|until|up|upon|used|was|when|where|which|while|whilst"
    r"|who|whom|whose|with|within|without|worn|accompanied)\b"
)


def with_semicolons(text: str) -> str:
    """The full stops inside a meaning: "to remove (C.). ತೆಗೆ ... to seize" gives "to remove; to seize"."""

    def instead(stop: re.Match) -> str:
        before, after = text[: stop.start()], text[stop.end() :]
        goes_on = GOES_ON_AFTER_STOP.match(after)
        if BOTANISTS.search(before) and re.match(r"(?:an?|the|its|according)\b", after):
            return ".; "
        if BOTANISTS.search(before) or SHORTENED.search(before) or before.endswith("etc"):
            return ". "
        if after.startswith("("):
            return " "
        if before.count("(") > before.count(")"):
            return ", "
        if goes_on:
            return " " if before.endswith(")") else ", "
        return "; "

    return re.sub(r"\. (?=[a-z(])", instead, text)


def _after_etc(found: re.Match) -> str:
    """ "etc." and what separates it from the next words: a semicolon stays, and stands also where a quotation was left out."""
    if "." not in found[1]:
        return found[0]
    apart = ";" in found[1] or BREAK in found[1] and re.match(r"[a-z]", found[2]) and not GOES_ON_AFTER_STOP.match(found[2])
    return "etc." + (";" if apart and found[2] else "") + (" " if re.match(r"[^)\].,;:?!]", found[2]) else "")


def _after_abbreviation(found: re.Match) -> str:
    """One stop instead of two; but "Lin., the plant" keeps both."""
    if found[1] == ",":
        return found[2]
    if re.search(BOTANISTS.pattern + r"|\b(?:[A-Z]|DC|Br)$", found.string[: found.start()]) and found[2] in ",;" and re.match(r" [a-z]", found.string[found.end() :]):
        return found[1] + found[2]
    return found[1]


# "(Agati grandiflora Desv., ಶಿವಮಲ್ಲಿ, ಪಾಶುಪತ)": the Kannada names of the plant
_NAMES_AFTER_BOTANIST = re.compile(
    BOTANISTS.pattern[:-1].replace(r"\b(?:Ach", r"\b((?:DC|[A-Z]|Ach") + r"\.)[,;]? (?!(?:or|and|the|which|according|others|also)\b)"
    r"(?![^()]*\b(?:Lin|L|Roxb|Willd|Dec|Retz)\.)(?:= )?(?=[a-zāīūṛśṣ])[^()]*[āīūṛṝēōṁṃṅñṭḍṇśṣḷ][^()]*(?=\))"
)


# "K āma", "Vi ṣṇu", "rāk ṣasa": DSAL's text changes the type inside a word
_TORN = re.compile(r"\b([b-df-hj-np-tv-zB-DF-HJ-NP-TV-Z]|[Bb]h|Vi|Ko|Ca|Ga|ja|sa|e|ī|rāk|kaṅk) (?=[āīūēōṛḍṇṣṭḷṅñ][a-zāīūēōṛḍṇṣṭḷṅñś])")


def tidy(text: str) -> str:
    """A meaning without the words that only led to a quotation, a reference or a comparison."""
    before = rf"(?:^|[,;:.]?\s*(?<![A-Za-z])(?<!\bto ))(?:{_CONNECTIVE}|see|cf)\b\.?[\s,;:]*{QUOTATION_MARK}"
    while (shorter := re.sub(before, " " + QUOTATION_MARK, text)) != text:
        text = shorter
    text = text.replace(QUOTATION_MARK, "").rstrip(" ,;:-–—")
    shorter = re.sub(rf"[,;:.]\s*(?:(?:see|cf|{_CONNECTIVE_LAST})\b\.?[\s,;:]*)+$", "", text)
    text = shorter if re.search(LETTER, shorter) else text
    text = re.sub(r"^[)\].,;:\s]+", "", text)
    if text.count(")") > text.count("("):
        stop = "." if "." in text[-6:] else ""
        stray = r"(?<=[a-z?.!\"])[\s.]*(?:(?:[A-ZŚ][a-zśṣāēīō]*\.|z\.|\d+[;,.]?|twice|\))\s*)?\)\.?$"
        text = re.sub(stray, stop, text)
    text = re.sub(rf"\betc([\s.,;{BREAK}]+)(?=(\S*))", _after_etc, text).replace(BREAK, "")
    text = re.sub(r"\b[Nn]\. of\b", "name of", text)
    text = re.sub(r"(^|[\s(])(?:a |another |also )?(?:proper )?N\.(?! ab E)(?=\s|[,;:)]|$)", r"\1a proper name", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,;:.!?)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"(?<!etc)([.;,])\s*([.;,])+", _after_abbreviation, text)
    text = re.sub(r"\.\?$", "?", text)
    text = re.sub(r"^[\s.,;:!–—-]+(?=\S)", "", text).strip(" ,;:-–—")
    works = "My|Te|Tu|T|Mhr|Ct|Śmd|Smd|Hlā|Kk|Bp|Nn|Mr|Śm|Śs|Cpr|Rśv|Bh"
    text = re.sub(rf"(?<=[a-z,;:)])[\s,;]+(?:{works})\.\s*$", ".", text)
    for left, instead in _REFERENCES_LEFT:
        text = re.sub(left, instead, text)
    while (shorter := _FORMS_LEFT.sub("", text)) != text:
        text = shorter.rstrip(" ,;:")
    text = _WORD_DIVIDED.sub(lambda word: word[1] + ("" if (word[1] + word[2]).lower() in SOLID else "-") + word[2], text)
    text = _TORN.sub(r"\1", text)
    text = _NAMES_AFTER_BOTANIST.sub(r"\1", text)
    return with_semicolons(text.strip(" ;")) if re.search(LETTER + r"|\d", text) else ""


CLOSE_INITIALS = [set(pair) for pair in ("bv", "pb", "pv", "kg", "td", "cs", "ph")]


def _own_participles(words: list[str], head: str) -> list[str]:
    """The participles of the headword itself; what a quotation adds begins with another sound."""
    first = _roman(head).strip(" -")[:1]
    out = []
    for word in dict.fromkeys(words):
        form = _roman(word).strip(" -")
        if " " not in form and (form[:1] == first or {form[:1], first} in CLOSE_INITIALS):
            out.append(word)
    return out


SAME_CLASS = [set(letters) for letters in ("ಲಳಱರೞ", "ನಣ", "ಶಷಸ", "ಡಟದತ", "ಬಪವಮ", "ಗಕಹ", "ಜಚಯ")]


def with_ending(head: str, ending: str) -> str:
    """A spelling of which only the last syllables are printed: "ಅಲಿಗೆ. -ಳಿಗೆ" stands for ಅಳಿಗೆ."""
    whole, last = syllables(head), syllables(ending)
    if not whole or not last:
        return ending
    first = last[0][0]
    places = range(len(whole) - 1, max(-1, len(whole) - len(last) - 2), -1)
    found = [at for at in places if whole[at][0] == first] or [
        at for at in places if any(whole[at][0] in letters and first in letters for letters in SAME_CLASS)
    ]
    at = found[0] if found else max(1, len(whole) - len(last))
    if len(last) > 1 and len(whole) - at != len(last) and len(whole) - len(last) in found:
        at = len(whole) - len(last)
    joined = re.match(f"(?:.\u0ccd)*(?={first})", whole[at]) if whole[at][0] != first else None
    return "".join(whole[:at]) + (joined[0] if joined else "") + ending


def _bold_spellings(bold: str, head: str) -> tuple[list[str], list[str]]:
    """(second spellings printed in bold after the headword, whole or as an ending; the words after "=" there)"""
    bold = re.sub(r"<(?!/?kn>)[^>]+>", "", bold)
    spellings, equals = [], []
    for printed in re.finditer(r"<kn>([^<]+)(?:</kn>|$)", bold):
        before, after = bold[: printed.start()].rstrip(), bold[printed.end() :]
        analysis = re.match(r"\d*\s*-\s*(?:<kn>|[a-z])", after)
        if analysis or re.search(r"(?:=|\bof|[a-zāīūṛṇ]\d?-|\d-)$", before):
            continue
        in_parentheses = "(" in before and ")" not in before[before.rindex("(") :]
        if in_parentheses and not re.search(r"\($|</kn>[\s,.]*$", before):
            continue
        after_sign = False
        for part in re.split(r"(=)|[.,]\s*", printed[1]):
            if part == "=":
                after_sign = True
            word = (part or "").strip(" .,()?")
            if not re.search(KANNADA, word) or "-" in word.strip("-"):
                continue
            if after_sign:
                equals.append(word)
                continue
            full, own = word.strip(" -"), head.strip(" -*")
            ends = (word.startswith("-") or before.endswith("-")) and not head.startswith("-")
            if ends or len(syllables(full)) < len(syllables(own)) and _roman(full)[:1] != _roman(own)[:1]:
                full = own + full if full in ("ನ್", "ಂ") else with_ending(own, full)
            if re.sub("[ṅñ]", "ṁ", _roman(full)) != re.sub("[ṅñ]", "ṁ", _roman(own)):
                hyphen = "-" if head.endswith("-") or word.endswith("-") else ""
                spellings.append(("-" if head.startswith("-") else "") + full + hyphen)
    return spellings, equals


def _cut_to_words(record: dict) -> None:
    """Reduce what "=", "Tbh. of", "fr." and "P. p. of" introduce to the words that are named (see ``_reference``)."""
    for field in ("equals", "tadbhava_of", "from", "participle_of", "equals_in"):
        lists = [record[field]] if field != "equals_in" else list(record[field].values())
        for printed in lists:
            out = []
            for text, number, more, senses in printed:
                foreign = re.match(rf"\s*(?:one MS\.|a|K\.)?\s*(Sk|Mhr|H|Te|T|M|Tu)\.\s*({KANNADA}.*)$", text)
                if foreign:
                    record["cognates"].append(f"{foreign[1]}. {foreign[2]}")
                    continue
                words, doubtful = named(re.sub(r"^\s*(?:one MS\.|K\.)\s*", "", text))
                if doubtful:
                    record["doubts"].append("equals" if field == "equals_in" else field.replace("_", " "))
                if len(words) == 1 and number not in ("", "()"):
                    words[0][1] = number
                for word, homonym, meanings in words:            # "etc." and the meanings belong to the last word
                    last = word is words[-1][0]
                    out.append([word, homonym, more and last, meanings or (senses if last else [])])
            printed[:] = out
    record["equals_in"] = {sense: words for sense, words in record["equals_in"].items() if words}


# ----------------------------------------------------------------------------------------------- run-on compounds


def _split_compound(text: str, style: str) -> tuple[str, list[str], list[str], str, str]:
    """(the compound, other spellings, the parts printed after it, the rest of the text and its style)

    "—ಅಕ್ಕತಂಗಿ. -ತಂಗಿ 1. elder and younger sister"
    """

    def until(at: int) -> int:
        while at < len(text) and text[at] not in ".=?!()[]":
            blank = re.match(rf" +(?={KANNADA})", text[at:])      # between two words of a compound
            if style[at] != "k" and not (blank and style[at + blank.end()] == "k"):
                break
            at += 1
        return at

    start = re.match(r"[\s\[—–.-]*", text).end()
    end = until(start)
    while re.match(r"-\s*(?:[.,;=]|$)", text[end:]):             # "ನೆರಮನೆ, ನೆರೆ-."
        end += 1
        more = re.match(rf"\s*,\s*(?={KANNADA})", text[end:])
        if not more:
            break
        end = until(end + more.end())
    first, *others = [word.strip() for word in re.split(r",|\s(?=-)", text[start:end].strip(" ,;")) if word.strip()] or [""]
    first = first.strip(" -")
    parts = [word.strip(" -") for word in others if word.startswith("-")]
    spellings = [word for word in others if not word.startswith("-")]
    while True:
        dash = re.match(rf"[\s.,\u2009]*(?:[1-4]\.?\s*)?(?:(?:or|&)\s*)?[-—]\s*(?={KANNADA})", text[end:])
        if not dash or style[end + dash.end()] != "k":
            break
        at = end + dash.end()
        stop = until(at)
        part = text[at:stop]
        if len(part.split()) > 3:
            break
        parts += [word.strip(" -") for word in part.split(",") if word.strip(" -")]
        end = stop
        number = re.match(r"\s*(\d{1,2})(?=\.|\s*-|\s*=)", text[end:])
        if number and parts:
            parts[-1] += " " + number[1]
            end += number.end()
    bracket = re.match(rf"[\s.]*\(\s*-\s*({KANNADA}+(?:-{KANNADA}+)*)(?!-|{KANNADA})[^()]*\)", text[end:])     # "ನಾಗದಾಳಿ. (-ತಾಳಿ)."
    if bracket:
        parts.append(re.sub("^.\u0ccd-", "", bracket[1]))          # "ಮೀಮ್ಬುಲಿಗ. (-ಬ್-ಉಲಿಗ)": with a glide
        end += bracket.end()
    return first, spellings, parts, text[end:], style[end:]


def _is_analysis(text: str, before: str) -> bool:
    """Whether a dash introduces the last part of the compound before it: "— ನೆಲದಾವರೆ. 1. -ತಾವರೆ. the plant …"."""
    word = re.fullmatch(rf"[\s\[—–.-]*({KANNADA}+(?: +{KANNADA}+)*)[\s.,]*(?:\d{{1,2}}[\s.,]*)?", before)
    part = re.match(rf"[\s—–-]*({KANNADA}+)", text)
    if not (word and part):
        return False
    whole, end = sounds(_roman(word[1])), sounds(_roman(part[1]))
    end = end[1:] if len(end) > 1 and end[0][0] not in "aāiīuūeēoō" else end      # its first consonant changes
    return len(whole) > len(end) + 1 and whole[-len(end) :] == end


def _without_stray_blank(word: str, head: str) -> str:
    """The text has blanks inside words: "ಕಾ ಲ್ಕುಪ್ಪಸ" under ಕಾಲ್, "ಎಮ್ಮು ಳ್ಳುದು"."""
    first, _, rest = word.partition(" ")
    if rest and (re.match(r"(.)್\1", rest) or head.startswith(first) and not first.startswith(head) and (first + rest).startswith(head)):
        return first + rest
    return word


def _compound(text: str, style: str, head: str) -> dict:
    word, spellings, parts, text, style = _split_compound(text, style)
    word = _without_stray_blank(word, head.strip(" -"))
    start = re.match(r"\s*\.?\s*(?:\d\.\s+(?=\D))?", text).end()          # "ಅಡ್ಡಕಟ್ಟು. -ಕಟ್ಟು. 2. the fastening …": a second word
    record = Reader(text[start:], style[start:], word, in_compound=True).read()
    record |= {"native": word, "parts": parts, "spellings": spellings + record["spellings"]}
    return record


def _complete(compound: dict, head: str) -> None:
    named = [*compound["equals"], *compound["tadbhava_of"], *(ref for refs in compound["equals_in"].values() for ref in refs)]
    for reference in named:
        whole = _completed(reference[0], compound["native"], compound["parts"], head)
        if whole != reference[0]:                                # the number belongs to its first member
            reference[:2] = whole, ""
    compound["spellings"] = [_completed(each, compound["native"], compound["parts"], head) for each in compound["spellings"]]


def _take_second_forms(compound: dict) -> None:
    """Of what is printed after a compound, leave only its members in ``parts``.

    "ಎಡಗಾಲ್. -ಕಾಲ್, -ಗಾಲು", "ಅಡೆಗಲ್. -ಲ್ಲು. -ಕಲ್" and "ಕೆನ್ದೂಳ್. -ಳು" also give a second form of the compound, ಎಡಗಾಲು,
    ಅಡೆಗಲ್ಲು and ಕೆನ್ದೂಳು, and "ಹುರಿಗಡಬು. -ಕಡಬು. ಪುರಿಗಡಬು" gives it whole.
    """
    word, members, forms = compound["native"], [], []
    last = re.search("([\u0c95-\u0cb9\u0cde])[\u0cc1\u0ccd]$", word)
    ending = rf"(?:{last[1]}\u0ccd)?{last[1]}[\u0cc1\u0ccd]" if last else "(?!)"
    for part in sorted(compound["parts"], key=lambda part: bool(re.fullmatch(ending, part))):
        same = [member for member in members if _voiceless(member) == _voiceless(part)]
        if re.fullmatch(ending, part):
            forms.append(re.sub(ending + "$", "", word) + part)
        elif same and word.endswith(same[0][1:]):
            forms.append(word[: -len(same[0][1:])] + part[1:])
        elif members and " " not in part and len(syllables(part)) == len(syllables(word)):
            forms.append(part)
        else:
            members.append(part)
    compound["parts"] = members
    compound["spellings"] += [form for form in forms if form != word and form not in compound["spellings"]]


def _voiceless(member: str) -> str:
    """A key that the forms of a last member share: ಕಾಲ್ and ಗಾಲು, ಕಣ್ and ಗಣ್ಣು."""
    first = {voiced: hard for hard, voiced in ("ಕಗ", "ಚಜ", "ಟಡ", "ತದ", "ಪಬ", "ಪವ", "ಪಹ")}
    return first.get(member[:1], member[:1]) + re.sub("(.)\u0ccd(?=\\1)|[\u0cbf\u0cc1\u0ccd]$", "", member[1:])


def _completed(first: str, word: str, parts: list[str], head: str) -> str:
    """The compound that a spelling with a hyphen names, as the hyphen stands for the rest of the compound.

    "ಗುಳ್ಳದ ಕಾಯಿ. = ಗುಳದ-" names ಗುಳದ ಕಾಯಿ, "ನೆರಮನೆ, ನೆರೆ-" ನೆರೆಮನೆ, and "ಕೆನ್ದಳಿರ್. = ಚೆ-" ಚೆನ್ದಳಿರ್.
    """
    if not first.endswith("-") or first.startswith("-"):
        return first
    first, start = first.strip(" -"), head.strip(" -")
    whole = syllables(word)
    if re.fullmatch(r"(?:.್)*.[ಾ-ೌ]?", first):                    # one open syllable
        return first + word[len(whole[0]) :]
    if whole[: len(whole) // 2] == whole[len(whole) // 2 :]:                # "ಗಣಗಣ. = ಘಣ-"
        return first + " " * (" " in word) + first
    words = word.split(" ")
    if len(words) > 1:
        count = len(first.split())
        while count < len(words) - 1 and len(syllables("".join(words[:count]))) < len(syllables(first)) - 1:
            count += 1
        return " ".join([first, *(words[count:] or words[-1:])])
    ending = syllables(first)[-1]
    if ending in whole[len(syllables(start)) :] and len(syllables(first)) > len(syllables(start)):
        return first + "".join(whole[whole.index(ending, len(syllables(start))) + 1 :])
    if word.startswith(start) and re.match("[\u0c85-\u0cb9\u0cde]", word[len(start) :]):
        return first + word[len(start) :]
    if parts and len(syllables(parts[0])) > 1:
        return first + "".join(whole[-len(syllables(parts[0].split()[0])) :])
    return first + "".join(whole[len(syllables(start)) :])


NUMBER_OF_A_SENSE = re.compile(rf"(?:(?<=^)|(?<=[\s.)\[\]{KN}]))(\d{{1,2}}),\s+(?=[a-z=(\[]|[A-Z][a-z]+ |N\. of|$)")
# entries in which a number that seems to continue the headword's senses belongs to the compound before it
OWN_NUMBERS = set(
    "p28:e1 p69:e1 p86:e33 p152:e27 p305:e2 p1030:e26 p1068:e25 p1106:e34 p1156:e22 p44:e6 p504:e21 p1492:e8 p1634:e1 "
    "p1670:e26 p1725:e4 p1004:e15 p963:e6".split()
)


# entries in which a number is left out before a sense of the headword that follows a compound
NUMBER_LEFT_OUT = set("p36:e1 p61:e1 p127:e7 p195:e5 p981:e19".split())
# entries in which "2, …" after a compound that has a meaning of its own is still the next sense of the headword
HEADWORD_NUMBERS = set(
    "p36:e1 p100:e10 p255:e26 p278:e1 p313:e1 p339:e25 p424:e13 p444:e2 p462:e7 p464:e31 p489:e10 p630:e8 p751:e2 p785:e3 "
    "p803:e27 p806:e9 p821:e9 p860:e1 p860:e19 p957:e22 p981:e19 p988:e30 p1016:e45 p1037:e13 p1172:e3 p1179:e11 p1212:e12 "
    "p1257:e1 p1338:e1 p1594:e17 p1676:e14 p1740:e10 p1751:e16".split()
)


def _continues(ident: str, text: str, style: str, inside: list[int], start: int, end: int, last: int) -> int | None:
    """Where in a compound the headword's next sense begins: "2, …" after senses 1 of the headword and of the compound."""
    own, left_out = 1, ident in NUMBER_LEFT_OUT
    for found in NUMBER_OF_A_SENSE.finditer(text, start, end):
        at, number = found.start(1), int(found[1])
        if inside[at] or style[at] == "k":
            continue
        if number == own + 1 and number != last + 1:
            own = number
        elif number == last + 1 or left_out and number > last:
            before = "".join(text[x] if inside[x] == 0 and style[x] != "k" else " " for x in range(start, at))
            words = re.findall(r"(?<![A-Za-zāīūēōṛśṣṭḍṇṅñḷ.])[a-z]{3,}", before)
            has_meaning = any(word not in "rep dup dupl reit see and etc seq sum also the".split() for word in words)
            equated = any(text[x] == "=" and inside[x] == 0 for x in range(start, at))
            if number == own + 1 and (has_meaning or equated) and ident not in HEADWORD_NUMBERS:
                own = number
                continue
            return at
    return None


def _by_text(references: list[tuple[int, str, str]]) -> list[list[str]]:
    """[["Bp.", "40, 48; 18, 94"], ["Hlā."], …]: each text that is cited, with its places if any is given."""
    places: dict[str, list[str]] = {}
    for _, text, place in references:
        places.setdefault(text, []).append(place)
    return [[text, *filter(None, ["; ".join(dict.fromkeys(filter(None, of_text)))])] for text, of_text in places.items()]


def _in_order(ident: str, text: str, style: str, head: str) -> tuple[dict, list[dict]]:
    """The entry without its compounds, and the compounds. A sense of the headword can stand after a compound."""
    starts = compound_starts(text, style, head)
    first = starts[0] if starts else len(text)
    main = Reader(text[:first], style[:first], head).read()
    if not starts:
        return main | {"cited": _by_text(cited(text))}, []
    inside, later, count = depths(text), [], len(main["senses"])
    segments = list(zip(starts, [*starts[1:], len(text)]))
    letters, styles, renumbered = list(text), list(style), False

    def together() -> dict:
        moved, moved_style = "".join(" " + text[a:b] for a, b in later), "".join("t" + style[a:b] for a, b in later)
        return Reader(text[:first] + moved, style[:first] + moved_style, head).read()

    for start, end in segments:
        at = _continues(ident, text, style, inside, start, end, count)
        if at is None:
            continue
        if ident in OWN_NUMBERS:                                 # it is sense 2 of the compound
            digits = re.match(r"\d+", text[at:]).end()
            letters[at : at + digits] = ["2"] + [""] * (digits - 1)
            renumbered = True
            continue
        if ident == "p533:e4":                                   # a compound follows the sense without a dash
            at = text.index("2, a beam of a balance")
            end = text.index("see", at) if "see" in text[at:end] else end
        later.append((at, end))
        count = len(together()["senses"])
    if later:
        main = together()
        segments = [(a, min([x for x, _ in later if a <= x < b] + [b])) for a, b in segments]
    if renumbered:
        style = "".join(s if letter else "" for letter, s in zip(letters, styles))
        text = "".join(letters)
        starts = compound_starts(text, style, head)
        segments = list(zip(starts, [*starts[1:], len(text)]))
    joined: list[tuple[int, int]] = []
    for start, end in segments:
        start += text[start] == "="                              # typed for the dash
        if joined and joined[-1][1] == start and _is_analysis(text[start:end], text[slice(*joined[-1])]):
            joined[-1] = (joined[-1][0], end)
        else:
            joined.append((start, end))
    references = cited(text)
    main["cited"] = _by_text([each for each in references if not any(a <= each[0] < b for a, b in joined)])
    return main, [
        _compound(text[a:b], style[a:b], head) | {"cited": _by_text([each for each in references if a <= each[0] < b])}
        for a, b in joined
    ]


def _part_or_ending(text: str, style: str, head: str) -> tuple[str, str, str, str]:
    """What a dash right after the headword introduces: another ending of the word, or the second part of a compound.

    Returns (ending, part, the rest of the text, its style).
    """
    found = re.match(rf"\s*\(?\s*([-—])\s*({KANNADA}+)(?=[.,)]|\s*$|\s+[^{KN}\s])", text)
    if not found:
        return "", "", text, style
    word = found[2]
    own = re.split("[ .(-]", head.strip(" -"))[0] or head
    form, head_form = _roman(word), _roman(own)
    begins = max(2, len(head_form) - 1)
    if len(form) > len(head_form) and form[:begins] == head_form[:begins]:
        return "", "", text, style                               # a compound with the headword
    if len(syllables(word)) < len(syllables(own)) and form[:2] != head_form[:2]:
        after = found.end() + re.match(r"\s*\)?\s*\.?", text[found.end() :]).end()
        tail = head_form[-len(form) :]
        if len(form) > 2 and form[0] != tail[0] and form[1:] == tail[1:]:
            return "", word, text[after:], style[after:]         # "-ಕೆಱೆ" after a word in -ಗೆಱೆ
        return word, "", text[after:], style[after:]
    if found[1] == "—" or form[:2] != head_form[:2]:
        if not re.match(r"\s*\d*\.?\s*(?:rep|dupl|reit)", text[found.end() :]):
            return "", "", " = " + text[found.start(2) :], "ttt" + style[found.start(2) :]
    return "", "", text, style


def printed_roman(bold: str) -> tuple[str, str, list[list[str]]]:
    """The roman headword as printed, the number of the homonym, and the parts if a hyphen divides it.

    "ottu<sub>5</sub>-āse. 2." gives ("ottu-āse", "2", [["ottu", "5"], ["āse", ""]]).
    """
    text = re.sub(r"\s*(?:=\s*)?<kn>.*?(?:</kn>|$)", "", bold)
    text = re.sub(r"\s*(?:or\s*)<sub>.*?</sub>", "", text)       # "kempu-ane 1 or 2"
    text = re.sub(r"<sub>\D*(\d*).*?</sub>", r"_\1", text)        # the homonym numbers of the parts
    text = re.sub("<[^>]+>", "", text)
    text = re.sub(r"(?<=[^\W\d_])(\d+)(?=\s*-|[).]|$)|(?<=[^\W\d_])\s(\d+)(?=-[^\W\d])", r"_\1\2", text)       # "aka2-sālike"
    text = re.sub(r"[(\[][\s\d?._-]*[)\]]", " ", text)
    number = re.search(r"(?<=\.)\s*(\d{1,2})(?=\s*(?:[-.,(\[]|$))|(?<=\s)(\d{1,2})(?=\s*(?:\.|$))", text)
    if number:
        text = text[: number.start()] + " " + re.sub(r"^[-\d.,\s]+", "", text[number.end() :])
    text = re.sub(r"\s*\.(?=\s*(?:$|\())|(?<=\S)\.\s*-?\s*$", "", text)
    text = re.sub(r"\s+", " ", text).strip(" .,=")
    text = re.sub("n̄(?=[cj])|(?<=j)n̄", "ñ", text).replace("n̄", "ṇ")
    for typed, right in (("ạ", "a"), ("ụ", "u"), ("ä", "ā"), ("é", "e"), ("g̣", "g")):
        text = text.replace(typed, right)
    first = re.split(r"[.?]\s|[.,]$|,\s", re.sub(r"\s*\([^)]*\)?", "", text.strip("()")))[0]
    parts = [re.match(r"\s*(.*?)\s*(?:_(\d*))?[\s?]*$", part).groups("") for part in first.strip("- ").split("-")]
    divided = len(parts) > 1 and all(form for form, _ in parts) and "=" not in first
    return re.sub(r"_\d*", "", text), (number[1] or number[2]) if number else "", [list(p) for p in parts] if divided else []


def parse(ident: str, head_html: str, body_html: str) -> dict:
    """The record of an entry. ``ident`` is "p12:e3", the third entry on DSAL's page 12."""
    bold, rest = headword(body_html)
    if number := re.match(r"\s*(\d{1,2})\.\s", rest):         # the number of the homonym is not in bold type
        bold, rest = f"{bold} {number[1]}.", rest[number.end() :]
    text, style = flat(rest)
    head = plain(head_html)
    ending, part, text, style = _part_or_ending(text, style, head)
    record, compounds = _in_order(ident, text, style, head)
    if ending:
        record["spellings"].insert(0, with_ending(head, ending))
    record["parts"] = [part] if part else []
    spellings, equals = _bold_spellings(bold, head)
    record["spellings"] = [word for word in spellings if word not in record["spellings"]] + record["spellings"]
    record["equals"] = [*map(_reference, equals), *record["equals"]]
    for each in (record, *compounds):
        _cut_to_words(each)
    for each in compounds:
        _complete(each, head)
        _take_second_forms(each)
    printed, number, division = printed_roman(bold)
    return {"native": head, "roman": printed, "number": number, "division": division} | record | {"compounds": compounds}
