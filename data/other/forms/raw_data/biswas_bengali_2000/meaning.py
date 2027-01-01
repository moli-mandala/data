"""The meaning of one section of an article, apart from its examples, its references and its remarks."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import labels
from parse import Article, Section

# private characters: around the number of a part that is not text, and around a Bengali word that stays in the text
PART, PART_END, WORD, WORD_END = "\ue000", "\ue001", "\ue002", "\ue003"
MARK = re.compile(rf"{PART}(\d+){PART_END}")


@dataclass
class Meaning:
    gloss: str = ""
    label: str = ""                                                      # the labels with which the section begins
    examples: list[tuple[str, str, str]] = field(default_factory=list)   # (the sense it illustrates, Bengali, translation)
    also: list[tuple[str, str]] = field(default_factory=list)            # (sense, Bengali) of "(also X)"


# ---------------------------------------------------------------- punctuation

ABBREVIATION = re.compile(r"\b(?:etc|approx|e\.g|i\.e|sq|ft|lbs|cm|kg|[A-Z]\. ?[A-Z])\.$")               # whose stop stays


def tidy(text: str) -> str:
    """Blanks and stops as they should be after a part has been taken out."""
    def after_bracket(match: re.Match) -> str:                                        # "(fig.). state of"
        joined = labels.is_group(match[1]) or match[1].startswith("of ")
        return f"({match[1]}) " if joined else f"({match[1]}); "

    def one_stop(match: re.Match) -> str:                                             # an abbreviation keeps its stop before a comma or semicolon
        stop = ";" if ";" in match[0] else "," if match[0].endswith(",") else ""
        return "." + stop if ABBREVIATION.search(match.string[:match.start() + 1]) else stop.replace(",", "") or "."

    text = re.sub(r"\(\s*[,;:.।]*\s*\)", "", text)
    text = re.sub(r"\s+", " ", text.replace("।", ". "))
    text = re.sub(r"\(\s+", "(", re.sub(r"\s+([,;:!?)]|\.(?!\d))", r"\1", text))
    text = re.sub(r"\(([^()]*)\)\s*\.\s*(?=[a-z])", after_bracket, text)
    text = re.sub(r"\bpl\.(?=[a-z]{3})", "pl. ", text)
    text = re.sub(r"([,;])(?=[A-Za-z(])", r"\1 ", text)
    text = re.sub(r"([;,])(?:\s*[;,])+", lambda m: ";" if ";" in m[0] else ",", text)
    text = re.sub(r"\.(?:\s*[.;,])+", one_stop, text)
    return re.sub(r"^(?:[\s,;:&—–]|\.(?!\d))+", "", text).strip()


def trim(text: str) -> str:
    """No stop at the end, but for an abbreviation."""
    text = text.strip()
    while re.search(r"[\s,;:.]$", text) and not ABBREVIATION.search(text):
        text = text[:-1].rstrip()
    return text


KEEP_STOP = set("etc eg ie viz sq approx Mr Mrs Dr St ft cf lbs lb no No oz kgs kg cm gms gm grs gr al ps per pers i t pronun pron ref infi "
                "imp gen deg pos super com v n a abbr op dim Sc Com Co p".split())


def join_meanings(text: str) -> str:
    """A full stop between two meanings becomes a semicolon; one before a closing bracket goes."""
    def replace(match: re.Match) -> str:
        word, after = match[1], text[match.end():]
        if word.replace(".", "") in KEEP_STOP or re.search(r"(?:^|\.)[A-Z]$|[A-Z]\.[A-Z]", word):
            return match[0]
        if after.startswith(")") or not after or re.fullmatch(r"\s*\([^()]*\)\.?\s*", after):  # the last bracket belongs to the last meaning
            return word
        return word + ";" if re.match(r"\s+[A-Za-z(\d]", after) else match[0]

    return re.sub(r"((?<![A-Za-z.\d])(?:[A-Za-z]+\.)*[A-Za-z]+|\))\.(?![A-Za-z\d])", replace, text)


def of_a_woman(gloss: str) -> str:
    """The meaning of a feminine: "a master (fem. a mistress); an employer" → a mistress; an employer"""
    return re.sub(r"(?:(?<=; )|(?<=, )|^)[^;,()]* \(feminine: ([^()]*)\)", r"\1", gloss)


def senses(gloss: str) -> list[str]:
    """What stands between the semicolons of a meaning, outside brackets."""
    found, depth = [""], 0
    for piece in re.split(r"(; |[()])", gloss):
        depth += (piece == "(") - (piece == ")")
        if piece == "; " and depth <= 0:
            found.append("")
        else:
            found[-1] += piece
    return [sense for sense in found if sense]


def last_sense(text: str) -> str:
    """The sense that a bracket illustrates: the text since the last semicolon or sentence, outside brackets."""
    text = MARK.sub("", text)
    depth, i = 0, len(text)
    while i > 0:
        sign = text[i - 1]
        if sign == ")":
            depth += 1
        elif sign == "(":
            if depth == 0:
                break
            depth -= 1
        elif depth == 0 and (sign == ";" or sign == "." and re.search(r"[a-z)]\.$", text[:i]) and re.match(r"\s+[A-Z(a-z]", text[i:])
                             and not re.search(r"\b(?:etc|esp|usu|e\.g|i\.e|cp|fig|lit)\.$", text[:i])):
            break
        i -= 1
    sense = trim(re.sub(r"\([^()]*$", "", tidy(re.sub(r"\(\s*\)", "", text[i:]))))
    return sense


# ---------------------------------------------------------------- "the month of Bhadra (ভাদ্র)"

ENGLISH = {"manner", "light", "line", "railline", "day", "the", "time", "man", "one"}
FOLDED = (("chh", "c"), ("ch", "c"), ("ck", "k"), ("sh", "s"), ("x", "ks"), ("q", "k"), ("v", "b"), ("w", "b"), ("y", "j"),
          ("z", "j"), ("jj", "j"), ("m", "n"))


def skeleton(word: str) -> str:
    """The consonants of a word in English or scholarly spelling, for a rough comparison."""
    word = re.sub(r"ic(s?)$", r"ik\1", word.replace("ḥ", "s"))
    word = "".join(c for c in unicodedata.normalize("NFD", word.lower()) if not unicodedata.combining(c))
    word = word.replace("ŋ", "n").replace("ṅ", "n")
    for old, new in FOLDED:
        word = word.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", re.sub("[^a-z]|[aeiouh]", "", word))


def is_same_name(english: str, roman: str) -> bool:
    """Whether an English text ends with the Bengali word itself, which then says nothing new."""
    words = re.findall(r"[A-Za-z]+", re.sub(r"[’']s\b", "", english))[-3:]
    name = skeleton(roman)
    if not words or words[-1] in ENGLISH:
        return False
    if words[-1].lower() == "".join(c for c in unicodedata.normalize("NFD", roman) if not unicodedata.combining(c)):
        return True
    if len(name) < 2:
        return len(name) == 1 and name in (skeleton(words[-1]), skeleton(words[-1].removesuffix("s"))) and words[-1][0].isupper()
    phrase, capital = bool(re.search(r"[\s-]", roman)), words[-1][0].isupper()
    if phrase and not capital:                                                          # "to mention (নাম উঠানো)"
        return False
    needed = 0.75 if capital and not phrase else 0.9
    for n in (1, 2, 3):
        joined = skeleton("".join(words[-n:]))
        for one in (joined, re.sub("s$", "", joined)):
            if len(one) >= 2 and one[0] == name[0] and SequenceMatcher(None, one, name).ratio() >= needed:
                return True
    return False


# ---------------------------------------------------------------- remarks

USAGE = re.compile(
    r"^\(((?:(?:chiefly|mostly|usually|often|also|now) )*(?:used (?:chiefly |mostly |usually |only )?(?:as|in) (?:an? )?(?:suffix(?:es)?|"
    r"prefix(?:es)?|correlative|compounds?|noun|adverb|preposition|interjection|legal term|masculine)\b|in compounds\b|"
    r"originally feminine\b)[^()]*)\)\s*")


def aside(gloss: str) -> tuple[str, list[str]]:
    """(meaning, remarks): how the word is used and the English words that the book compares are no part of its meaning."""
    remarks, compared = [], []
    if found := USAGE.match(gloss):
        remarks.append(re.sub(r"(\bcorrelative of )([^\s;,]+)$", r"\1<i>\2</i>", found[1]))
        gloss = gloss[found.end():].replace(f"; ({found[1]}) ", "; ")
    if found := re.match(r"used as a (suffix|prefix) (?:indicating|denoting):?\s*", gloss):
        remarks.append(f"used as a {found[1]}")
        gloss = gloss[found.end():]

    def keep(text: str) -> None:
        for piece in re.split(r"[,;]?\s*\bcompare\s+", text):
            if piece.strip(" ,;"):
                compared.append(re.sub(r"^-\s+", "", piece.strip(" ,;")))

    def in_bracket(match: re.Match) -> str:
        head, named, tail = match[1].partition("compare ")
        if not named or re.search(r"\b(?:to|beyond|be)\s*$", head):
            return match[0]
        keep(tail)
        head = head.strip(" ,;")
        return f" ({head})" if head else ""

    def outside(match: re.Match) -> str:
        keep(match[2])
        return match[1]

    gloss = re.sub(r"\s*\(([^()]*\bcompare [^()]*)\)", in_bracket, gloss)
    gloss = re.sub(r"(^|(?<=[.!?)]) |[,;] ?|(?<=[a-z]) )(?<!to )(?<!beyond )(?<!be )compare\s+((?:[^;()]|\([^()]*\))*)", outside, gloss)
    if compared:
        gloss = trim(tidy(re.sub(r"^[;,]\s*", "", re.sub(r"([;,])\s*(?=[;,]|$)", "", gloss))))
    return gloss, remarks + [f"compare {words}" for words in compared]


# ---------------------------------------------------------------- one section

def write_labels(text: str) -> str:
    """Write out the labels in brackets: "(poet. & obs.)"."""
    def bracket(match: re.Match) -> str:
        inner = re.sub(r"^([A-Za-z][a-z., &]*?)\s*(?:[—–]|(?<=\.)-)\s*(?=[a-z])", r"\1, ", match[1].strip())      # "(gr.—of words)"
        inner = re.sub(r"^(gr|math|mus|rhet)\.\s*(?=of\b)", r"\1., ", inner)                            # "(gr. of a verb)"
        return f"({labels.expand_group(inner) if labels.is_group(inner) else inner})"

    return re.sub(r"\((?:compare)\)\s*", "compare ", labels.expand_text(re.sub(r"\(([^()]*)\)", bracket, text)))


def set_words(text: str) -> str:
    """Bengali words in roman letters stand between blanks, but not before a hyphen or inside quotation marks."""
    text = re.sub(f"{WORD_END}(?=')", "", re.sub(f"(?<='){WORD}", "", text))
    text = re.sub(rf"-{WORD_END}\s+(?=sound)", "-", re.sub(f"-?{WORD_END}(?=-)", "", text))
    return text.replace(WORD, " ").replace(WORD_END, " ")


def polish_sense(text: str) -> str:
    """The same for the sense that an example illustrates."""
    text = set_words(write_labels(re.sub(rf"\((?:see|pron|pronun)\.?:?\s*(?:{WORD}[^()]*)?\)\s*", "", text)))
    text = trim(tidy(join_meanings(tidy(text))))
    return re.sub(r"(?:^|(?<=\) ))(?:same as|of)(?:, and—|(?= to be )|$)\s*", "", text).strip()         # what is left of "same as নাশক"


class SectionReader:
    """Takes a section apart. ``roman`` writes a Bengali word of the article, with ``~`` for the headword, in roman letters."""

    def __init__(self, section: Section, article: Article, book):
        self.found = Meaning()
        self.parts = [part for part in section.parts if part.kind != "text"]
        self.kinds = {part.kind for part in self.parts}
        self.roman = lambda text: book.text(book.full(article, text))
        text, n = "", 0
        for part in section.parts:
            if part.kind == "text":
                text += part.text
            else:
                text += f"{PART}{n}{PART_END}"
                n += 1
        self.text = text
        self.done: list[tuple[int, int, str]] = []                                      # what the present pass has replaced

    def replace(self, pattern: str | re.Pattern, how, text: str) -> str:
        """``re.sub``, but ``how`` can ask what the text before its match has become."""
        self.done = []

        def one(match: re.Match) -> str:
            new = how(match)
            self.done.append((match.start(), match.end(), new))
            return new

        return re.sub(pattern, one, text)

    def before(self, match: re.Match) -> str:
        out, at = "", 0
        for start, end, new in self.done:
            out, at = out + match.string[at:start] + (new or "()"), end                    # "to break (). to stream out"
        return out + match.string[at:match.start()]

    def is_name(self, before: str, word: str) -> bool:
        """"the month of Bhadra (ভাদ্র)": the Bengali word is no example."""
        return is_same_name(MARK.sub("", before), self.roman(word))

    def is_translated(self, number: str, text: str) -> bool:
        """(X = the meaning) and, if X is a phrase, (X the meaning)"""
        return bool(re.match(r"\s*[?!।]*\s*=", text) or " " in self.parts[int(number)].text.strip(" ?!।") and re.match(r"\s+[a-z]", text))

    def add_example(self, sense: str, number: str, translation: str = "") -> None:
        self.found.examples.append((sense, self.parts[int(number)].text.strip(" ,;"), translation))

    def bracket(self, match: re.Match) -> str:
        """A bracket with Bengali in it: examples, "(also X)", "(see X)", or words that belong to the text."""
        inner, before = match[1], self.before(match)
        numbers = MARK.findall(inner)
        if not numbers:
            return match[0]
        kinds, plain, sense = {self.parts[int(i)].kind for i in numbers}, MARK.sub("", inner), last_sense(before)
        if kinds == {"example"}:
            if re.fullmatch(r"[\s,;/।.!?&]*(?:(?:usu|esp|chiefly|e\.? ?g|as|or|and|etc|pop)\.?[\s,;/।.!?&]*)*", plain):
                for i in numbers:
                    if "usu" in plain or not self.is_name(before, self.parts[int(i)].text):
                        self.add_example(sense, i)
                return ""
            pieces = MARK.split(inner)                                             # text, number, text, number, text …
            pairs = list(zip(pieces[1::2], pieces[2::2]))
            if not pieces[0].strip(" ,;") and all(self.is_translated(i, text) or not text.strip(" ,;.।") for i, text in pairs):
                for i, text in pairs:
                    translation = trim(tidy(write_labels(re.sub(r"^\s*[?!।]*\s*=?\s*", "", text))))
                    self.add_example("" if translation else sense, i, translation)
                return ""
        if kinds == {"reference"}:
            relation = self.parts[int(numbers[0])].label.lower()
            if "also" in relation and "see" not in relation:
                self.found.also += [(sense, self.parts[int(i)].text) for i in numbers]
                return ""
            if "see" in relation or relation.startswith("cp") or "same as" in relation:
                return ""
        return "(" + MARK.sub(lambda m: f"{WORD}{self.roman(self.parts[int(m[1])].text)}{WORD_END}", inner) + ")"

    def outside_bracket(self, match: re.Match) -> str:
        part, before = self.parts[int(match[1])], self.before(match)
        if part.kind in ("inflected", "reference"):
            return ""
        if part.kind == "example":
            if not self.is_name(before, part.text):
                self.add_example(last_sense(before), match[1])
            return ""
        roman = self.roman(part.text)
        if re.search(r"[A-Z][a-z]+ ?$", before) and is_same_name(MARK.sub("", before), roman):              # "Shiva শিব"
            return ""
        return f"{WORD}{roman}{WORD_END}"

    def take_out_bengali(self) -> str:
        text = self.text
        if "inflected" in self.kinds:                                                   # "fem. X": the label goes with the word
            text = re.sub(r"\{([^{}]*)\}\s*\.?\s*(?=" + PART + ")", lambda m: "" if re.search(
                "fem|masc|mas|pl|sing|neut|compar|super|imp", m[1]) else m[0], text)
        text = re.sub(r"_([^_]*)_", r"\1", re.sub(r"\{([^{}]*)\}", r"\1", text))
        text = re.sub(r"\s*\.{3,}\s*", " … ", text)
        for _ in range(3):                                                              # brackets in brackets
            new = self.replace(rf"\(([^()]*{PART}[^()]*)\)", self.bracket, text)
            if new == text:
                break
            text = new
        text = self.replace(rf"\(((?:[^()]|\([^()]*\))*{PART}(?:[^()]|\([^()]*\))*)\)", self.bracket, text)     # "(X = fort; (fig.) success)"
        for i, part in enumerate(self.parts):                                           # the words that introduce a reference
            if part.kind == "reference":
                words = r"(?:and|&|or|,)" if part.label == "+" else re.escape(part.label)
                text = re.sub(rf"{words}\s*{PART}{i}{PART_END}", "", text)
        inflected = "|".join(str(i) for i, part in enumerate(self.parts) if part.kind == "inflected")
        if inflected:
            text = re.sub(rf"(?:\s*(?:,|;|or|and|&)\s*)*(?={PART}(?:{inflected}){PART_END})", "", text)
        text = self.replace(MARK, self.outside_bracket, text)
        text = set_words(text)
        return re.sub(r"\brespectively\b", "", text) if "reference" in self.kinds else text

    def read(self) -> Meaning:
        text, found = tidy(self.take_out_bengali()), self.found
        first = re.match(r"\(([^()]*)\)[\s,:—-]*", text)
        if first and labels.is_group(first[1]):
            found.label, text = first[1].strip(), text[first.end():]
        text = write_labels(text)
        text = re.sub(r"\s*\(see (?:above|below|[^()]*<i>)[^()]*\)", "", text)
        text = re.sub(r"\s+—", "—", re.sub(r";\s*—\s*", "; ", text))
        found.gloss = trim(tidy(join_meanings(tidy(text))))
        found.examples = [(polish_sense(sense), word, translation) for sense, word, translation in found.examples]
        found.also = [(polish_sense(sense), word) for sense, word in found.also]
        return found


def read_meaning(section: Section, article: Article, book) -> Meaning:
    return SectionReader(section, article, book).read()
