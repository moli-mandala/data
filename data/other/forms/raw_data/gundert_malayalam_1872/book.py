"""Put the parsed paragraphs in their places: the words that each explains, what they mean, what they hang on."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import parse
from labels import GRAMMAR, LANGUAGES, REGIONS, USAGE
from malayalam import CONSONANTS, LETTER, SIGNS, VIRAMA, transliterate
from words import aksharas, begin, complete

KEY = "gundert1872"
WORD = re.compile(rf"[{LETTER}]+")
UNLIKELY = re.compile(rf"(.){VIRAMA}\1|[{''.join(SIGNS)}ൻർൽൾൺളഴണങ]|[ങഞണനമ]{VIRAMA}[കഗചജടഡതദപബ]")      # what no word begins with
PAST = re.compile(r"(?:ച്ചു|ന്നു|ന്തു|ഞ്ഞു|ട്ടു|യ്തു|ണ്ടു|ങ്ങി|ക്കി|റ്റി|ട്ടി|ണ്ടി|ത്തി|ഴുതു|ാൻ|ാൾ|ാർ|ും|േണം|ച്ചാറെ)$")
VERBS = {"CV", "cv", "C.V", "C. V", "denV", "Den. V", "den V", "v. a", "a. v", "v. n", "n. v", "Inf", "act. V", "freqV", "Freq", "def. V", "defV", "2nd. CV", "2nd CV", "2d CV"}


def translit(word: str, final: str = "u") -> str:
    """Malayalam in the transcription of the DEDR; ṁ is written as the nasal that it stands for."""
    text = transliterate(word, final)
    for stops, nasal in (("kg", "ṅ"), ("cj", "ñ"), ("ṭḍ", "ṇ"), ("td", "n"), ("pb", "m")):
        text = re.sub(f"ṁ(?=[{stops}])", nasal, text)
    text = re.sub(r"ṁ(?![^\W\d_])", "m", text)
    return re.sub("chś|chch|cch", "cch", text)


def spelled(word: str) -> str:
    """A Malayalam word for comparison: without blanks, the final half-u, and the doubling that Gundert is not firm in."""
    word = re.sub(r"\s+", "", word)
    word = re.sub(f"(?:{VIRAMA}|ു)$", "", word)
    for final, letter in (("ൺ", "ണ"), ("ൻ", "ന"), ("ർ", "ര"), ("ൽ", "ല"), ("ൾ", "ള")):
        word = re.sub(f"{final}(?=[{''.join(CONSONANTS)}])", letter + VIRAMA, word)
    return re.sub(rf"(ര{VIRAMA})(.){VIRAMA}\2", r"\1\2", word)


def skeleton(word: str) -> str:
    """The consonants of a word without length, voice, aspiration and place of the nasals."""
    text = translit(word).replace("h", "")
    for some, one in (("ṅñṇṁ", "n"), ("g", "k"), ("j", "c"), ("ḍ", "ṭ"), ("d", "t"), ("b", "p"), ("śṣ", "s"), ("ṟ", "r"), ("ḷḻ", "l")):
        text = re.sub(f"[{some}]", one, text)
    return re.sub(r"(.)\1", r"\1", re.sub(r"[aiueoāīūēōr̥̄ ]", lambda m: "r" if m.group(0) == "r" else "", text))


GENDER = re.compile(r"(?:[ിീ]|ത്തി|ച്ചി|ിണി|ൾ|ാൾ)$")
PLURAL = re.compile(r"(?:മാർ|ർ|കൾ|ങ്ങൾ)$")
ALIKE = [set(pair) for pair in ("cs", "cy", "sy", "rl", "rn", "ḷr", "ḷl", "mv", "mn", "nñ", "pv", "vy", "kv", "ky", "tṭ", "ct", "nl", "nḷ", "ñy", "hk", "ts", "td")]


def distance(a: str, b: str) -> int:
    """How many consonants differ; one that turns into an unlike one counts twice."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (0 if x == y else 1 if {x, y} in ALIKE else 2))
    return row[-1]


def variant(one: str, other: str) -> bool:
    """Whether two words printed side by side are spellings of one word, not synonyms or a man and a woman."""
    if one[-1] in "ൻർ" and (GENDER.search(other) or PLURAL.search(other)):
        return False
    a, b = skeleton(one), skeleton(other)
    return a[:1] == b[:1] and (a == b or min(len(a), len(b)) > 2 and distance(a, b) <= (2 if min(len(a), len(b)) > 6 else 1))


@dataclass(eq=False)
class Form:
    native: str
    relation: str = ""                          # "" for the word itself, "variant" or "beside" for the next ones
    labels: list[str] = field(default_factory=list)
    gloss: str | None = None                    # a further word that has a meaning of its own


@dataclass(eq=False)
class Word:
    """One paragraph of the book and the words that it explains."""

    page: int                                   # DSAL's page: the one on which the article ends
    entry: int
    paragraph: int                              # 0 for the first word of an article
    text: str
    par: parse.Paragraph
    printed: int
    step: int                                   # 0 main word, 1 word under it, 2 word under that one
    up: Word | None = None
    group: str = ""                             # ``(പരം): പരപക്ഷം``: the word that this and the next ones begin with
    forms: list[Form] = field(default_factory=list)
    status: str = ""
    gloss: str = ""
    remarks: list[str] = field(default_factory=list)
    keys: list[str] = field(default_factory=list)
    link: object = None

    @property
    def key(self) -> str:
        return f"{KEY}:p{self.page}:e{self.entry}" + (f":sub:{self.paragraph}" if self.paragraph else "")

    @property
    def native(self) -> str:
        return self.forms[0].native if self.forms else ""

    @property
    def source(self) -> str:
        return f"{KEY}[p. {self.printed}]"


def label_tags(labels: list[str]) -> list[str]:
    return [tag for name in labels for tag in [GRAMMAR.get(name) or USAGE.get(name)] if tag]


class Book:
    def __init__(self, texts: dict[tuple[int, int], str], folder: Path):
        self.words: list[Word] = []
        self.decisions: dict[tuple[int, int, int, str], str] = {}
        self.used: set[tuple[int, int, int, str]] = set()
        with (folder / "editorial.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                self.decisions[int(row["page"]), int(row["entry"]), int(row["paragraph"]), row["field"]] = row["value"]
        layout = {}
        with (folder / "print.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                layout[int(row["page"]), int(row["entry"]), int(row["paragraph"])] = row["printed_page"], row["step"]
        for (page, entry), article in texts.items():
            self._article(page, entry, article, layout)
        self.known = {f for word in self.words for f in word.par.forms[:1] if WORD.fullmatch(f)}
        for word in self.words:
            self._forms(word)
        self.index: dict[str, list[Word]] = defaultdict(list)
        for word in self.words:
            for form in word.forms:
                if word not in self.index[spelled(form.native)]:
                    self.index[spelled(form.native)].append(word)

    # ------------------------------------------------------------------ places

    def _article(self, page: int, entry: int, article: str, layout: dict) -> None:
        read = parse.paragraphs(article)
        printed, main, under = page, None, None
        for number in range(article.count("¶") + 1):
            new, step = layout.get((page, entry, number), ("", ""))
            printed = int(new or printed)
            if number not in read:
                continue
            word = Word(page, entry, number, read[number], parse.read(read[number], number == 0), printed,
                        int(step) if step else 1 if number else 0)
            named = re.match(r"\s*\(⟨([^⟩]*)⟩[^()]*\)\s*[:.,]?\s*[⟨&]", word.text)
            if number and named and step != "2":
                word.step, word.group = 0, named.group(1).split(",")[0].strip()
            if word.step == 0:
                main, under = word, None
            else:
                word.up = under if word.step == 2 and under else main
                word.group = "" if word.step == 2 else main.group
                if word.step == 1:
                    under = word
            self.words.append(word)

    # ------------------------------------------------------------------ the words of a paragraph

    def decision(self, word: Word, name: str) -> str | None:
        where = (word.page, word.entry, word.paragraph, name)
        if where in self.decisions:
            self.used.add(where)
        return self.decisions.get(where)

    def _classes(self, word: Word) -> set[str]:
        return {c for c in re.split(r"\s+(?=I)|(?<=[.\w])\s*(?:&|and|or)\s*|:\s*|(?<=V)\.\s*(?:I|1)|[.,:]\s*$", word.par.prefix) if c}

    def _forms(self, word: Word) -> None:
        par, fixed = word.par, self.decision(word, "headword")
        printed = [form for form in par.forms if form.strip("—")]
        if fixed == "none":
            word.status = "left out: decided by hand"
            return
        if fixed and fixed != "=":
            printed = fixed.split("|")
        if not printed:
            word.status = "left out: no word is printed first"
            return
        printed[0] = re.sub(r"^\([^)]*\):?\s*(?=.)", "", printed[0])                     # (വി) വികചം
        if not fixed:
            printed = self._phrase(word, printed)
            if not printed:
                return
        out: list[Form] = []
        full = printed[0]
        stem = word.group or (word.up.native if word.up else "")
        for how, text in [("", form) for form in printed] + ([] if fixed and fixed != "=" else par.more):
            dash = text.startswith("—") or "—" in how
            starts = text.endswith("—") and out
            text = self._joined(text.strip("— "))
            if out and not fixed and not text.startswith(full[0]):
                dash = dash or UNLIKELY.match(text) or len(aksharas(text)) == 1 and text not in self.known
            if out and text in parse.PAST and full.endswith("ക"):                         # the past in common speech
                continue
            if starts:
                text = begin(full, text)
            elif dash and out and not fixed:
                text = complete(full, text, self.known - {full}, stem) if WORD.fullmatch(text) and WORD.fullmatch(full) else ""
            if out and not fixed and " " in text and not (text.endswith("ക") and len(text.split()) < 4):
                word.remarks.append(f"not made a row: {how} {text}".replace("  ", " "))
                continue
            for form in self._optional(self._joined(text)):
                if not re.fullmatch(rf"[{LETTER}]+(?: [{LETTER}]+)*", form):
                    if out:
                        word.remarks.append(f"not made a row: {how} {text}".replace("  ", " "))
                    continue
                if any(form == f.native for f in out):
                    continue
                labels = [x.strip() for x in re.findall(r"(?:N\. pr|part\. pass|[A-Za-z]+\d?)(?=\.)", how)]
                relation = "" if not out else "variant" if variant(out[0].native, form) else "beside"
                out.append(Form(form, relation, labels))
                full = form
        word.forms = out
        if not out:
            word.status = "left out: the word is printed short or damaged"

    @staticmethod
    def _joined(text: str) -> str:
        """DSAL's blanks at the line ends of the book, where the second part cannot begin a word."""
        return re.sub(rf"(?<=[{LETTER}])\s+(?={UNLIKELY.pattern})", "", text)

    @staticmethod
    def _optional(text: str) -> list[str]:
        """``കപ്പ(ൽ)ച്ചക്ക`` is കപ്പച്ചക്ക and കപ്പൽച്ചക്ക."""
        text = re.sub(r"\s*\((?!.*\)).*$", "", text)
        if re.search(rf"[{LETTER}]\([{LETTER}]+\)\s?[{LETTER}]", text):
            return [re.sub(r"\s*\([^)]*\)\s*", "", text), re.sub(r"[()]\s*", "", text)]
        return [re.sub(r"\s*\([^)]*\)", "", text).strip()]

    def _phrase(self, word: Word, printed: list[str]) -> list[str]:
        """Keep phrases of the dictionary, drop quotations: a phrase ends in the infinitive, a quotation in a finite verb."""
        first = self._joined(printed[0])
        parts = first.split()
        short = re.fullmatch(rf"([{LETTER}]{{1,4}})\. ?([{LETTER}]+)", first)
        if short:                                                                         # ച. പൊട്ടിക്ക
            head = word.up.native if word.up else ""
            if not head.startswith(short.group(1)) or not self.meaning(word):
                word.status = "left out: printed short"
                return []
            rest = short.group(2)
            if rest.endswith("ക"):
                return [f"{head} {rest}", *printed[1:]]
            stem = head[:-1] if head.endswith("ം") else head
            return [stem + rest if head.endswith("ം") or re.match(rf"(.){VIRAMA}\1", rest) else f"{head} {rest}", *printed[1:]]
        if len(parts) == 1:
            if re.search(r"['’.]", first):
                word.status = "left out: a quotation or a word printed short"
                return []
            return [first, *printed[1:]]
        classes = self._classes(word)
        if classes & VERBS and parts[-1].endswith("ക") and WORD.fullmatch(parts[-1]):
            word.remarks.append(f"printed with an object: {first}")
            return [parts[-1]]
        if self.meaning(word) and parts[-1].endswith("ക") and len(parts) < 4 and not re.search(r"['’.]", first):
            return [first, *printed[1:]]
        word.status = "left out: a quotation" if PAST.search(parts[-1]) or len(parts) > 3 else "left out: a phrase"
        return []

    @staticmethod
    def meaning(word: Word) -> bool:
        return any(sense.meaning for sense in word.par.senses)

    # ------------------------------------------------------------------ looking words up

    def find(self, native: str, but: Word | None = None) -> list[Word]:
        """The words of that spelling, main words before the others."""
        found = [w for w in self.index.get(spelled(native), ()) if w is not but]
        return [w for w in found if w.step == 0] or found
