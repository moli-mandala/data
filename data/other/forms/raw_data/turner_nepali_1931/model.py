"""Turn the parsed articles of Turner's Nepali dictionary into rows for Jambu.

    an article with a meaning                 one row
    a spelling printed beside a headword      a variant row of that headword
    ``X, v. Y``                               X is a variant row of Y
    ``X = Y q.v.``                            a row with Y's meaning and the note "= Y"
    ``X, emph. of Y``                         a variant row of Y with the tag of the form
    ``X, in Z q.v.``                          a row with the meaning "(in Z) …"
    ``X, s. (obl. Y)``                        Y is a variant row of X with the tag of the form
    an article of the addenda                 more text for the article it names, or a new word

Phrases and examples go to the entry texts, the square bracket to ``Etymology``.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

import parse
from devanagari import devanagari
from headwords import Headwords, complete

KEY = "turner1931"
FORM_FIELDS = ("Language_ID Parameter_ID Form Gloss Native Phonemic Notes Source Cognateset Etymology Entry_Key "
               "Variant_Of_Key Borrowed_From_Key Derivation_Parent_Keys Tags").split()
TEXT_FIELDS = "Form_ID Entry_Key Position Kind Format Content Source".split()
ADDENDA = 645                                   # first DSAL page of the addenda
LITERAL, USAGE = 10, 20                         # positions below 10 belong to the Etymology field

LABEL_TAGS = {
    "learned": "formal", "colloquial": "colloquial", "archaic": "archaic", "vulgar": "vulgar", "poetic": "poetic",
    "honorific": "honorific", "polite": "polite", "pejorative": "pejorative", "emph": "emph",
    "W": "dialect:N:turner-n-western:Western", "E": "dialect:N:turner-n-eastern:Eastern",
    "Darj": "dialect:N:turner-n-darjeeling:Darjeeling", "Tarai": "dialect:N:cdial-N-tarai:Tarai",
}
FORM_WORDS = {
    "emph": "emphatic", "f": "feminine", "fem": "feminine", "m": "masculine", "obl": "oblique", "pl": "plural",
    "plur": "plural", "sg": "singular", "dir": "direct", "pres": "present", "past": "past", "fut": "future",
    "imperat": "imperative", "absol": "absolutive", "neg": "negative", "part": "participle", "honor": "honorific",
    "1st": "first person", "2nd": "second person", "3rd": "third person", "abs": "absolutive", "pass": "passive",
    "caus": "causative", "cont": "continuous",
}


@dataclass(eq=False)
class Article:
    page: int                                   # DSAL's page, which is one too high for 207 first articles
    number: int
    native: str                                 # DSAL's Devanagari
    raw: str                                    # DSAL's article
    record: dict                                # parse.read_article of the repaired article
    printed: str                                # printed page
    written: str = ""                           # the printed Devanagari, where it is not the roman form letter by letter
    repairs: list[str] = field(default_factory=list)
    addenda: list[Article] = field(default_factory=list)
    targets: list[Article] = field(default_factory=list)
    alone: bool = False                         # a cross-reference that keeps a row of its own
    status: str = ""
    keys: list[str] = field(default_factory=list)
    link: object = None
    remarks: list[str] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.record["head"]

    @property
    def kind(self) -> str:
        return self.record["kind"]

    @property
    def key(self) -> str:
        return f"{KEY}:p{self.page}:e{self.number}"

    @property
    def source(self) -> str:
        raised = "".join(parse.SUPERSCRIPT[int(n) - 1] for n in self.record["homonyms"])
        return f"{KEY}[p. {self.printed}, s.v. {self.head}{raised}]"

    @property
    def brackets(self) -> list[str]:
        return self.record["etymology"]


# ---------------------------------------------------------------- spellings

def spellings(printed: str, head: str) -> list[str]:
    """The words that one printed alternate stands for.

    ``-ī`` under adhikāri is adhikārī; ``jã̄g(h)e`` is jã̄ghe and jã̄ge; ``arĩgā̆l`` is arĩgāl and arĩgal.
    """
    text = parse.expand_headword(re.sub(f"[{parse.SUPERSCRIPT}°]+$", "", parse.plain(printed)), head)
    out = []
    for word in re.split(r",\s*", text):
        word = complete(head, word.strip())
        words = [word.replace("(", "").replace(")", ""), re.sub(r"\([^()]*\)", "", word)]
        for word in words:
            word = unicodedata.normalize("NFD", word)
            both = [word.replace("\u0304\u0306", "\u0304"), word.replace("\u0304\u0306", "")]
            out += [unicodedata.normalize("NFC", w) for w in both]
    return [w for w in dict.fromkeys(out) if w]


def marks(form: str) -> str:
    return Headwords.LADDER[1][1](form)


FORM_LABELS = {label: kind for kind, labels in {
    "animacy": "animate inanimate", "number": "sg pl plur", "person": "1st 2nd 3rd", "gender": "f fem", "case": "obl dir",
    "tense": "cont pres past fut imperat absol abs pass caus neg part", "other": "emph honor",
}.items() for label in labels.split()}
STYLES = {"old": "archaic", "pop": "colloquial", "l": "learned"}
POSTPOSITIONS = {"mā", "le", "lāi", "ko", "kā", "haru"}


def _carried(before: list[str], labels: list[str]) -> list[str]:
    """The labels that a form shares with the one before: ``pl. dir. {ti}, obl. {tini}`` → tini is plural too."""
    had, new = {FORM_LABELS.get(x) for x in before}, {FORM_LABELS.get(x) for x in labels}
    kinds = {"animacy"}
    if len(new) == 1 and new <= {"number", "case"} <= had:                       # obl. sg. {yasai}, pl. {yinai}
        kinds |= {"number", "case"}
    elif "tense" in had and new <= {"person", "number", "gender"}:                # imperat. 2nd sg. {de}, 3rd sg. {dewas}
        kinds |= {"tense", "person", "number"} if new == {"gender"} else {"tense"}
    return [x for x in before if FORM_LABELS.get(x) in kinds - new]


def inflected(text: str) -> list[tuple[str, str, str]]:
    """The inflected words printed in full, with their labels and style.

    ``obl. {khaniũ}, old {khaniyã̄}`` → (obl, "", khaniũ), (obl, archaic, khaniyã̄). Endings (``obl. -{a}``) and the
    postpositions that a form stands with (``c. {ko}``, ``before {le}``) are left out.
    """
    out, before, labels, style, beside = [], [], [], "", False
    fresh = False                                                  # the last word was a label
    for token in re.findall(r"-?\s?\{[^{}]*\}|[^\W_]+|;", "" if text.startswith("c.") else text):
        word = token.strip().lower()
        if word.endswith("}"):
            printed = [re.sub(r" (?:mā|le|lāi|ko)$", "", form.strip()) for form in token.strip(" -{}").split(", ")]
            if labels and word.startswith("{") and not (beside and set(printed) <= POSTPOSITIONS):
                if fresh:
                    labels = _carried(before, labels) + labels
                out += [(" ".join(labels), style, form) for form in printed]
                beside = False
            fresh = False
        elif word in FORM_LABELS:
            if not fresh:
                before, labels, style, beside = labels, [], "", False
            labels, fresh = [*labels, word], True
        elif word in ("and", "or") and fresh:                      # dir. and obl.
            labels = [*labels, word]
        elif word in STYLES:
            style = STYLES[word]
        elif word in ("with", "before"):
            beside = True
        elif word in ("of", "used", "e", "as", ";"):
            labels, style, fresh = [x for x in labels if FORM_LABELS.get(x) == "animacy"] if word == ";" else [], "", False
    return out


# ---------------------------------------------------------------- the texts of an article

def note(text: str) -> str:
    """A remark on the form in words, with Nepali in italics: ``obl. -{a}`` → oblique <i>-a</i>."""
    text = re.sub(r"(?<![^\s(])-\s?\{", "{-", text)
    text = re.sub(rf",?\s*{parse.QV}(?=\W|$)", "", text)
    text = re.sub(r"(?<=\})\s*id\.$", "", re.sub(r"^f\. id\.$", "feminine the same", text))
    text = parse.spell_out(re.sub(r"\s*=+\s*(?=\S)", " = ", text).strip())
    return parse.to_html(text).strip(" .,;:")


def markdown(text: str) -> str:
    """``{a° garnu} to do`` as Markdown, with Nepali in italics."""
    text = re.sub(r"([\\*_\[\]`])", r"\\\1", re.sub(r"\s+", " ", text)).replace("<", "&lt;")
    text = re.sub(r"(?<![^\s(])-\s?\{", "{-", text)
    text = re.sub(r"\{\s*([^{}]*?)\s*\}", r"*\1*", text).replace(parse.RAISE, "<sup>").replace(parse.LOWER, "</sup>")
    return re.sub(r"\s+([,;:.!?)])", r"\1", text).strip()


OPENING = [
    (r"\?\s*(?=[-*]?\{)", "(?) "), (r"(?:e\. ?g\.|Exx?\.|ex\.)\s*", ""), (r"Pvbs?\.\s*", "proverb: "), (r"Phr\.\s*", "phrase: "), (r"Riddle\b[.:]?\s*", "riddle: "),
    (r"[Ee]mph\.\s*(?=-?\{)", "emphatic "), (r"Intens\.\s*(?=-?\{)", "intensive "), (r"\(usu\.\)\s*", "usually "),
]
POINTER = re.compile(rf"(?:cf\.\s*|see\s*|(?:usu(?:ally|\.) |esp\. |only |and perh\. )?in\s+(?:cmpds?\.\s+)?)?(?P<phrases>(?:-?\s?\{{[^{{}}]*\}}[¹²³⁴⁵]?-?[\s.,;]*(?:or |and )?)+)"
                     rf"(?:{parse.QV}|v\. ?s\. ?v{{1,2}}\.?|qq\. ?v\.)?[\s.]*$")


CLASSES = {"s": "noun", "pron": "pronoun", "adj": "adjective", "adv": "adverb", "postp": "postposition", "vb": "verb", "tr": "transitive",
           "intr": "intransitive", "pl": "plural", "f": "feminine", "l": "learned", "W": "Western", "med": "medicine", "intens": "intensive"}
CLASS = rf"(?:{'|'.join(CLASSES)})\."
CLASS_LABEL = re.compile(rf"(?<!\()\b({CLASS}(?: (?:and )?{CLASS})*) (?=[\w(])(\w?)|\(({CLASS})\)")


def classes(text: str) -> str:
    """The word class of a phrase in words: ``{ansār le} adv. Accordingly`` → {ansār le} (adverb) accordingly."""
    def words(found: re.Match) -> str:
        names = re.sub(r"(\w+)\.", lambda m: CLASSES[m.group(1)], found.group(1) or found.group(3))
        names = names.replace("verb transitive", "transitive").replace("verb intransitive", "intransitive")
        return f"({names})" + (f" {found.group(2).lower()}" if found.group(1) else "")

    text = re.sub(r"(?<=\}) (tr|intens)\.?$", lambda m: f" ({CLASSES[m.group(1)]})", text.strip())
    text = re.sub(r"\badj\. inf(?:\.|initive)", "the adjectival infinitive", text)
    text = re.sub(r"\b(Sk|H)\.", lambda m: {"Sk": "Sanskrit", "H": "Hindi"}[m.group(1)], text)
    return "".join(piece if piece.startswith("{") else CLASS_LABEL.sub(words, piece) for piece in re.split(r"(\{[^{}]*\})", text))


SAME = re.compile(r"([})](?: (?:pl|postp)\.)?)\.?\s*\bid\.?(?=\W|$)")                     # {bhã̄ṛā bartan} pl. id.
TRANSLATED = re.compile(r"^in (?=(?:\*[^*]*\*(?:,? (?:or|and) |, )?)+,?(?: \([a-z]+\))? [A-Za-z])")     # in *tite-pāti* Artemisia


def usage(items: list[str], affix: bool = False) -> tuple[list[str], list[str]]:
    """The phrases of an article as Markdown lines, and the phrases that only point to another article.

    The words that an article on an ``affix`` lists after "in" are its examples and not pointers.
    """
    lines, pointers, listing = [], [], False
    for item in items:
        for part in parse.split_dashes(item) if not re.search(r":\s*—", item) else [item]:
            part = part.strip(" ;,")
            if part.startswith("(") and parse.groups(part, "(", ")") == [(0, len(part.rstrip(" .")))]:
                part = part.rstrip(" .")[1:-1]
            if not part.strip(" ."):
                continue
            pointer = POINTER.match(part) if not (affix and part.startswith(("in ", "e.g."))) else None
            if pointer and listing and lines:                          # "… are distinguished:" and the bare names
                lines[-1] += ("; " if not lines[-1].endswith(":") else " ") + markdown(part).strip(" .;")
                continue
            if pointer:
                names = re.findall(r"-?\s?\{([^{}]*)\}", pointer["phrases"])
                limited = re.match(r"(only|usu)[a-z.]* in\b", part)
                if limited:
                    lines.append(f"{'only' if limited.group(1) == 'only' else 'usually'} in {', '.join(f'*{name}*' for name in names)}")
                else:
                    pointers += names
                continue
            for pattern, words in OPENING:
                part = re.sub(rf"^{pattern}", words, part)
            part = re.sub(rf"\s*{parse.QV}(?=\W|$)", "", part)
            part = parse.spell_out(classes(SAME.sub(r"\1 the same", part)))
            part = re.sub(r"\.$", "", markdown(part)) if not re.search(r"\b(?:etc|A\.D|B\.C)\.$", part) else markdown(part)
            part = TRANSLATED.sub("", part)
            listing = part.endswith(":") or "following varieties are distinguished" in part
            lines.append(part)
    return lines, list(dict.fromkeys(pointers))


def literal(text: str) -> str:
    """``half cut off', i.e. …`` (the opening quotation mark is gone) → lit. ‘half cut off’, i.e. …"""
    quoted, closed, after = text.partition("'") if re.search(r"'(?=\s*(?:[,;?(]|$))", text) else (text, "", "")
    if re.search(r"^[^']*'s\b", text):                                 # like a cow's foot
        quoted, after = text, ""
    if re.search(r"; following|; it follows", quoted):                 # it having been said; following the word concerned
        quoted, sep, rest = quoted.partition("; ")
        after = f"; {rest}"
    return f"lit. ‘{parse.lower_first(quoted.strip())}’{after}"


SEE_ADDENDA = re.compile(r"\s*(?:[;,—]\s*)?\(?(?:(?:[Ss]ee|v|and)\.?\s*)+Add\.\)?(?=[\s.]*$|\s*[—;(])")


def etymology(article: Article) -> str:
    """Turner's bracket as HTML; the addendum follows the comment that the site splits at."""
    def paragraphs(brackets: list[str]) -> str:
        return "".join(f"<p>{parse.to_html(text)}</p>" for text in brackets if text.strip(" ."))

    main = [SEE_ADDENDA.sub("", text) for text in article.brackets] if article.addenda else article.brackets
    out = paragraphs(main)
    for addendum in article.addenda:
        out += "<!--addendum-->" + paragraphs(addendum.brackets) if addendum.brackets else ""
    return out


# ---------------------------------------------------------------- cross-references

class Book:
    """All articles, with their cross-references resolved."""

    def __init__(self, articles: list[Article], editorial: dict[tuple[int, int, str], str]):
        self.by_place = {(a.page, a.number): a for a in articles}
        self.editorial, self.used = editorial, set()
        self.articles = []
        for article in (a for a in articles if a.page < ADDENDA):
            left_out = self.decision(article, "skip")              # a remark on spelling, an empty heading
            article.status = f"left out: {left_out}" if left_out else ""
            if not left_out:
                self.articles.append(article)
        self.heads = Headwords(self.articles)
        for addendum in (a for a in articles if a.page >= ADDENDA):
            self._merge(addendum)
        self.heads = Headwords(self.articles, [(form, a) for a in self.articles for form, _ in self.alternates(a)])
        for article in self.articles:
            article.targets = self._targets(article)
            article.alone = article.kind in ("see", "form") and not article.targets

    def decision(self, article: Article, name: str) -> str | None:
        """A decision in editorial.csv, or None."""
        place = (article.page, article.number, name)
        if place in self.editorial:
            self.used.add(place)
        return self.editorial.get(place)

    def places(self, value: str) -> list[Article]:
        return [self.by_place[tuple(map(int, place.split(".")))] for place in value.split("|") if place != "none"]

    def _merge(self, addendum: Article) -> None:
        fixed = self.decision(addendum, "target")
        number = (addendum.record["homonyms"] or [""])[0]
        found = self.places(fixed) if fixed else self.heads.find(addendum.head, number)[1]
        if len(found) == 1:
            found[0].addenda.append(addendum)
            found[0].record["variants"] += [v | {"source": addendum.source} for v in addendum.record["variants"]]
            addendum.status, addendum.targets = "addendum", found
        else:
            addendum.remarks.append(f"new word in the addenda ({len(found)} headwords fit)")
            self.articles.append(addendum)

    def alternates(self, article: Article) -> list[tuple[str, dict]]:
        """(word, printed variant) for every other spelling the article prints."""
        return [(form, variant) for variant in article.record["variants"]
                for form in spellings(variant["form"], article.head) if form != article.head]

    def lists(self, article: Article, form: str) -> bool:
        return any(marks(form) == marks(other) for other, _ in self.alternates(article))

    def _targets(self, article: Article) -> list[Article]:
        fixed = self.decision(article, "target")
        if fixed:
            return self.places(fixed)
        for references in (article.record["targets"], article.record.get("further", [])):
            out = []
            for form, number in references:
                found = self.heads.find(form, number, but=article)[1]
                if len(found) > 1:
                    found = [a for a in found if self.lists(a, article.head)] or found
                out += [a for a in found if a not in out]
            if out:
                return out
        return []

    def mains(self, article: Article, seen: tuple = ()) -> list[tuple[Article, tuple]]:
        """The articles with rows of their own that ``article`` leads to, with the grammatical forms on the way."""
        if article.kind not in ("see", "form") or article.alone:
            return [(article, ())]
        out = []
        for target in article.targets:
            if target in seen or target is article:
                continue
            for main, forms in self.mains(target, (*seen, article)):
                step = ((article.record["what"], target),) if article.kind == "form" else ()
                if main not in [m for m, _ in out]:
                    out.append((main, step + forms))
        return out

    def word(self, cited: str, meaning: str = "", but: Article | None = None) -> list[Article]:
        """The main articles of a Nepali word cited in a bracket, ``{lag}-²`` or ``{lāgnu}``."""
        form, number = re.match(rf"([^{parse.SUPERSCRIPT}]*)([{parse.SUPERSCRIPT}]?)", cited.split(" ")[0]).groups()
        number = str(parse.SUPERSCRIPT.index(number) + 1) if number else ""
        for spelling in dict.fromkeys((form, form.rstrip("-"), form.strip("-"))):
            found = self.heads.find(spelling, number, but=but)[1]
            mains = list(dict.fromkeys(m for a in found for m, _ in self.mains(a) if m is not but))
            if mains:
                return mains
        return []
