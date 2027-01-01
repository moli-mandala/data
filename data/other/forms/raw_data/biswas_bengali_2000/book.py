"""The parsed articles, and how each of their words is written in roman letters."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterable
from functools import lru_cache

from letters import FINAL_T, Unit, compose, script, units
from parse import Article
from romanise import DECIDED, RECORDED, is_sanskrit, roman, vowels_in

NOT_LETTERS = "[^\u0980-\u09e3\u09f0-\u09ff\u200c\u200d]+"
WORD = re.compile("[\u0980-\u09e3\u09f0-\u09ff\u200c\u200d]+")
# what follows ~ may be a suffix and not the second part of a compound: then the vowel before it is not lost (sābdhānatā)
SUFFIX = re.compile(compose("নীয়|মান$|বান$|বৎ$|ত্ব|তম$|তমা$|তর$|তরা$"))
# the endings of an inflected word in a phrase; those after a consonant sign take the place of its inherent vowel
ENDINGS = {compose(ending): spelling for ending, spelling in {
    "ে": "e", "েই": "ei", "েও": "eo", "ের": "er", "েরই": "eri", "েরও": "ero", "েরা": "erā", "য়": "y", "য়ে": "ye", "য়ের": "yer",
    "র": "r", "রই": "ri", "রও": "ro", "রা": "rā", "কে": "ke", "কেই": "kei", "কেও": "keo", "তে": "te", "তেই": "tei", "তেও": "teo",
    "দের": "der", "দেরকে": "derke", "দিগকে": "digke", "দিগের": "diger", "ই": "i", "ও": "o",
    "টা": "ṭā", "টাই": "ṭāi", "টাকে": "ṭāke", "টার": "ṭār", "টায়": "ṭāy", "টাতে": "ṭāte", "টি": "ṭi", "টির": "ṭir", "টিকে": "ṭike",
    "টিতে": "ṭite", "টুকু": "ṭuku", "খানা": "khānā", "খানি": "khāni", "গুলি": "guli", "গুলির": "gulir", "গুলিকে": "gulike",
    "গুলো": "gulo", "গুলোর": "gulor", "গুলোকে": "guloke",
}.items()}
AFTER_VOWELS = {compose(ending) for ending in ("য়", "য়ে", "য়ের", "র", "রই", "রও")}
SOUNDS_ALIKE = str.maketrans({"ী": "ি", "ূ": "ু", "ঈ": "ই", "ঊ": "উ", "ণ": "ন", "ষ": "স", "শ": "স", "্": None, "ঁ": None, "ঙ": "ং"})


# the words of a phrase; a few are spelled by hand, some of them together with the words beside them
LETTER = "[\u0980-\u09e3]"
IN_PHRASES = re.compile("|".join(
    [f"(?<!{LETTER}){re.escape(group)}(?!{LETTER})" for group in sorted(DECIDED["phrase"], key=len, reverse=True)] + [WORD.pattern]))


def installed(text: str) -> str:
    """The code points of the installed files (NFC)."""
    return unicodedata.normalize("NFC", text)


def key(text: str) -> str:
    """A spelling without hyphens, blanks and quotation marks. The book writes ন্ড and ণ্ড in the same words."""
    return re.sub("ণ্(?=[টঠডঢ])", "ন্", compose(re.sub(r"[-\s’'‘?!.,\u200c\u200d]", "", text)))


def loose_key(text: str) -> str:
    """The same without the letters that sound alike, for a reference that is spelled otherwise than its article."""
    return key(text).translate(SOUNDS_ALIKE)


def is_suffix(text: str) -> bool:
    return len(units(text)) < 2 or bool(SUFFIX.match(text))


def follows(stem: str, ending: str) -> bool:
    """Whether a word can have the ending: *-r* and *-y* stand after vowels only."""
    parts = units(stem)
    if len(parts) < 2:
        return False
    return parts[-1].vowel in {"r": "ā i ī u ū e o r̥", "y": "ā e o"}[ENDINGS[ending][0]].split() if ending in AFTER_VOWELS else True


def inflect(word: str, ending: str) -> str:
    """The roman spelling of a word with an ending. A vowel takes the place of the last *a*: *mr̥ta*, *mr̥te*."""
    return (word.removesuffix("a") if ending[0] == "ে" else word) + ENDINGS[ending]


def as_key(parts: Iterable[Unit]) -> str:
    return "|".join(script(parts))


class Book:
    def __init__(self, articles: list[Article]):
        self.articles = articles
        self.headwords = set()                                 # those of one word, for the parts of compounds
        for article in articles:
            for form in article.items[0].forms:
                if WORD.fullmatch(form.text) and len(parts := units(form.text)) >= 2:
                    self.headwords.add(as_key(parts))
        self.divided: dict[str, tuple[int, ...]] = {}          # a compound is divided where its article divides it, also in phrases
        self.known: dict[str, str] = {}                        # words that are spelled in one way wherever they are headwords
        self.like: dict[str, tuple[str, tuple[int, ...]]] = {}  # an inflected form → the word whose form it is, with its cuts
        self.spelled: dict[tuple, str] = {}
        self.vowels: dict[str, dict[int, str]] = {}
        self.phrases: dict[str, str] = {}
        self.cuts = lru_cache(None)(self.find_cuts)
        divided = {}
        for article in articles:
            for item in article.items[1:]:
                for form in item.forms:
                    if form.text.startswith("~"):
                        word, cuts = self.divide(article, form.text)
                        if WORD.fullmatch(word):
                            divided.setdefault(word, cuts)
        self.divided = divided
        self.cuts.cache_clear()

    # ------------------------------------------------------------ Bengali

    @staticmethod
    def full(article: Article, text: str) -> str:
        """A word of the article with the headword in place of ~."""
        return " ".join(text.replace("~", article.items[0].forms[0].text).split())

    def is_headword(self, word: str) -> bool:
        return as_key(units(word)) in self.headwords

    def find_cuts(self, word: str) -> tuple[int, ...]:
        """The last units of the parts of a compound: where two headwords meet."""
        if word in self.divided:
            return self.divided[word]
        parts = units(word)
        return tuple(i for i in range(1, len(parts) - 2) if as_key(parts[:i + 1]) in self.headwords
                     and as_key(parts[i + 1:]) in self.headwords and not is_suffix("".join(script(parts[i + 1:]))))

    def divide(self, article: Article, text: str) -> tuple[str, tuple[int, ...]]:
        """The full word for a headword or a word with ~, and its cuts."""
        head, full = article.items[0].forms[0].text, self.full(article, text)
        if not WORD.fullmatch(full):
            return full, ()
        rest = text[1:]
        if not text.startswith("~") or not WORD.fullmatch(head) or not rest or re.match("[\u09be-\u09cd\u0981-\u0983]", rest):
            return full, self.cuts(full)
        if is_suffix(rest):
            return full, self.cuts(full) or self.cuts(head)
        n = len(units(head))
        cuts = {*self.cuts(head), n - 1}
        if len(units(rest)) > 3:
            cuts |= {n + cut for cut in self.cuts(rest)}
        return full, tuple(sorted(cuts))

    # ------------------------------------------------------------ roman letters

    def word(self, word: str, adjective: bool | None = None, cuts: Collection[int] | None = None, pronounced: str = "") -> str:
        cuts = tuple(self.cuts(word) if cuts is None else cuts)
        found = (word, adjective, cuts, pronounced)
        if found not in self.spelled:
            self.spelled[found] = roman(word, adjective, cuts, pronounced, self.is_headword, self.like.get(word), alone=self.alone)
        return self.spelled[found]

    def alone(self, part: str) -> dict[int, str]:
        """The vowels of a part of a compound where it is a word of the dictionary."""
        if part not in self.vowels:
            self.vowels[part] = vowels_in(part, self.known[part]) if part in self.known else {}
        return self.vowels[part]

    def in_phrase(self, word: str) -> str:
        """A word of a phrase. An inflected form is spelled like its word: *hr̥day*, *hr̥daye*; *baṛa*, *baṛaṭā*."""
        if word in self.known or word in self.like or word in DECIDED["roman"]:
            return self.known.get(word) or self.word(word)
        divisions = [(stem, ending) for n in range(1, min(len(word), 7)) if (ending := word[-n:]) in ENDINGS and follows(stem := word[:-n], ending)]
        for stem, ending in divisions:                         # the longest word of the dictionary: kulaṭā-r, not kul-ṭār
            if spelled := self.known.get(stem) or RECORDED.get(stem) or stem[-1] == "ত" and self.known.get(stem[:-1] + FINAL_T):
                return inflect(spelled, ending)
        for stem, ending in divisions[::-1]:
            if not is_sanskrit(word) and ENDINGS[ending] != "rā" and (spelled := self.compound(stem)):
                return inflect(spelled, ending)
        return self.compound(word) or self.word(word)

    def compound(self, word: str) -> str:
        """The spelling of a word that is not in the dictionary, but two words of it written together; "" if it is not."""
        parts = units(word)
        for i in range(len(parts) - 3, 0, -1):
            first, second = "".join(script(parts[:i + 1])), "".join(script(parts[i + 1:]))
            if first in self.known and second in self.known and not is_suffix(second):
                return self.word(word, cuts=self.cuts(word) or (i,))
        return ""

    def text(self, text: str) -> str:
        """A phrase."""
        if text not in self.phrases:
            plain = text.replace("।", ".").replace("‘", "'").replace("’", "'")
            self.phrases[text] = " ".join(IN_PHRASES.sub(lambda m: DECIDED["phrase"].get(m[0]) or self.in_phrase(m[0]), plain).split())
        return self.phrases[text]

    def form(self, article: Article, text: str, adjective: bool | None = None, pronounced: str = "") -> str:
        """A headword or another word of an article. In a word with hyphens or blanks the last part carries the word class."""
        full, cuts = self.divide(article, text)
        if WORD.fullmatch(full):
            return self.word(full, adjective, cuts, pronounced)
        pieces = re.split(f"({NOT_LETTERS})", full)
        last = max((i for i, piece in enumerate(pieces) if WORD.fullmatch(piece)), default=0)
        for i, piece in enumerate(pieces):
            if WORD.fullmatch(piece):
                own = self.word(piece, adjective) if adjective is not None and i == last else ""
                pieces[i] = own or self.known.get(piece) or self.word(piece)
        return "".join(pieces).strip()

    def spell_alike(self, pairs: Iterable[tuple[Article, str, Article, str]]) -> None:
        """Spell inflected forms like the words that they belong to: (article, form, article of the word, word)."""
        for article, form, other, word in pairs:
            form = self.full(article, form)
            full, cuts = self.divide(other, word)
            if form != full and WORD.fullmatch(form) and WORD.fullmatch(full):
                self.like.setdefault(form, (full, cuts))
        self.spelled.clear()
        self.phrases.clear()

    def learn(self, spellings: dict[str, set[str]]) -> bool:
        """Use the spelling of the headwords and sub-headwords in compounds and phrases too. Returns whether it is new."""
        known = {word: next(iter(found)) for word, found in spellings.items() if len(found) == 1}
        if known == self.known:
            return False
        self.known = known
        self.vowels.clear()
        self.spelled.clear()
        self.phrases.clear()
        return True
