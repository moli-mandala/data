"""Turn the parsed articles into rows for Jambu, the texts of the articles and what the audit says of each.

    a headword                                   one row with all its numbered meanings
    a further spelling of the headword           a variant row of it, unless Jambu spells both alike
    a word in bold inside the article            a row that is derived from the headword
    a feminine form without a meaning            a variant row, with the tag f, of the noun or adjective before it
    "X" চোৱাঁ, see X, and nothing else            a variant row of X if it is X in another spelling, else a row with X's meaning
    a phrase in bold                             only in the text of the article
    a name of a letter                           no row

The meaning is the book's English. Where the book has only Assamese, ``translations.csv`` has an English translation
made for Jambu, and the row says so.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache

import origin
import parse
import text
from link import Link, Linker
from match import shares
from script import roman, single
from similar import alike

KEY = "candrakanta1987"
FORM_FIELDS = ("Language_ID Parameter_ID Form Gloss Native Phonemic Notes Source Cognateset Etymology Entry_Key "
               "Variant_Of_Key Borrowed_From_Key Derivation_Parent_Keys Tags").split()
TEXT_FIELDS = "Form_ID Entry_Key Position Kind Format Content Source".split()
TAGS = {"agent": "noun"}                                 # "one who does it"
WORD_CLASSES = {"noun", "verb", "adj", "adv", "pron", "indecl"}
FIELDS = {
    "বুৰঞ্জী": "in the chronicles (<i>burañjī</i>)", "ভকতীয়া মাত": "in the speech of Vaiṣṇava devotees", "পুথি": "in manuscripts",
    "ব্যাকৰণ": "grammatical term", "জ্যামিতি": "geometrical term", "জ্যোতিষ": "term of astronomy and astrology",
    "গণিত": "mathematical term", "অঙ্কশাস্ত্ৰ": "mathematical term", "পাটীগণিত": "mathematical term", "ভূগোল": "geographical term",
    "আয়ুৰ্ব্বেদ": "medical term", "সঙ্গীত": "musical term", "মুদ্ৰা": "a coin",
}
PAIRS = ("spelling", "synonym")                          # in editorial.csv: what a further word at the head of an article is
LETTER = re.compile("আখৰ|আকৰ|আথৰ|অক্ষৰ|খব")
QUANTITIES = {"কত", "যত", "তত", "এত", "ইমান"}
UNDECIDED = "DSAL's text does not show whether the book has ব (<i>b</i>) or ৱ (<i>w</i>) in this word"
TRANSLATED = "English translated from the Assamese definition by Claude Opus 5.6"
ADAPTED = "English adapted by Claude Opus 5.6 from that of the {}"
OTHER = {"feminine": "masculine", "masculine": "feminine"}


def letters(native: str) -> str:
    """A word as the text types it, where ৱ and ব are one letter; hyphens and blanks do not count."""
    return re.sub("[\\s-]", "", single(native)).replace("ৱ", "ব")


ALIKE = [tuple(single(pair).split()) for pair in "ঈ ই|ঊ উ|ী ি|ূ ু|ড় ৰ|ঢ় ৰ|ণ ন|ষ শ|স শ|ছ চ|ৎ ত্|ঙ্গ ঙ".split("|")]


def loose(native: str) -> str:
    """A word without what the book writes now one way, now another: the length of i and u, ঁ, the last virama, the letters of ALIKE."""
    text = letters(native).replace("ঁ", "")
    for one, other in ALIKE:
        text = text.replace(one, other)
    return re.sub("(.)্\\1", r"\1", text).replace("্", "")


FEMININE = [tuple(pair.split(">")) for pair in        # in the letters of ``loose``: ডাঁৰোঁতা ডাঁৰঁতী, নিওঁতা নিয়ঁতী, নেতা নেত্ৰী
            ">|াওতা>াতি|াওতা>তি|িওতা>িয়তি|োতা>তি|ওতা>বতি|ওতা>তি|া>ি|া>ানি|িয়া>ি|>ি|>া|>নি|>ানি|ি>িনি|ি>িয়নি|ক>িকা|তা>তৰি|বনত>বতি|বান>বতি|মনত>মতি|মান>মতি".split("|")]
FEMININE = [(single(end), single(new)) for end, new in FEMININE]


def feminine_of(native: str, base: str) -> bool:
    """Whether a word is the feminine of another by its ending."""
    word, other = loose(native), loose(base)
    return any(other.endswith(end) and other[: len(other) - len(end)] + new == word for end, new in FEMININE)


CAPITALS = re.compile("(?:^|(?<=; ))(?:To|An?|The|" + "|".join(
    "Act Contingency Continuing Death Dropsical Each Fossil Godless Greatness Jasmine Not Onion Palace Physical Pleased Second Semen Separate Sick Side "
    "Similar Son State Still Taro Very Western Zodiac".split()) + ")(?=[ ;,]|$)")


def tidy(english: str) -> str:
    """An English definition without italics and without a capital at the beginning, unless it is a name's."""
    english = re.sub(r"\s+", " ", re.sub(r"</?i>", "", english)).strip(" ;,.:")
    return CAPITALS.sub(lambda word: word.group(0).lower(), english)


@dataclass
class Meaning:
    text: str
    ours: bool = False                                   # translated for Jambu
    unsure: bool = False
    sense: parse.Sense | None = None                     # where the article has it, unless it is that of the whole article


def joined(meanings: list[Meaning]) -> str:
    """The meanings in one line, without what a later one only repeats: "high; raised up" and "high; improved"."""
    return "; ".join(dict.fromkeys(part for m in meanings for part in re.split(r"; (?![^(]*\))", m.text) if part))


def translated(meanings: list[Meaning]) -> list[str]:
    """The note that says which part of the English is a translation made for Jambu."""
    ours, doubt = [m for m in meanings if m.ours and m.text], ", who is not sure of it"
    if len(ours) == len([m for m in meanings if m.text]):
        return [TRANSLATED + (doubt if any(m.unsure for m in ours) else "")] if ours else []
    return ["; ".join(f"‘{m.text}’ translated from the Assamese definition by Claude Opus 5.6" + (doubt if m.unsure else "") for m in ours)]


@dataclass(eq=False)
class Unit:
    """A headword, or a word in bold inside an article."""

    article: text.Article
    part: parse.Part
    number: int                                          # 0 for the headword, then the words in bold in their order
    heads: list[str]                                     # as the book prints them
    main: Unit | None = None
    kind: str = ""                                       # word, letter, phrase, feminine, reference, spelling, same word, …
    meanings: list[Meaning] = field(default_factory=list)
    target: Unit | None = None                           # the word that "see" names, or the row that this one is merged with
    link: Link | None = None
    key: str = ""                                        # of its row
    form: str = ""
    keys: list[str] = field(default_factory=list)        # of all its rows
    parents: list[Unit] = field(default_factory=list)    # further words from which it is derived
    remarks: list[str] = field(default_factory=list)
    classes: list[str] | None = None                     # decided by hand
    language: str | None = None                          # decided by hand: "OA" for the forms of an old word that have no label
    doubt: str = ""                                      # why the spelling of the word or its origin is uncertain
    both: bool = False                                   # the article names the same word as the feminine

    @property
    def native(self) -> str:
        return self.heads[0]

    @property
    def place(self) -> tuple[str, str, str]:
        a = self.article
        return str(a.page), f"{a.number}{a.part}", self.native if self.number else ""

    @property
    def senses(self) -> list[parse.Sense]:
        """The numbered meanings that say something."""
        return [s for s in self.part.senses if s.definition or s.english or s.see]

    @property
    def tags(self) -> list[str]:
        """The word classes that the article names, or those of editorial.csv."""
        return list(dict.fromkeys(TAGS.get(tag, tag) for s in self.part.senses for tag in s.tags)) if self.classes is None else self.classes

    @property
    def brackets(self) -> list[str]:
        return next((s.origin for s in self.part.senses if s.origin), [])

    @property
    def gloss(self) -> str:
        return joined(self.meanings)

    @property
    def old(self) -> bool:
        """Marked (পু. অ.), Old Assamese, as a whole. The label of a headword says nothing of the words in bold, which have labels of their own."""
        return any(s.old for s in self.part.senses[:1]) if self.language is None else self.language == "OA"


class Rows:
    def __init__(self, articles: list[text.Article], linker: Linker, tables: dict[str, list[dict[str, str]]]):
        self.linker, self.articles = linker, articles
        self.translations = {(r["page"], r["entry"], r["word"], r["sense"], r["assamese"]): r for r in tables["translations"]}
        self.editorial = {(r["page"], r["entry"], r["word"], r["field"]): r["value"] for r in tables["editorial"] if r["field"] not in PAIRS}
        self.pairs = {(r["page"], r["entry"], r["word"], r["value"]): r["field"] == "spelling" for r in tables["editorial"] if r["field"] in PAIRS}
        self.bracket_glosses = {r["assamese"]: r["english"] for r in tables["origin-glosses"]}
        self.used: set = set()
        self.units: list[Unit] = []
        self.of: dict[str, list[Unit]] = defaultdict(list)           # key of an article → its words
        self.heads: dict[str, list[Unit]] = defaultdict(list)        # letters → headwords
        self.words: dict[str, list[Unit]] = defaultdict(list)        # letters → words in bold
        self.forms: list[dict[str, str]] = []
        self.texts: list[dict[str, str]] = []

    # ------------------------------------------------------------------ helpers

    def decision(self, unit: Unit, name: str, spelling: str = "") -> str | None:
        """What editorial.csv says of a word, or of one of its further spellings."""
        key = (*unit.place[:2], spelling or unit.place[2], name)
        if key in self.editorial:
            self.used.add(("editorial", key))
        return self.editorial.get(key)

    @lru_cache(maxsize=None)
    def spoken(self, form: str) -> str:
        """A transliteration in Jambu's spelling, without hyphens and blanks."""
        return re.sub("[\\s-]", "", self.linker.convert(form))

    def roman(self, unit: Unit, native: str) -> str:
        tags = unit.tags or (unit.main.tags if unit.main and unit.number else [])
        return roman(native, "adj" in tags, "num" in tags or native in QUANTITIES)

    def find(self, word: str, but: Unit, meaning: str = "") -> Unit | None:
        """The article, or else the word in bold, that a passage names; homonyms are told apart by ``meaning``, or by the key of the article."""
        if word in self.of:
            return self.of[word][0]
        for index, key in ((self.heads, letters), (self.words, letters), (self.heads, loose), (self.words, loose)):
            found = list(dict.fromkeys(u for u in index.get(key(word), []) if u is not but and u.kind != "letter"))
            if len(found) > 1:
                found = [u for u in found if key(u.native) == key(word)] or found
            if len(found) > 1 and meaning:
                found = [u for u in found if shares(meaning, u.gloss)] or found
            if len(found) > 1:
                found = [u for u in found if u.kind != "reference"] or found
            if found:
                return found[0] if len(found) == 1 or not meaning else None
        return None

    def _check(self, table: str) -> None:
        """Every row of a table must have found its place in the text."""
        left = [key for key in getattr(self, table) if (table, key) not in self.used]
        if left:
            raise ValueError(f"{table}.csv: {len(left)} rows fit nothing, such as {left[:5]}")

    # ------------------------------------------------------------------ the words of the articles

    def build(self) -> None:
        for article in self.articles:
            self._read(article)
        self._check("translations")
        for unit in self.units:
            self._sort(unit)
        for unit in self.units:
            if unit.kind == "reference":
                self._refer(unit, ())
            elif unit.kind in ("feminine", "masculine"):
                self._pair(unit)
        self._merge()
        for unit in self.units:
            if unit.kind in ("word", "reference"):
                self._link(unit)
        for unit in self.units:
            self._rows(unit)
        self._derive()
        for article in self.articles:
            self._text(article)
        self._check("editorial")
        self._check("pairs")

    def _read(self, article: text.Article) -> None:
        parts = parse.article(article.body, article.heads[0])
        units = [Unit(article, parts[0], 0, article.heads)]
        for number, part in enumerate(parts[1:], 1):
            units.append(Unit(article, part, number, [text.printed(head) for head in part.heads], units[0]))
        for unit in units[1:]:
            if back := self.decision(unit, "back"):      # "শূন্যতা … 2। আকাশ": the numbers go on with the headword
                parse.give_back(parts, unit.number, int(back))
            if numbers := self.decision(unit, "takes"):  # "অভিমানী … 4। গপাল মানুহ": the headword's numbers, but this word's meaning
                parse.take(parts, unit.number, [int(n) for n in numbers.split()])
        for unit in units:
            self._mean(unit)
        for unit in units:
            same = next((u for u in self.of[article.key] if letters(u.native) == letters(unit.native) and not (u.number and " " in u.native)), None)
            if same and " " not in unit.native:
                self._once_more(same, unit)
                if not unit.heads:
                    continue
            self.of[article.key].append(unit)
            self.units.append(unit)
            for head in unit.heads:
                for key in {letters(head), loose(head)}:
                    (self.words if unit.number else self.heads)[key].append(unit)

    @staticmethod
    def _once_more(same: Unit, unit: Unit) -> None:
        """A word that stands in bold twice gets the meanings of both places. Only what is new stays with ``unit``: বি. **ডেও-পৰা; ডেওপাৰণি** after বিণ. **ডেও-পৰা**."""
        senses, sex = unit.part.senses, {"f", "m"} - set(same.tags)
        without = frozenset(map(letters, same.heads)) - frozenset(map(letters, unit.heads))        # চেতন, চেতনা … বিণ. চেতন: 'alive' is not said of চেতনা
        added = [replace(s, without=without, tags=[t for t in s.tags if TAGS.get(t, t) not in sex]) for s in senses]
        same.both = same.both or bool(sex & set(unit.tags))
        same.part = replace(same.part, senses=same.part.senses + added)
        for meaning in unit.meanings:
            if meaning.text not in [m.text for m in same.meanings]:
                same.meanings.append(replace(meaning, sense=next((a for a, s in zip(added, senses) if s is meaning.sense), added[0])))
        same.remarks.append(f"{unit.native} stands in bold twice")
        known = set(map(letters, same.heads))
        unit.heads = [head for head in unit.heads if " " not in head and letters(head) not in known]

    def _mean(self, unit: Unit) -> None:
        """Collect the meanings: the book's English, else our translation."""
        bracket = self.decision(unit, "origin")          # the bracket is a remark, or is put so that origin.py can read it
        for sense in unit.part.senses if bracket is not None else ():
            sense.origin = [bracket] if bracket and sense is unit.part.senses[0] else []
        classes, fixed, translated = (self.decision(unit, name) for name in ("tags", "gloss", "translation"))
        if classes is not None:
            unit.classes = classes.split()
        unit.language = self.decision(unit, "language")
        unit.doubt = self.decision(unit, "uncertain") or ("" if unit.number or "not certain" not in unit.article.evidence else UNDECIDED)
        if translated:
            unit.meanings = [Meaning(translated, True)]
        elif fixed:
            unit.meanings = [Meaning(fixed)]
        for number, sense in enumerate(unit.senses, 1):
            ours = self._ours(unit, str(number), text.printed(sense.definition))
            if translated or fixed is not None:
                continue
            if sense.english:
                unit.meanings.append(Meaning("; ".join(dict.fromkeys(filter(None, map(tidy, sense.english)))), sense=sense))
            elif ours:
                unit.meanings.append(Meaning(ours["english"], True, bool(ours["doubt"]), sense))
        whole = self._ours(unit, "", " / ".join(text.printed(s.definition) for s in unit.senses if s.definition and not s.english))
        if whole and fixed is None and not translated:
            unit.meanings.append(Meaning(whole["english"], True, bool(whole["doubt"])))

    def _ours(self, unit: Unit, sense: str, assamese: str) -> dict[str, str] | None:
        """Our translation of one numbered meaning, or of the whole article (``sense`` is empty); it must still fit the text."""
        key = (*unit.place, sense, assamese)
        if key in self.translations:
            self.used.add(("translations", key))
        return self.translations.get(key)

    def _sort(self, unit: Unit) -> None:
        """Decide what kind of thing the word is."""
        if unit.kind:
            return
        first = next(iter(unit.senses), None)
        letter = not unit.number and re.fullmatch("[অ-হৰৱড়ঢ়য়ৎংঃঁ]", unit.native) and first and LETTER.search(first.definition)
        if letter and unit.senses[1:] and self.decision(unit, "gloss") is None:      # খ, the letter and 'sky': only the letter goes
            unit.part = parse.Part(unit.part.heads, [s for s in unit.part.senses if s is not first])
            unit.meanings = [m for m in unit.meanings if m.sense is not first]
            unit.remarks.append("the first meaning, the name of the letter, is left out")
            letter = False
        if letter and not self.decision(unit, "gloss"):
            unit.kind = "letter"
        elif unit.number and " " in unit.native:
            unit.kind = "phrase"
        elif unit.number and {"f", "m"} & set(unit.tags) and not unit.senses:
            unit.kind = "feminine" if "f" in unit.tags else "masculine"
        elif not unit.meanings and any(s.see for s in unit.senses):
            unit.kind = "reference"
        else:
            unit.kind = "word"

    def named(self, unit: Unit) -> list[str]:
        """The words that "see" names, or that of editorial.csv."""
        decided = self.decision(unit, "see")
        return [name for s in unit.senses for name in s.see] if decided is None else decided.split("|") if decided else []

    def _refer(self, unit: Unit, seen: tuple) -> None:
        """Find the word that "see" names and take over its meaning."""
        if unit.target or unit in seen:
            return
        for name in self.named(unit):
            target = self.find(name, unit)
            if target and target.kind == "reference":
                self._refer(target, (*seen, unit))
            if target and target is not unit and target.target is not unit:
                unit.target = target
                unit.meanings = [Meaning(m.text, m.ours, m.unsure) for m in self._meant(unit, target)]
                return

    @staticmethod
    def _meant(unit: Unit, target: Unit) -> list[Meaning]:
        """Which meanings of the word a cross-reference takes over: those that it names by number, else those of its own word class."""
        numbers, classes, now, found = {n for s in unit.senses for n in s.which}, WORD_CLASSES & set(unit.tags), set(), []
        for sense in target.part.senses:
            if sense.without is not None:                                                      # মোহনী-মন্ত্ৰ, see মোহনী: not the beautiful woman
                continue
            now = WORD_CLASSES & {TAGS.get(tag, tag) for tag in sense.tags} or now             # a label holds until the next one
            if sense.number in numbers if numbers else classes & now:
                found += [m for m in target.meanings if m.sense is sense]
        return found or target.meanings

    def _pair(self, unit: Unit) -> None:
        """Find the word whose feminine (or masculine) this is: the last one before it with the fitting form, else simply the last one."""
        before = [u for u in self.of[unit.article.key] if u.number < unit.number and u.kind not in ("phrase", "feminine", "masculine", "letter")]
        decided = self.decision(unit, "of")
        fitting = [u for u in before if (u.native == decided if decided else any(feminine_of(unit.native, h) or feminine_of(h, unit.native) for h in u.heads))]
        unit.target = (fitting or before)[-1]

    def _merge(self) -> None:
        """A word in bold that has its own article, or that stands under two headwords, gets one row."""
        for unit in self.units:
            if not unit.number or unit.kind not in ("word", "feminine", "masculine", "reference"):
                continue
            decided, meaning = self.decision(unit, "article"), unit.gloss or (unit.target or unit.main).gloss           # "beautiful (f.)" and a fish are two words
            own = [u for u in self.heads.get(letters(unit.native), []) if u is not unit.main and u.kind != "letter"]
            own = [u for u in own if u.kind != "reference" or not unit.meanings] if decided != "other" else []
            fitting = [u for u in own if not u.gloss or shares(meaning, u.gloss)] or (own if decided == "same" else [])
            if fitting:
                unit.target, unit.kind = fitting[0], "own article"
                continue
            twin = next((u for u in self.words[letters(unit.native)] if u is not unit and u.kind == "word" and u.article is not unit.article
                         and u.meanings and (shares(meaning, u.gloss) or decided == "same")), None)
            if twin and decided != "other" and unit.kind == "word" and not unit.brackets:
                unit.target, unit.kind = twin, "under another headword too"
                twin.parents.append(unit.main)

    # ------------------------------------------------------------------ links

    def _link(self, unit: Unit) -> None:
        decided = self.decision(unit, "link") or ""
        forms = list(dict.fromkeys(self.roman(unit, head) for head in unit.heads))
        other = self.decision(unit, "article") == "other"
        if unit.kind == "reference" and unit.target and not other and any(alike(forms[0], self.roman(unit.target, h)) for h in unit.target.heads):
            unit.kind = "spelling"
            return
        tags = unit.tags if unit.tags or not unit.gloss.startswith("to ") else ["verb", "noun"]        # গণ্ 'to count' has no label
        unit.link = self.linker.link(forms, unit.native, tags, unit.gloss, unit.brackets, decided)

    # ------------------------------------------------------------------ rows

    def _rows(self, unit: Unit) -> None:
        if unit.kind in ("letter", "phrase", "own article", "under another headword too"):
            return
        article = unit.article
        base = f"{KEY}:p{article.page}:e{article.number}{article.part}"
        unit.form = self.roman(unit, unit.native)
        kinds = {"feminine": "inflection", "masculine": "inflection"}
        unit.key = f"{base}:{kinds.get(unit.kind, 'sub')}:{unit.number}" if unit.number else base
        tags, notes, values, gloss = list(unit.tags), self._notes(unit), {}, unit.gloss
        if unit.kind in OTHER:
            meanings, classes = self._model(unit)
            tags = classes + tags
            notes = [f"{unit.kind} of <i>{self.roman(unit.target, unit.target.native)}</i>", *notes]
            notes += [ADAPTED.format(OTHER[unit.kind])] if gloss else translated(meanings)
            gloss = gloss or joined(meanings)
        elif unit.kind == "spelling":
            tags = [*(tags or unit.target.tags), "alternate"]
        if not tags and unit.kind == "reference" and unit.target:
            tags = list(unit.target.tags)
        if " " in unit.native:
            tags.append("multiword-expression")
        if any("পদ্যত" in s.fields for s in unit.part.senses):
            tags.append("poetic")
        if unit.doubt:
            tags.append("uncertain")
        link = unit.link
        if link:
            tags += link.tags
            if link.parent and not link.sidecar:
                values["Borrowed_From_Key" if link.kind == "borrowed" else "Parameter_ID"] = (
                    f"id:{link.parent}" if link.kind == "borrowed" else link.parent)
        self._add(unit, unit.key, unit.form, unit.native, gloss, tags, notes, Etymology=self._etymology(unit), **values)
        self._alternates(unit, gloss, tags, notes if unit.kind in OTHER else translated(unit.meanings))

    @staticmethod
    def _model(unit: Unit) -> tuple[list[Meaning], list[str]]:
        """What a feminine takes over from its masculine: the meanings and word classes, or those before it if the article goes on with others."""
        word = unit.target
        senses = word.part.senses[: unit.part.after or None] if not word.number else word.part.senses
        meanings = [m for m in word.meanings if m.sense is None or any(m.sense is s for s in senses)] or (word.target.meanings if word.target else [])
        classes = word.tags if word.classes is not None else [TAGS.get(tag, tag) for s in senses for tag in s.tags]
        return meanings, [tag for tag in classes if tag not in ("verb", "tr", "intr", "f", "m")]

    def _alternates(self, unit: Unit, gloss: str, tags: list[str], notes: list[str]) -> None:
        """The further spellings of the word; one that is no spelling of it is a word of its own with the same meaning."""
        shown = {self.spoken(unit.form)}
        for number, head in enumerate(unit.heads[1:], 1):
            form = self.roman(unit, head)
            if self.spoken(form) in shown or (unit.number and " " in head):
                continue
            shown.add(self.spoken(form))
            elsewhere = [u for u in self.heads.get(letters(head), []) if u is not unit and letters(u.native) == letters(head)
                         and (u.kind == "spelling" and u.target is unit or shares(u.gloss, unit.gloss))]
            if elsewhere:
                unit.remarks.append(f"{head} has its own article")
                continue
            plain = [t for t in tags if t not in ("loanword", "alternate") and not t.startswith("loan:")]
            here, meaning, remarks = unit.meanings, gloss, notes
            if away := [s for s in unit.part.senses if letters(head) in (s.without or ())]:
                here = [m for m in unit.meanings if not any(m.sense is s for s in away)]
                meaning, remarks = joined(here), translated(here)
                gone = {TAGS.get(t, t) for s in away for t in s.tags} - {TAGS.get(t, t) for s in unit.part.senses if not any(s is a for a in away) for t in s.tags}
                plain = [t for t in plain if t not in gone]
            decided = self.decision(unit, "language", head)               # আৰু, আৰো (পু. অ.): only the second is old
            language = {"Language_ID": decided} if decided else {}
            pair = (*unit.place, head)
            if pair in self.pairs:
                self.used.add(("pairs", pair))
            if self.pairs.get(pair, alike(form, unit.form)):
                self._add(unit, f"{unit.key}:variant:{number}", form, head, meaning, [*plain, "alternate"], translated(here), Variant_Of_Key=unit.key,
                          **language)
            elif unit.kind in OTHER:                                     # a second feminine: সুখদায়িনী, সুখদায়িকা
                self._add(unit, f"{unit.key}:synonym:{number}", form, head, meaning, plain, remarks, **language)
            else:
                longer = re.split("[ -]", form)[0] == unit.form          # মোৱা, মোৱা-মাছ
                self._add(unit, f"{unit.key}:synonym:{number}", form, head, meaning, plain, [f"beside <i>{unit.form}</i>", *remarks],
                          Derivation_Parent_Keys=unit.key if longer else "", **language)

    def _add(self, unit: Unit, key: str, form: str, native: str, gloss: str, tags: list[str], notes: list[str], **values) -> dict:
        article = unit.article
        head = article.heads[0]
        row = dict.fromkeys(FORM_FIELDS, "") | {
            "Language_ID": "OA" if unit.old else "A", "Form": form, "Gloss": gloss, "Native": native, "Notes": "; ".join(dict.fromkeys(filter(None, notes))),
            "Source": f"{KEY}[p. {article.page}, s.v. {head}]", "Entry_Key": key, "Tags": " ".join(dict.fromkeys(tags))}
        row |= values
        self.forms.append(row)
        unit.keys.append(key)
        return row

    def _notes(self, unit: Unit) -> list[str]:
        notes = list(filter(None, [self.decision(unit, "notes"), unit.doubt]))
        notes += translated(unit.meanings) + (["also the feminine form"] if unit.both else [])
        senses = unit.part.senses
        if not unit.old:
            notes += [f"Old Assamese in the meaning ‘{m}’" for s in senses[1:] if s.old
                      for m in [next((m.text for m in unit.meanings if m.sense is s), "")] if m]
        notes += [FIELDS[name] for s in senses for name in s.fields if name in FIELDS]
        if unit.kind == "spelling":
            notes = [n for n in notes if n in FIELDS.values()] + translated(unit.meanings)
        else:
            targets = [self.find(name, unit) for name in self.named(unit)]
            notes += [f"see <i>{self.roman(t, t.native)}</i>" for t in targets if t]
        if unit.link:
            notes += unit.link.notes
        return notes

    def _etymology(self, unit: Unit) -> str:
        out = []
        for sense in unit.part.senses:
            for bracket in sense.origin:
                shown = origin.english(bracket, self.linker.sanskrit, self.bracket_glosses)
                if shown and shown not in out:
                    out.append(shown)
        return f"<p>{'; '.join(out)}</p>" if out else ""

    def _derive(self) -> None:
        """Hang the words in bold on their headword, and words on the Assamese words that the bracket names."""
        rows = {row["Entry_Key"]: row for row in self.forms}
        up: dict[str, list[str]] = defaultdict(list)
        for row in self.forms:
            up[row["Entry_Key"]] += filter(None, [row["Variant_Of_Key"]])
        for unit in self.units:
            if unit.kind not in ("spelling", *OTHER) or not unit.target:
                continue
            target = self.row_of(unit.target)
            for key in [unit.key, *(k for k in unit.keys if unit.kind in OTHER and k.startswith(f"{unit.key}:synonym:"))]:
                if target and target != key and not self._reaches(up, target, key):
                    rows[key]["Variant_Of_Key"] = target
                    up[key].append(target)
        for unit in self.units:
            if not unit.key or unit.kind not in ("word", "reference"):
                continue
            row, link = rows[unit.key], unit.link
            if link and link.parent:
                continue
            parents = []
            decided = self.decision(unit, "base")                 # the bracket names a word that has several articles
            if decided:
                parents = [self.of[key][0] for key in decided.split() if key != "none"]
            elif link:
                hint = {w: self.bracket_glosses.get(c.gloss, "") for b in unit.brackets for c in origin.read(b) for w in c.words[:1]}
                for word in link.formed:
                    found = self.find(word, unit, hint.get(word) or unit.gloss)
                    if found and found.main is not unit:
                        parents.append(found)
                    else:
                        unit.remarks.append(f"{word} not found")
            if not parents and unit.number and not unit.brackets and not decided:
                parents = [unit.main, *unit.parents]
            keys = [k for k in dict.fromkeys(self.row_of(p) for p in parents) if k and k != unit.key and not self._reaches(up, k, unit.key)]
            if keys:
                row["Derivation_Parent_Keys"] = "|".join(keys)
                up[unit.key] += keys

    def row_of(self, unit: Unit) -> str:
        """The key of the row that stands for a word: its own, or that of the word it is merged with or a spelling of."""
        seen = set()
        while unit and unit not in seen:
            seen.add(unit)
            if unit.key and unit.kind != "spelling":
                return unit.key
            unit = unit.target
        return ""

    @staticmethod
    def _reaches(up: dict[str, list[str]], start: str, goal: str) -> bool:
        todo, seen = [start], set()
        while todo:
            key = todo.pop()
            if key == goal:
                return True
            if key not in seen:
                seen.add(key)
                todo += up.get(key, [])
        return False

    # ------------------------------------------------------------------ the text of the article

    def _text(self, article: text.Article) -> None:
        key = next((u.key for u in self.of[article.key] if u.key), "")
        if key:
            self.texts.append({
                "Form_ID": "", "Entry_Key": key, "Position": "10", "Kind": "source-article", "Format": "markdown",
                "Content": markdown(article), "Source": f"{KEY}[p. {article.page}, s.v. {article.heads[0]}]"})


def markdown(article: text.Article) -> str:
    """The article as the book prints it: headword and words in bold, English in quotation marks, a paragraph for each word in bold."""
    def inline(html: str) -> str:
        out = []
        for piece in re.split(r"(</?(?:b|i|eng|sup|sub)>)", html):
            out.append({"<b>": "\x01", "</b>": "\x02", "<i>": "\x03", "</i>": "\x04", "<eng>": "‘", "</eng>": "’"}.get(piece, "")
                       if re.fullmatch(r"</?(?:b|i|eng|sup|sub)>", piece) else escape(piece))
        joined = "".join(out)
        for start, end, mark in (("\x01", "\x02", "**"), ("\x03", "\x04", "*")):
            joined = re.sub(f"{start}(\\s*)(.*?)(\\s*){end}", lambda m: f"{m[1]}{mark}{m[2]}{mark}{m[3]}" if m[2] else m[1] + m[3], joined)
        return re.sub("[\x01-\x04]", "", joined)

    def escape(plain: str) -> str:
        return re.sub(r"([\\*_\[\]`])", r"\\\1", plain).replace("<", "&lt;").replace(">", "&gt;")

    out, label = [f"**{', '.join(article.heads)}**"], ""
    items = parse.pieces(parse.clean(text.printed(article.body)), article.heads[0])
    for place, (kind, words) in enumerate(items):
        following = items[place + 1][0] if place + 1 < len(items) else ""
        if kind == "number":
            out.append(f"**{words}।**")
        elif kind == "head":
            out.append(f"\n\n{label}**{escape(words)}**")
            label = ""
        else:
            if following == "head":
                words, label = parse.trailing(words)
                label = inline(label.strip()) + " " if label.strip() else ""
            words = re.sub(r"\s+", " ", inline(words)).strip()
            if words:
                out.append(words)
    joined = re.sub(r"\*\* (?=[।;,.:)]|\\\])", "**", " ".join(out).replace(" \n\n", "\n\n"))
    return re.sub(r"(\*\*(?:\\.|[^*\n])+\*\*)([\w\u0980-\u09ff‘(\\]?)", lambda m: f"{m[1]} {m[2]}" if m[2] else m[1], joined).strip()
