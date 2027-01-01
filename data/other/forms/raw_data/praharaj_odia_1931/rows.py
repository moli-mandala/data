"""Turn the words of the book into rows of the forms table."""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import astuple, dataclass, field
from pathlib import Path

import labels
import refs
from book import Article, Book
from likeness import limit, unlike
from odia import romanise
from origins import SAME, described, roman
from words import Word

HERE = Path(__file__).parent
BIBKEY = "praharaj1931"
CLAUDE = "claude-opus-5-6"                                         # the version that settled the links "sound" and "read"


@dataclass(slots=True)
class Row:
    language: str = "Or"
    parameter: str = ""
    form: str = ""
    gloss: str = ""
    native: str = ""
    phonemic: str = ""
    notes: str = ""
    source: str = ""
    cognateset: str = ""
    etymology: str = ""
    key: str = ""
    variant_of: str = ""
    borrowed_from: str = ""
    parents: str = ""
    tags: str = ""
    link_source: str = ""

    def cells(self) -> list[str]:
        cells = list(astuple(self))
        return cells if self.link_source else cells[:-1]           # the last column is optional


@dataclass(slots=True)
class Link:
    """A line of links.csv: where a word comes from, as decided by hand or by comparison with Turner."""

    entry: str
    etymon: str                                                    # number of Turner's entry, ID of a word that is no headword of his, or another entry of the book
    number: str                                                    # Turner's entry that such a word stands in, if any
    form: str                                                      # how it is spelled
    kind: str                                                      # reflex, borrowed or derived
    lender: str                                                    # the language that a loan came from, if we can tell
    how: str                                                       # turner, named, sound or read (README)

    @property
    def inside(self) -> bool:
        """Whether the link needs the etymology sidecar: the forms table can only point to a number of Turner's."""
        return self.etymon.startswith("f_")


def decided() -> dict[str, Link]:
    with (HERE / "links.csv").open(encoding="utf-8") as lines:
        return {row["entry"]: Link(**row) for row in csv.DictReader(lines)}


def letters(form: str) -> str:
    """A form without accents, length and dots, in which Turner and the book differ."""
    return "".join(c for c in unicodedata.normalize("NFD", form.lower().replace("ʰ", "h").replace("ŋ", "n")) if c.isalpha())


def behind(link: Link, word: Word, source: str) -> str:
    """Who stands behind a link: Turner, the book where it names the same source word, and Claude for what neither of them says."""
    number = link.number if link.inside else link.etymon if link.kind != "derived" else ""
    works = [f"CDIAL[{number}]"] if number else []
    named = {letters(roman(w)) for c in word.found.claims if c.relation == "from" for w in c.words if w.form != SAME}
    if link.how == "named" or link.how != "turner" and (letters(link.form) in named or link.lender == word.origin.title() == "Sanskrit"):
        works.append(source)
    if link.how in ("sound", "read"):
        works.append(CLAUDE)
    return ";".join(works)


# ---------------------------------------------------------------- one form

UNFIT = re.compile(r"[^\w\s\u0300-\u036f-]")


def form_of(odia: str) -> str:
    """The romanised form as the sound profile takes it: no dots, brackets or stray signs."""
    text = romanise(re.sub("['’‘ଽ]", "", odia))
    text = unicodedata.normalize("NFC", UNFIT.sub(" ", unicodedata.normalize("NFD", text)))
    return re.sub(r"\s+", " ", re.sub(r"\s*-\s*", "-", text)).strip(" -")


def native_of(odia: str) -> str:
    return re.sub(r"\s+", " ", odia).strip(" .,;—–-()")


# ---------------------------------------------------------------- what is a spelling of what

def same_word(one: str, other: str, strict: bool, listed: bool) -> bool:
    """True if two forms are the same word, spelled or spoken a little differently.

    ``strict``: both are Sanskrit words, where another ending makes another word. ``listed``: the book calls one a form of the other.
    """
    a, b = (re.split(r"[\s-]+", x) for x in (one, other))
    if len(a) != len(b):
        return unlike(one, other) <= (0.05 if strict else 0.1)
    for x, y in zip(a, b):
        most = 0.07 if strict else limit(x, y) * (1.25 if listed else 1.0)
        if unlike(x, y) > most:
            return False
    return True


FORMS = {"form", "native", "rustic", "corrupt", "short", "poetic", "incorrect", "regional", "sanskrit", "foreign", "prakrit", "correct"}
OTHERS = (("f", "f."), ("m", "m."), ("n", "n."), ("noun", "noun"), ("adj", "adj."), ("adv", "adv."), ("verb", "verb"), ("caus", "caus."), ("passive", "pass."),
          ("tr", "tr."), ("intr", "intr."), ("pl", "pl."), ("sg", "sg."), ("pejorative", "pejoratively"), ("honorific", "honorific"), ("echo", "paired with"))
FORM_TAGS = {"rustic": "colloquial", "poetic": "poetic"}
FORM_NOTES = {"incorrect": "incorrect", "corrupt": "corrupt form", "short": "short form", "sanskrit": "Sanskrit form", "correct": "correct form"}

# ---------------------------------------------------------------- tags

ORDER = ["noun", "adj", "verb", "adv", "indecl", "pron", "num", "interj", "prefix", "suffix", "proper-noun", "tr", "intr", "caus", "conjunctive-participle",
         "m", "f", "n", "sg", "du", "pl", "interr", "echo", "onomatopoeia", "multiword-expression"]
RENAMED = {"dual": "du"}
AS_NOTE = {"proverb": "proverb", "root": "root"}
MARKS = {"suffix": "suffix", "proverb": "multiword-expression proverb", "honorific": "honorific", "pejorative": "pejorative", "adj": "adj", "noun": "noun", "root": "verb root"}
LENDERS = {"Arabic", "Persian", "Turkish", "English", "Portuguese", "French", "Dutch", "Italian", "Spanish", "German", "Greek", "Latin", "Hebrew", "Chinese",
           "Japanese", "Malay", "Burmese"}                         # a word named after one of them is a loan, whatever its mark
NEIGHBOURS = {"Hindi", "Urdu", "Bengali", "Marathi", "Gujarati", "Punjabi", "Telugu", "Tamil", "Kannada", "Dravidian", "Santali", "Braj", "Nepali", "Assamese"}
# of these a native word is a loan only where the book says "taken from": elsewhere it names them as relatives


def lenders(word: Word) -> list[str]:
    """The languages that the word was borrowed from."""
    found = word.found
    named = [w.language for c in found.claims if c.relation == "from" or (c.relation == "parts" and word.origin == "foreign") for w in c.words]
    if word.origin == "sanskrit":
        return ["Sanskrit"]
    out = [d for d in found.donors if d in LENDERS or d in NEIGHBOURS]
    if word.origin == "foreign":
        out += [d for d in named if d in LENDERS or d in NEIGHBOURS]
    else:
        out += [d for d in named if d in LENDERS]
        if word.origin in ("regional", ""):                        # "regional (Ganjam) Tel. nāinā"
            out += [d for d in named if d in ("Telugu", "Tamil")]
    return list(dict.fromkeys(out))


def language_of(word: Word) -> str:
    """The book gives some 200 words to the neighbours Bhatri and Laria (Chhattisgarhi) alone."""
    if not word.found.places:
        if "Bhatri" in word.found.donors:
            return "Bhatri"
        if "Laria" in word.found.donors:
            return "NDu"
    return "Or"


def dialect(code: str, name: str) -> str:
    from urllib.parse import quote
    return f"dialect:Or:{code}:{quote(name)}"


def loan_tags(word: Word, link: Link | None) -> list[str]:
    donors = lenders(word)
    if link is not None and link.kind == "reflex":                 # what the book says stays in the etymology
        return []
    if link is not None and link.kind == "borrowed" and not (word.origin == "foreign" and donors):
        said = [] if link.inside else [d for d in word.found.donors if d in NEIGHBOURS]      # "taken from Bengali"
        return ["loanword", *(f"loan:{d}" for d in said or ([link.lender] if link.lender else donors))]
    return ["loanword", *(f"loan:{d}" for d in donors)] if donors or word.origin == "foreign" else []


def tags_of(word: Word, variant: bool = False, link: Link | None = None) -> tuple[list[str], list[str]]:
    """Tags of a word, and remarks for its notes."""
    tags, notes = [], []
    logic = word.gloss.startswith("(logic)") or word.article.key == "p7775:e19"          # ନ୍ୟାୟ is the school of logic there, not a maxim
    for item in [*word.classes, *(t for m in word.article.head.marks for t in MARKS.get(m, "").split()), *word.found.tags]:
        if item == "pron" and "verb" in word.classes or logic and item in ("proverb", "multiword-expression"):
            continue
        if item in AS_NOTE:
            notes.append(AS_NOTE[item])
        else:
            tags.append(RENAMED.get(item, item))
    if {"m", "f", "n"} <= set(tags):                               # all three genders: any noun or adjective
        tags = [t for t in tags if t not in ("m", "f", "n")]
    if word.origin == "rustic":
        tags.append("colloquial")
    if "form of address" in word.found.remarks and "indecl" in tags and "noun" not in tags:
        tags.append("interj")
    if "denom" in tags and "verb" not in tags and word.gloss.startswith("to "):
        tags.append("verb")
    if not variant:
        tags += loan_tags(word, link)
        if word.origin == "sanskrit" and link is not None and link.kind == "reflex":
            notes.append("Sanskrit in the book")
    tags = list(dict.fromkeys(tags))
    tags.sort(key=lambda t: ORDER.index(t) if t in ORDER else len(ORDER) + 1 + t.startswith("loan"))
    tags += [dialect(code, name) for code, name in dict.fromkeys(word.found.places)]
    notes += [f"also {d}" if word.found.places else d for d in dict.fromkeys(word.found.donors) if d in ("Bhatri", "Laria")]
    if "Kol" in word.found.donors:                                 # two words of the Hos in Singhbhum
        tags.append("loanword")
        notes.append("from Kol (Ho)")
    return tags, list(dict.fromkeys([*notes, *word.found.remarks]))


# ---------------------------------------------------------------- rows

class Rows:
    def __init__(self, book: Book):
        self.book = book
        self.main: dict[int, Word] = {}                            # id(word) → the word that it is a spelling of
        self.listed: dict[int, set[str]] = {}                      # article → other forms that the book gives it
        for article in book.articles:
            self.listed[article.number] = {refs.exact(r.form) for r in article.entry.relations if r.what in FORMS}
        for article in book.articles:
            if article.main is None:
                for word in article.words:
                    if other := self.spelling_of(word):
                        self.main[id(word)] = other
        self.links = decided()
        self.linked: dict[str, Link] = {}                          # key of the row → its link
        self.behind: dict[str, str] = {}                           # key of the row → who stands behind that link
        self.words: list[tuple[str, Word]] = []                    # key of the row, and a word that the book prints
        self.made: dict[int, list[str]] = defaultdict(list)        # number of the entry → keys of its rows
        self.rows: list[Row] = []
        self.kinds: Counter = Counter()
        for article in book.articles:
            before = len(self.rows)
            self.article(article)
            self.made[article.number] = [row.key for row in self.rows[before:]]
        if lost := set(self.links) - {key.removeprefix(BIBKEY + ":") for key in self.linked}:
            raise ValueError(f"links.csv names words that do not exist or only spell another: {sorted(lost)[:5]}")

    # what a "see" entry is

    def spelling_of(self, word: Word) -> Word | None:
        """The word that an entry without a meaning of its own only spells differently."""
        if any(text for _, text, _ in word.texts) or not word.article.head.words:
            return None
        own = {c for c in word.classes if c in ("verb", "noun", "adj", "adv", "suffix", "prefix")}
        for other in word.seen:
            article = other.article
            if not article.head.words or other is word:
                continue
            theirs = {c for c in other.classes if c in ("verb", "noun", "adj", "adv", "suffix", "prefix")}
            if own and theirs and ("verb" in own) != ("verb" in theirs):
                continue
            listed = self.lists(word.article, article) or self.lists(article, word.article)
            strict = word.origin == other.origin == "sanskrit" and not listed
            if same_word(self.form(word.article), self.form(article), strict, listed):
                return other
        return None

    def lists(self, one: Article, other: Article) -> bool:
        return any(refs.exact(w) in self.listed[one.number] for w in other.head.words)

    def root(self, word: Word) -> Word:
        """Follow the spellings to the word that has the meaning; of a circle, the first word in the book."""
        path = [word]
        while (after := self.main.get(id(path[-1])) or self.same(path[-1])) is not None:
            if any(after is p for p in path):
                return min(path, key=lambda w: (w.article.number, w.nth))
            path.append(after)
        return path[-1]

    @staticmethod
    def twin(word: Word) -> Word | None:
        """The word of the printed entry that DSAL repeated under another headword."""
        main = word.article.main
        return main.words[min(word.nth, len(main.words) - 1)] if main is not None else None

    def same(self, word: Word) -> Word | None:
        """That word, if the other headword is a spelling of it."""
        twin = self.twin(word)
        return twin if twin is not None and same_word(self.form(word.article), self.form(twin.article), False, True) else None

    # keys and forms

    @staticmethod
    def key(word: Word) -> str:
        return f"{BIBKEY}:{word.article.key}" + (f":homonym:{word.nth}" if word.nth else "")

    @staticmethod
    def form(article: Article) -> str:
        return form_of(article.spoken or article.head.words[0])

    def source(self, article: Article) -> str:
        return f"{BIBKEY}[p. {article.printed}, s.v. {self.form(article)}]"

    # an article

    def article(self, article: Article) -> None:
        if not article.head.words or not self.form(article):
            self.kinds["no headword"] += 1
            return
        for word in article.words:
            twin, root = self.twin(word), self.root(word)
            if twin is None:
                self.word(word, root if root is not word else None)
            elif root is not word:
                self.word(word, root, alternate=True)
            else:
                self.word(word, None, beside=twin)
        if article.main is None:
            self.further(article)

    def word(self, word: Word, main: Word | None, alternate: bool = False, beside: Word | None = None) -> None:
        article, variant = word.article, main is not None
        link = None if variant else self.links.get(self.key(word).removeprefix(BIBKEY + ":"))
        tags, notes = tags_of(word, variant, link)
        form = self.form(article)
        row = Row(language=language_of(word), form=form, gloss=word.gloss or (main or beside or word).gloss, native=native_of(article.head.words[0]), source=self.source(article), key=self.key(word))
        if variant:
            row.variant_of = self.key(main)
            tags.append("alternate")
            self.kinds["alternate headword" if alternate else "spelling with its own entry"] += 1
        else:
            row.etymology = described(word.found, form)
            notes += [f"{label} <i>{self.form(base.article)}</i>" if isinstance(base, Word) else f"{label} {base}" for label, base in word.form_of]
            if link is not None:
                self.link(row, link, word)
            if word.edited.startswith("translated"):
                notes.append("meaning translated from the Odia definition")
            if beside is not None:
                notes.append(f"= <i>{self.form(beside.article)}</i>")
            self.kinds["synonym in the headword" if beside is not None else "word" if word.nth == 0 else "further word"] += 1
            if word.seen and not any(text for _, text, _ in word.texts):
                notes.append("see " + ", ".join(dict.fromkeys(f"<i>{self.form(w.article)}</i>" for w in word.seen if w.article.head.words)))
            if word.missing and not word.gloss:
                notes.append("see " + ", ".join(f"<i>{form_of(m)}</i>" for m in word.missing if form_of(m)))
        if " " in form and "multiword-expression" not in tags:
            tags.insert(next((i for i, t in enumerate(tags) if t not in ORDER), len(tags)), "multiword-expression")
        row.tags = " ".join(tags)
        if word.nth == 0 and article.main is None:
            notes += [note for note in self.relatives(article) if re.sub(r"^([fm])\. ", lambda m: {"f": "m", "m": "f"}[m[1]] + ". of ", note) not in notes]
        row.notes = "; ".join(n for n in dict.fromkeys(notes) if n)
        self.rows.append(row)
        if article.main is None:
            self.words.append((row.key, word))

    def link(self, row: Row, link: Link, word: Word) -> None:
        self.linked[row.key] = link
        self.behind[row.key] = behind(link, word, row.source)
        if not link.inside and link.how != "named":
            row.link_source = self.behind[row.key]
        if link.kind == "derived":
            row.parents = f"{BIBKEY}:{link.etymon}"
        elif link.kind == "reflex":
            row.parameter = link.etymon
        elif not link.inside:
            row.borrowed_from = f"id:{link.etymon}"

    def relatives(self, article: Article) -> list[str]:
        """Feminines, abstract nouns, and other forms that are words of their own."""
        by: dict[str, list[str]] = defaultdict(list)
        own = self.form(article)
        for relation in article.entry.relations:
            form = form_of(relation.form)
            if not form or form == own:
                continue
            if relation.what in FORMS:
                if not same_word(own, form, False, True):
                    by["also"].append(form)
            else:
                by[relation.what].append(form)
        out = []
        for what, label in (("also", "also"), *OTHERS):
            if by[what]:
                out.append(f"{label} " + ", ".join(f"<i>{f}</i>" for f in dict.fromkeys(by[what])))
        return out

    def further(self, article: Article) -> None:
        """Other spellings that have no entry: beside the headword, or listed as other forms."""
        word = article.words[0]
        root = self.root(word)
        seen = {self.form(article)} | {self.form(o) for o in article.others if o.head.words}
        items = [(w, "form") for w in article.head.words[1:]] + [(r.form, r.what) for r in article.entry.relations if r.what in FORMS]
        nth = 0
        for odia, what in items:
            form = form_of(odia)
            if not form or form in seen or self.book.index.exact.get(refs.exact(odia)) not in (None, [article.number]):
                continue
            if not same_word(self.form(article), form, False, True):
                continue
            seen.add(form)
            nth += 1
            tags, _ = tags_of(word, True)
            tags = [t for t in tags if t in ("noun", "adj", "verb", "adv", "indecl", "pron", "num", "interj", "prefix", "suffix")]
            if " " in form:
                tags.append("multiword-expression")
            tags += [FORM_TAGS[what]] if what in FORM_TAGS else []
            self.rows.append(Row(form=form, gloss=word.gloss, native=native_of(odia), source=self.source(article), key=f"{BIBKEY}:{article.key}:variant:{nth}",
                                 variant_of=self.key(root), tags=" ".join([*tags, "alternate"]), notes=FORM_NOTES.get(what, "")))
            self.kinds["listed spelling"] += 1


def write(rows: list[Row], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows(row.cells() for row in rows)
