"""Write the words of the book as rows: one row for each word and each of its homonyms, in the order of the book."""
from __future__ import annotations

import collections
import html
import re
import unicodedata as U
from dataclasses import dataclass, field

import remarks
from forms import split
from gloss import joined
from lexicon import Entry, Lexicon, key
from source import Article
from spelling import bare, nagari, nfc, roman, solid
from verbal import Verb
from verbs import ALSO, VerbArticle
from words import heading

SOURCE = "macdonell1893"
LANGUAGE = "Sk"
MACRON, BREVE = "\u0304", "\u0306"
ROOT_ONLY = "the book gives meanings only for its derived forms"
PREFIXES = {"a-", "an-", "ko-", "duṣ-", "dus-", "dvi-", "-añc"}          # not words by themselves: they keep their hyphen
# what a form of a verb that has no meaning of its own is called in the notes of the verb
PART = {"pp": "past participle", "pp active": "past active participle", "ger": "gerund", "inf": "infinitive", "fp": "future passive participle", "participle": "participle", "adverb": "adverb",
        "comparative": "comparative"}
COMMON = frozenset("cause causes caused wish desire order make made have having has been become be being the and for with from any one oneself by into out upon off over up down etc middle passive active past participle neuter masculine feminine adjective".split())
STEM = {"caus": "causative", "desiderative": "desiderative", "intensive": "intensive", "denom": "denominative"}


@dataclass
class Row:
    entry: Entry
    key: str
    form: str                                          # in the book's transliteration, with its accents
    gloss: str
    native: str
    notes: list[str]
    etymology: str
    tags: list[str]
    parameter: str = ""                                # the number of the same word in Turner's dictionary
    variant: str = ""
    parents: list[str] = field(default_factory=list)
    link_source: str = ""                              # who made the link, if not the book

    @property
    def source(self) -> str:
        return f"{SOURCE}[p. {self.entry.page}, s.v. {headword(self.entry.article)}]"

    def line(self) -> list[str]:
        return [LANGUAGE, self.parameter, self.form, falling(self.gloss), self.native, "", falling("; ".join(self.notes)), self.source, "", falling(self.etymology),
                self.key, self.variant, "", "|".join(self.parents), " ".join(self.tags), self.link_source]


def falling(text: str) -> str:
    """The falling accent of a Sanskrit word with the sign that Jambu has for it: ‹svâr› is ‹svàr›, ‹tête-à-tête› stays."""
    return nfc(re.sub("(?<=[aiu])(\u0304?)\u0302", "\\1\u0300", U.normalize("NFD", text))) if "\u0302" in U.normalize("NFD", text) else text


def quoted(text: str) -> str:
    """One kind of quotation mark, as in the meanings."""
    return re.sub("[‹›‘’\"]", "'", text)


def headword(article: Article) -> str:
    """How the headword of an article is cited: ‹1. akṣa›, ‹√ 2. aś›."""
    form = heading(article)[0]
    root = form == form.upper() and form != form.lower()
    number = f"{article.homonym}. " if article.homonym else ""
    return ("√ " if root else "") + number + bare(long(form.lower() if root else form)).strip("-")


def long(form: str) -> str:
    """The word without its hyphens; where the book leaves open whether a vowel is long or short (ā̆), with the long one."""
    return nfc(U.normalize("NFD", solid(form)).replace(BREVE, ""))


def short(form: str) -> str:
    return nfc(re.sub(MACRON + BREVE, "", U.normalize("NFD", solid(form))))


def also(said: str, further: dict[str, str]) -> str:
    """‹also -mārjita (Vedic)› with the form in full, or nothing if there is none; anything else as it is."""
    if not said.startswith(ALSO):
        return said
    printed, _, period = said.removeprefix(ALSO).partition(" (")
    forms = [long(further[f]) for f in split([printed]) if f in further]
    return ALSO + ", ".join(forms) + f" ({period}" * bool(period) if forms else ""


def meant(gloss: str) -> set[str]:
    """The words of a meaning that say something: of ‹to cause to be heard, proclaim› heard and proclaim."""
    return set(re.findall(r"[a-z]{3,}", gloss)) - COMMON


class Rows:
    def __init__(self, lexicon: Lexicon):
        self.lexicon = lexicon
        self.by_hand = remarks.by_hand()
        self.said: set[tuple[str, str, str]] = set()   # the lines of remarks.csv that were needed
        self.left_out: list[tuple[str, str, str]] = []           # article, form, reason
        silent = self.without_meaning()
        self.rows: list[Row] = []
        self.of_entry: dict[int, Row] = {}
        self.of_verb: dict[int, Row] = {}
        seen = collections.Counter()
        for e in self.entries():
            if e.inflected:
                self.left_out.append((e.article.number, e.form, "only an inflected form of a verb: " + "; ".join(e.notes)))
                continue
            form = re.sub(r"'|\[[^\]]*\]", "", long(e.form))           # ‹su-pap[a]t-aní›: the letter in brackets was lost
            name = bare(form)
            seen[name] += 1
            if e.form in PREFIXES:
                form = "-" * e.form.startswith("-") + form + "-" * e.form.endswith("-")
            row = Row(e, f"macdonell:{name}-{seen[name]}", form, joined(e.gloss), self.nagari(e), self.notes(e, silent), self.etymology(e), list(dict.fromkeys(e.tags)))
            self.rows.append(row)
            self.of_entry[id(e)] = row
            if e.verb is not None:
                self.of_verb[id(e.verb)] = row
            for v in e.of:
                if key(v.form) == key(e.form):
                    self.of_verb.setdefault(id(v), row)
            for other in self.other_spellings(e):
                seen[bare(other)] += 1
                self.rows.append(Row(e, f"macdonell:{bare(other)}-{seen[bare(other)]}", other, joined(e.gloss), "", [f"another spelling of √ {form}"], "", list(row.tags), variant=row.key))
        self.rows = list(self.with_further_forms(seen))

    def entries(self):
        """The entries of the word list, and before its combinations each root that has no meaning of its own."""
        roots = {}
        for mine in self.lexicon.verbs.by_article.values():
            root = mine[0]
            if root.word is None and not root.senses:
                if any(v.senses for v in mine[1:]):
                    roots[root.article.number] = Entry(root.article, root.unit.place, root.unit.page, root.form, [], ["verb"], [ROOT_ONLY], None, root)
                else:
                    self.left_out.append((root.article.number, root.form, "a root without a meaning, and without anything derived from it"))
        for e in self.lexicon.entries:
            if e.article.number in roots:
                yield roots.pop(e.article.number)
            yield e
        # a root whose forms all have an article of their own, as kliś with kliśita
        yield from roots.values()

    def with_further_forms(self, seen: collections.Counter):
        """After a verb or participle each other form that the book prints beside its first one: ‹cs. {rohaya}, {ropaya}›. They are counted
        after all other words of the same spelling, and left out where one of those says the same: ‹śṛtá› has an article of its own."""
        said = collections.defaultdict(set)
        for row in self.rows:
            said[bare(row.form)] |= meant(row.gloss)
        for row in self.rows:
            yield row
            for other in dict.fromkeys(long(f) for v in self.verbs_of(row.entry) for f in v.further.values()) if not row.variant else ():
                name = bare(other)
                if not meant(row.gloss) & said[name]:
                    seen[name] += 1
                    said[name] |= meant(row.gloss)
                    yield Row(row.entry, f"macdonell:{name}-{seen[name]}", other, row.gloss, "", [f"another form of {row.form}"], "", list(row.tags), variant=row.key)

    @staticmethod
    def verbs_of(e: Entry) -> list[Verb]:
        """The verb or participle that an entry is, and the one of a verb's article that is the same word."""
        return ([e.verb] if e.verb is not None else []) + [v for v in e.of if v is not e.verb and key(v.form) == key(e.form)]

    def other_spellings(self, e: Entry) -> list[str]:
        """The second spellings of a root that have no article of their own: ‹√ KUC, KUÑC›."""
        v, verbs = e.verb, self.lexicon.verbs
        at = (e.article.number, 0)
        if v is None or v.word is not None or v is not next(iter(verbs.by_article.get(at, [None]))):
            return []
        return [long(x.lower()) for x in verbs.articles[at].also if verbs.find(x) is v]

    def without_meaning(self) -> dict[int, list[str]]:
        """The participles and causatives for which the book gives the form alone, as notes for their verb."""
        out = collections.defaultdict(list)
        for mine in self.lexicon.verbs.by_article.values():
            for v in mine[1:]:
                if v.senses:
                    continue
                u = v.unit
                same = next((x for x in mine if x is not v and x.unit.pre == u.pre and x.unit.stem == (u.stem if u.kind != "verb" else "") and x.unit.kind == "verb" and (x.senses or x is mine[0])), None)
                what = " ".join(w for w in (STEM.get(u.stem, u.stem), PART.get(u.kind, "")) if w)
                if not v.form:                         # ‹intv.› without its form
                    continue
                if same is not None and what:
                    forms = [also(g, v.further).removeprefix(ALSO) for g in u.grammar if g.startswith(ALSO)]
                    out[id(same)].append(f"{what} {', '.join(dict.fromkeys([solid(v.form), *(f for f in forms if f)]))}")
                else:
                    self.left_out.append((v.article.number, v.form, "no meaning in the book"))
        return out

    # ------------------------------------------------------------------ columns

    def nagari(self, e: Entry) -> str:
        """The Nāgarī that the book prints beside the word."""
        printed = [roman(text.strip("˚")) for kind, text in e.article.marks if kind == "nagari"]
        first = e.place == 0 and e.word is not None or e.verb is not None and e.verb.word is None and not e.verb.unit.pre and not e.verb.unit.stem and e.verb.unit.kind == "verb"
        same = next((p for p in printed if nagari(p) == nagari(long(e.form))), None)
        return nagari(same) if same else nagari(printed[0]) if first and printed else ""

    def remark(self, e: Entry, said: str, rule) -> str:
        at = (e.article.number, e.form, said)
        if at in self.by_hand:
            self.said.add(at)
            return self.by_hand[at]
        return rule(said)

    def notes(self, e: Entry, silent: dict[int, list[str]]) -> list[str]:
        out = []
        for v in self.verbs_of(e):
            said = self.remark(e, remarks.inflected([x for g in v.unit.grammar if (x := also(g, v.further))]), str)
            out.append(said if said not in ("active", "middle", "active, middle") or v.unit.kind == "verb" else "")
            for kind in ("others", "shapes", "remarks"):
                for text in getattr(v.unit, kind):
                    if kind != "shapes" or not bare(said).endswith(bare(remarks.joined(text)).lstrip("-")):
                        out.append(self.remark(e, text, lambda t: remarks.verbal(t, kind)))
            out += [self.remark(e, text, str) for text in silent.get(id(v), [])]
        for text in e.forms:
            out.append(self.remark(e, text, lambda t: remarks.second(t, e.form, e.tags)))
        out += [self.remark(e, n, lambda t: remarks.joined(remarks.full(t))) for n in e.notes]
        if BREVE in U.normalize("NFD", e.form):
            out.append(f"also {short(e.form).replace(chr(39), '')}")
        out = [quoted(n.replace(" & ", " and ")) for n in dict.fromkeys(out) if n]
        out = [n for n in out if not (n.startswith("see √") and any(x is not n and x.endswith(n[4:]) for x in out))]
        # ‹= kṛmi› beside ‹incorrect spelling of kṛmi›
        return [n for n in out if not (n.startswith("= ") and any(x is not n and bare(n[2:]) in bare(x).split() for x in out))]

    @staticmethod
    def etymology(e: Entry) -> str:
        """How the book divides the word, and what it says of its origin."""
        divided = nfc(e.form.replace("‿", "-"))
        said = [remarks.in_words(d) for d in e.derivation if d.strip()]
        if "-" not in divided.strip("-") and not said:
            return ""
        return "<p><i>" + html.escape(divided, quote=False) + "</i>" + (f" [{html.escape(quoted('; '.join(said)), quote=False)}]" if said else "") + "</p>"

    def check(self) -> None:
        idle = {k for k in self.by_hand if k not in self.said}
        assert not idle, f"remarks.csv names remarks that are not there: {sorted(idle)}"
