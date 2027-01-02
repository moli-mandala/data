"""The meanings of the verbs: every unit of a verb article with what the book leaves out filled in."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from forms import Forms
from gloss import REMARK, bracket, in_full, signs, tidy, unnested
from meaning import Reader, Reading, Sense
from source import Article
from spelling import bare, nfc
from verbs import Denominative, Unit, VerbArticle
from words import Word

KIND = {"verb": "verb", "pp": "pp", "pp active": "participle", "ger": "ger", "participle": "participle", "adverb": "adv", "inf": "inf", "fp": "participle",
        "comparative": "adj", "abstract": "n", "feminine": "f"}
STEMS = {"": "", "caus": "caus", "desiderative": "desiderative", "intensive": "intensive", "denom": "denom", "desiderative of caus": "desiderative caus", "caus of desiderative": "desiderative caus", "caus of intensive": "intensive caus"}
MARKED = r"(?:middle|active|passive|transitive|intransitive|impersonal)"
LABEL = re.compile(rf"\((past participle|gerund|causative|desiderative|intensive|{MARKED})\b[^()]*\)")
START = re.compile(rf"^((?:\({MARKED}(?:(?:,| and) {MARKED})*\)[ ,]*|(?:also|often|sometimes|rarely|especially|generally|mostly|usually) (?=[a-z]))*)(.*)$", re.S)
REPEATED = re.compile(r"(?:cause to be|cause|wish to|order to|desire to|be about to|try to|intend to|having|too|be|become|make|let)\b(?: to(?= [a-z]))?")


def cleaned(text: str) -> str:
    """A meaning without the remarks on the construction in its brackets."""
    for _ in range(3):
        text = re.sub(rf"\((?!{MARKED}\))([^()]*)\)", lambda m: f"❨{b}❩" if (b := bracket(m[1])) else " ", text)
    return text.replace("❨", "(").replace("❩", ")")


def joined_labels(text: str) -> str:
    """‹(middle), (passive) be emptied› as ‹(middle and passive) be emptied›, and ‹(middle): rest› without the colon."""
    text = re.sub(rf"\(({MARKED})\),? *(?:or |and |& )?\(({MARKED})\)(?: &)?", r"(\1 and \2)", text)
    return re.sub(rf"(\({MARKED}(?: and {MARKED})*\))\s*[,:;]\s*", r"\1 ", text)


def to(text: str) -> str:
    """‹throw› is ‹to throw›, ‹(passive) be thrown› ‹(passive) to be thrown›."""
    lead, rest = START.match(text).groups()
    if (m := re.match(r"(\([^()]*\),? )([a-z].*)$", rest)) and not lead:           # ‹(rest, be at ease), be pleased›
        lead, rest = m.groups()
    if not re.match(r"[a-z]", rest) or rest.startswith(("to ", "one should ")) or rest.endswith("!") or lead == "(preposition) ":
        return text
    return f"{lead}not to {rest[4:]}" if rest.startswith("not ") else f"{lead}to {rest}"


def infinitives(senses: list[str]) -> list[str]:
    """Each meaning of a verb with its "to". Under the label of a participle it has none: ‹loosen; (past participle) loosened›."""
    out, participle = [], False
    for text in senses:
        if m := LABEL.match(text):                     # a label holds until the next one
            participle = m[1] in ("past participle", "gerund")
        out.append(text if participle else to(text))
    return out


def rootname(root: str) -> str:
    root = bare(nfc(root).lower())
    return re.sub("[-‿() ]", "", re.sub("i‿(?=[aāuū])", "y", re.sub("u‿(?=[aāiī])", "v", root)))          # ‹SU‿AD› is svad


def inner(text: str) -> str:
    """‹(attach oneself to)› without the bracket that holds all of it."""
    m = re.fullmatch(rf"\((?!{MARKED}\))([^()]+)\)", text)
    return m[1] if m else text


@dataclass
class Verb:
    article: Article
    unit: Unit
    reading: Reading
    form: str = ""                                     # with a hyphen between preverb and root
    source: str = ""                                   # whether the book prints it
    senses: list[Sense] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    further: dict[str, str] = field(default_factory=dict)            # the other forms that the book prints beside the first, and each in full
    word: Word | None = None                           # the word in small letters that the verb is, ‹varṇa-ya›
    target: Verb | None = None                         # the verb that the article points to

    @property
    def finite(self) -> bool:
        return self.unit.kind == "verb"

    @property
    def tags(self) -> list[str]:
        own = [*STEMS[self.unit.stem].split(), KIND[self.unit.kind]]
        return list(dict.fromkeys([*own, *([] if self.finite else [t for s in self.senses for t in s.classes.split()]), *self.reading.periods()]))

    @property
    def gloss(self) -> str:
        said = [s.text for s in self.senses]
        return in_full("; ".join(dict.fromkeys(infinitives(said) if self.finite else said)))


def again(text: str, before: str) -> str:
    """‹drive up; — away›: the dash repeats the verb said last, ‹wish to do, — perform› with its auxiliary."""
    out, last = [], before
    for piece in re.split(r"(, |; )", text):
        m = re.match(r"((?:\([^()]*\) ?)*)— ?(.*)$", piece, re.S)
        if m and re.match("[a-z]", m[2]):
            plain = re.sub(r"^(?:\([^()]*\) ?)+", "", last).strip()
            first = REPEATED.match(plain)
            word = first[0] if first else re.match(r"[a-z-]*", plain)[0]
            if first and m[2].startswith("to ") and word.endswith(" to"):
                word = word[:-3]
            elif first and word == "cause to be" and m[2].startswith("to "):
                word = "cause"
            piece = f"{m[1]}{word} {m[2]}" if word else f"{m[1]}{m[2]}"
        if re.search("[a-z]", piece) and not re.match(r"\(?[^()]*\)?$", piece) or re.match("[a-z]", piece):
            last = piece
        out.append(piece)
    return "".join(out)


class Verbs:
    """The verbs of all articles, in the order of the book: those in capitals, and the words that are verbs made from nouns."""

    def __init__(self, articles: list[Article], words: list[tuple[Word, int]] = (), meanings=None, by_hand: dict[tuple[str, str], str] | None = None):
        self.meanings, self.by_hand, self.used = meanings, by_hand or {}, set()
        self.articles: dict[tuple[str, int], VerbArticle] = {(a.number, 0): VerbArticle(a) for a in articles}
        self.words = {(w.article.number, w.place): w for w, _ in words}
        for w, end in words:
            self.articles[w.article.number, w.place] = Denominative(w.article, w.form, w.place, end, w.page)
        self.by_article: dict[tuple[str, int], list[Verb]] = {}
        self.roots: dict[str, list[tuple[str, int]]] = {}
        for key, article in self.articles.items():
            forms, word = Forms(article), self.words.get(key)
            mine = []
            for u in article.units:
                form, source = forms.of(u)
                mine.append(Verb(article.article, u, Reader(Word(article.article, u.place, u.page, "verb", "", marks=u.marks)).read(), form, source, further=forms.further(u), word=word if u is article.units[0] else None))
            self.by_article[key] = mine
            self.roots.setdefault(rootname(article.root if word is None else word.form), []).append(key)
        for key, article in self.articles.items():     # second spellings without an article of their own: ‹ṢṬHIV, ṢṬHĪV›
            for name in article.also:
                self.roots.setdefault(rootname(name), [key])
        self.all = [v for mine in self.by_article.values() for v in mine]
        for key, mine in self.by_article.items():
            for v in mine:
                self.fill(v, mine, key)
        pointing = [key for key in self.by_article if self.articles[key].see]             # the roots that only point to another: ‹ARC, v. ṚC›
        for key in sorted(pointing, key=lambda k: any((x := self.find(name)) is not None and self.articles[x.article.number, 0 if x.word is None else x.word.place].see for name in self.articles[k].see)):
            self.refer(self.by_article[key][0], self.articles[key].see)

    def find(self, name: str) -> Verb | None:
        """The verb behind ‹2. das› or ‹ṚC›."""
        number, _, root = name.rpartition(". ")
        keys = self.roots.get(rootname(root), [])
        if number:
            keys = [k for k in keys if self.articles[k].article.homonym == number] or keys
        return self.by_article[keys[0]][0] if keys else None

    def refer(self, v: Verb, names: list[str]) -> None:
        found = [x for name in names if (x := self.find(name)) is not None and x is not v]
        v.target = found[0] if found else None
        v.notes.append("see " + " and ".join(name.lower() if "‿" in name or name.endswith("-") else f"√ {name.lower()}" for name in names))
        if not v.senses:
            for x in found:
                if not x.senses and x.target is not None:                  # ‹GṚBH, v. GRABH›, ‹GRABH, v. GRAH›
                    x = x.target
                v.senses += x.senses

    def before(self, key: tuple[str, int]) -> Verb | None:
        """The verb of the article before, for ‹id.› at the beginning of an article."""
        place = int(key[0])
        keys = [k for k in self.by_article if k not in self.words and place - 3 <= int(k[0]) < place]
        return self.by_article[max(keys, key=lambda k: int(k[0]))][0] if keys else None

    def fill(self, v: Verb, mine: list[Verb], key: tuple[str, int]) -> None:
        told = self.by_hand.get((key[0], v.form))
        if told is not None and v.unit.told:
            self.used.add((key[0], v.form))
            v.senses = [] if told == "-" else [Sense(x, "") for x in re.split(r"; (?![^()]*\))", told)]
            return
        if v.word is not None and self.meanings is not None and ("\1" in v.reading.senses[0].text if v.reading.senses else not any(x.unit.told for x in mine)):
            got = self.meanings.of(v.word)
            if any(re.match(r"only pr\b", s.text) for s in got.senses):                 # ‹den. only pr. pt. {-yát,} hostile›: the participle is a word of its own
                return
            v.senses, v.notes, v.reading = list(got.senses), list(got.notes), self.meanings.reading(v.word)
            return
        senses = [s for s in v.reading.senses if v.word is None or "\1" not in s.text]              # ‹make ready; Ā. metr. id.›
        at = next(i for i, x in enumerate(mine) if x is v)
        said = next((x.senses[-1].text for x in reversed(mine[:at]) if x.finite == v.finite and x.senses), "")          # ‹{adhi,} drive up. {apa,} — away›
        for sense in senses:
            text = sense.text.replace("(for the metre)", " ")
            if "\1" in text:
                like = [x for x in mine[:at] if x.finite == v.finite and x.senses]
                if not like and (other := self.before(key)):
                    like = [other]
                v.senses += like[-1].senses if like else []
                text = text.replace("\1", " ")
            m = re.search(r"(?:often |mostly |usually |sometimes )?= ?simple (?:verb|vb\.)", text)
            if m:
                root = [x for x in mine if not x.unit.pre and not x.unit.stem and x.finite == v.finite]
                v.senses += root[0].senses if root and root[0] is not v else []
                v.notes.append("= simple verb")
                text = text.replace(m[0], " ")
            text = re.sub(r"(?:= ?)?\bfinite (?:verb|vb\.)|\(v\. [^()]*\)", " ", text)
            text = tidy(joined_labels(cleaned(tidy(unnested(signs(text)).replace("in in ritual", "in ritual")))))
            text = re.sub(r"^((?:\([^()]*\) )?)that is,? ", r"\1", text)
            text = re.sub(r",? sometimes, that is, ", ", sometimes ", text)
            text = re.sub(r"^= ?,? ?(?=[a-z-])", "", text)                  # ‹{-ita,} = finite verb, began to run›
            text = inner(re.sub(rf"[:;,]? *\({MARKED}\)$", "", text))
            if (m := REMARK.search(text)):
                v.notes.append(m[0])
                text = text[:m.start()].strip(" ,;:")
            if v.finite:                               # the voice only where it differs from the usual one
                text = re.sub(r"\(active(?: and middle)?\) ?", "", re.sub(r"\(middle and active\) ?", "", text))
            text = re.sub(r"(?:^|(?<=; ))(?:often|generally|sometimes)?,? ?that is, prp\.,? ", "(preposition) ", text)
            text = re.sub(r"[,;:]? *\be\.g\.$|(?:^|, )(?:only )?(?:pr|ps)\.?$", "", text)
            if re.fullmatch(r"(?:which see|q\. v\.?|(?:see )?under that word|with|also|only|and|\(for the metre\)|〈\w+〉|)[.,]?", text):
                continue
            if re.fullmatch(rf"(?:\({MARKED}(?: and {MARKED})*\)[ ,;]*)+", text):           # ‹ps. trāyate› without a meaning
                continue
            if "—" in text:                            # a dash that is left stands for something: ‹in whom — has arisen›
                text = tidy(re.sub(r"\s*—\s*", " … ", tidy(again(text, said))))
            for piece in re.split(r": (?=\((?:passive|middle)\) )", text) if text else ():          # ‹break, neglect: ps. be pained›
                v.senses.append(Sense(piece, sense.classes, sense.found))
                said = piece
