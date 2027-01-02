"""All words of the book in its order, each with its meaning: the headwords and the words added to them, and the verbs with their
combinations, causatives and participles.

The book gives many participles and inflected forms an article that only names the verb (``anu-jāta, pp. √ jan``); the meaning stands in
the article of the verb. Here the two are one word. So are a participle with an article of its own and the same participle inside the
article of its verb."""
from __future__ import annotations

import collections
import csv
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from gloss import Meanings, apposition, governed, written_out
from meaning import LOOSE, Sense
from source import Article
from spelling import bare, solid
from verbal import Verb, Verbs, infinitives, rootname, to
from verbs import VerbArticle, preverbs
from words import Cutter, Word, heading, joins, verbal

HERE = Path(__file__).parent
ROOTS = re.compile(r"√ ?(?:(?P<number>\d)\.? ?)?(?P<root>[^\s,;:().&]+)(?P<hint>,? [a-z]+(?= *(?:[,.;:&)]|and\b|$)))?")
LABELLED = re.compile(r"^(?P<labels>[^√;]*?)(?P<pre>(?:[a-zāīū]+ ?\+ ?)*)(?=√)")
GRAMMAR = {"impf.": "imperfect", "aor.": "aorist", "pf.": "perfect", "pr.": "present", "impv.": "imperative", "ft.": "future", "fut.": "future", "pot.": "optative", "opt.": "optative", "sbj.": "subjunctive",
           "intv.": "intensive", "cs.": "causative", "des.": "desiderative", "ps.": "passive", "act.": "active", "Ā.": "middle", "P.": "active", "inf.": "infinitive", "pp.": "past participle", "prs.": "person"}
SLOTS = (("weak",), ("causative",), ("desiderative",), ("intensive",), ("dative", "ablative", "genitive", "accusative", "nominative", "locative"), ("1st", "2nd", "3rd"), ("singular", "plural", "dual"),
         ("subjunctive", "imperative", "optative"), ("imperfect", "aorist", "perfect", "present", "future", "past", "preterite"), ("active", "middle", "passive"), ("participle", "infinitive", "gerund", "base", "stem"))
FROM_TAG = {"caus": "causative", "desiderative": "desiderative", "intensive": "intensive", "ger": "gerund", "inf": "infinitive", "participle": "participle", "pres": "present", "aor": "aorist", "fut": "future",
            "pass": "passive", "perfect": "perfect", "pret": "preterite", "opt": "optative"}
GRAMMAR_OF = {long: short for short, long in GRAMMAR.items()}
LITTLE = {"a", "abs", "and", "also", "etc", "form", "forms", "from", "gd", "in", "of", "only", "or", "person", "pt", "sometimes", "that", "is", "the", "v", "see", "with", "meaning", "sense", "used", "as"}
STEMS = (("caus", "causative", "caus"), ("desiderative", "desiderative", "desiderative"), ("intensive", "intensive", "intensive"))
SAME = {"pp": {"pp"}, "pp active": {"pp", "participle"}, "participle": {"participle"}, "ger": {"ger"}, "adverb": {"adv"}, "inf": {"inf"}}
NOMINAL = {"adj", "m", "f", "n", "adv"}
VERBAL = {"verb", "denom", "caus", "intensive", "desiderative"}
CLASSES = {*NOMINAL, *VERBAL, "pp", "participle", "pres", "fut", "pass", "ger", "inf", "pron", "num", "indecl", "part", "interj", "conj", "prep"}
# words that an article has twice, because their bases are two words
TWO_WORDS = {("10056", "dhīra-tā"), ("13161", "bhām-in-ī"), ("13407", "bhoga-vat-ī"), ("16895", "vī-tá"), ("17032", "ved-anā"), ("17669", "śas-ta"), ("17822", "śās-á"), ("18454", "saṃ-víd")}
# roots of which the book has more than one, where neither a number nor a meaning beside them nor the prefixes tell which is meant
WHICH = {"166": "1", "1734": "3", "2782": "2", "3054": "1", "3089": "1", "4125": "2", "15389": "3", "17544": "2", "17549": "2", "17552": "2", "17554": "2"}


OTHER_CASES = re.compile(r"\(((?:(?:, | or | and )?(?:instrumental|ablative|locative|dative|genitive|accusative|at the beginning of a compound)\b(?: (?:singular|dual|plural))?)+)\) (?![^(]*\b(?:etc\.\)))")


ACCENT = re.compile(r"( ?)\(([a-zāīūṛṅñṭḍṇśṣṃḥ\u0300-\u0302áéíóúḗṓā́ī́ū́ṛ́-]{1,8})\)(,? |(?=[;,)]|$))")      # a bracket that only tells how the word is accented


FEMININE = re.compile(r"( ?)\((?:- ?)?((?:ghn|tr|ṇ-|ik)?[āī]|ṇ-i)\)(,? |(?=[;,)]|$))")


def key(form: str) -> str:
    return bare(solid(form)).replace("̆", "")


@dataclass
class Entry:
    article: Article
    place: int                                         # the mark of the article at which it stands
    page: int
    form: str
    senses: list[Sense]
    tags: list[str]
    notes: list[str]
    word: Word | None = None
    verb: Verb | None = None
    of: list[Verb] = field(default_factory=list)       # the verbs that it is a form of
    gloss: str = ""
    forms: list[str] = field(default_factory=list)     # other forms that the book gives beside the word
    derivation: list[str] = field(default_factory=list)          # what the book says of its origin
    inflected: bool = False                            # only a form of a verb: ‹ákrata, 3 pl. aor. √ kṛ›


def first_labels(word: Word) -> list[str]:
    """The labels that stand between a word and its meaning."""
    out = []
    for kind, text in word.marks:
        if kind in ("lex", "ab", "cl"):
            out.append(text)
        elif not (kind in ("nagari", "page", "hom") or kind == "italic" and text.strip(" ,&") in ("", "or", "and") or kind == "text" and re.fullmatch(r"[\s,;(]*(?:\[.*\])?[\s,;)]*", text)):
            break
    return out


def denominative(word: Word) -> bool:
    """‹varṇa-ya, den. P. colour›: a verb that the book prints in small letters."""
    labels = set(first_labels(word))
    return bool(labels & {"den.", "P.", "Ā."}) and not labels & {"a.", "m.", "f.", "n.", "pp.", "fp.", "gd.", "ad.", "pt.", "ɴ."} and not word.form.startswith("bruv-")


def pieces(text: str) -> list[str]:
    """The parts of a meaning, without the ‹to› of a verb."""
    return [p for p in re.split(r"[;,] (?![^()]*\))", text) if p.strip()]


def plain(piece: str) -> str:
    return re.sub(r"^(?:\([^()]*\) )*(?:to |be |been |being )?", "", piece.strip(" ."))


def brief(senses: list[Sense], length: int = 80) -> list[Sense]:
    """The first meanings of a verb, for its inflected forms."""
    n = 1
    while n < min(3, len(senses)) and sum(len(s.text) + 2 for s in senses[:n + 1]) <= length:
        n += 1
    return senses[:n]


def missing_from(senses: list[Sense], more: list[Sense], classes: str | None = None) -> list[Sense]:
    """The meanings of ‹more› that are not among the others yet."""
    known = {plain(p) for s in senses for p in pieces(s.text)}
    out = []
    for s in more:
        left, last = [], True
        for p in pieces(s.text):                       # ‹negligent, regarding›: a preposition goes with what stands before it
            last = last if s.text.index(p) and re.fullmatch(rf"(?:or )?(?:{LOOSE})(?: or (?:{LOOSE}))*", p) else plain(p) not in known
            left += [p] if last else []
        if left and not (len(left) < len(pieces(s.text)) and all(re.match("(?:and|or) ", p) for p in left)):
            out.append(Sense(", ".join(left), s.classes if classes is None else classes, s.found, s.star))
    return out


class Lexicon:
    def __init__(self, articles: list[Article]):
        cutter = Cutter(joins(HERE / "joins.csv"))
        roots, self.words = [], []
        for a in articles:
            if verbal(heading(a)[0]):
                roots.append(a)
            else:
                self.words += cutter.words(a)
        with open(HERE / "meanings.csv", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.by_hand = by_hand = {(r["Article"], r["Form"]): r["Meaning"] for r in rows if r["Meaning"]}
        self.notes = {(r["Article"], r["Form"]): r["Note"] for r in rows if r["Note"]}
        self.classes = {(r["Article"], r["Form"]): r["Class"].split() for r in rows if r["Class"]}
        with open(HERE / "returns.csv", encoding="utf-8", newline="") as f:
            returns = list(csv.DictReader(f))
        with open(HERE / "gaps.csv", encoding="utf-8", newline="") as f:
            self.meanings = Meanings(self.words, by_hand, returns, list(csv.DictReader(f)))
        at = {id(w): i for i, w in enumerate(self.words)}
        small = [w for w in self.words if self.meanings.real(w) and denominative(w)]

        def end(w: Word) -> int:
            after = next((x for x in self.words[at[id(w)] + 1:] if x.article is w.article and self.meanings.real(x) and x.kind != "also"), None)
            return after.place if after else len(w.article.marks)
        spans = [(w, end(w)) for w in small]
        self.verbs = Verbs(roots, spans, self.meanings, by_hand)
        unused = {k for k in by_hand if k not in self.verbs.used} - {(w.article.number, w.form) for w in self.words}
        assert not unused, f"meanings.csv names words that are not there: {unused}"
        self.small = {id(w) for w in small}
        self.covered = covered = {(w.article.number, x.place) for w, stop in spans for x in self.words[at[id(w)] + 1:at[id(w)] + 60] if x.article is w.article and x.place < stop}
        self.entries: list[Entry] = []
        order = {a.number: i for i, a in enumerate(articles)}
        for w in self.words:
            if not self.meanings.real(w) or id(w) in self.small or (w.article.number, w.place) in covered and w.kind != "also":
                continue
            m = self.meanings.of(w)
            r = self.meanings.reading(w)
            after = self.meanings.shared.get(id(w))    # ‹kṛtvā́ya, kṛtvī́ V. gd. of √ kṛ›
            while after is not None and not self.meanings.reading(after).tags and id(after) in self.meanings.shared:
                after = self.meanings.shared[id(after)]
            origin, following = list(r.derivation), self.meanings.shared.get(id(w))
            while not origin and following is not None:       # ‹óṣa-dhi, óṣa-dhī, f. herb, plant [containing nourishment]›: said of both
                origin, following = list(self.meanings.reading(following).derivation), self.meanings.shared.get(id(following))
            own = self.classes.get((w.article.number, w.form)) or r.tags or (self.meanings.reading(after).tags if after else [])
            tags = list(dict.fromkeys([*own, *r.periods(), *(["lex"] if w.star else [])]))
            self.entries.append(Entry(w.article, w.place, w.page, w.form, list(m.senses), tags, [*m.notes], w, forms=list(r.forms), derivation=origin))
        self.by_key: dict[str, list[Entry]] = collections.defaultdict(list)
        for e in self.entries:
            self.by_key[key(e.form)].append(e)
        for e in self.entries:
            self.from_verb(e)
        self.units()
        self.split()
        self.entries.sort(key=lambda e: (order[e.article.number], e.place))
        self.bring_together()
        self.entries.sort(key=lambda e: (order[e.article.number], e.place))
        for e in self.entries:
            at = (e.article.number, e.form)
            e.inflected = e.inflected and not CLASSES & set(e.tags) or self.by_hand.get(at) == "∅" and bool(re.match(r"[123](?:st|nd|rd) person ", self.notes.get(at, "")))
            e.notes = list(dict.fromkeys(e.notes))
            if {"pp", "verb"} <= set(e.tags) and re.search("[tnṇṭ]a(?:-vat)?$", e.form):       # ‹bimb-ita, den. pp. reflected›
                e.tags.remove("verb")
            if e.verb is not None and not e.gloss:
                e.gloss = e.verb.gloss
            elif not e.gloss:
                classes = {c for s in e.senses for c in s.classes.split()}
                participle = {"pp", "participle"} & set(e.tags)
                if {"verb", "caus", "desiderative", "intensive", "denom"} & set(e.tags) and not (NOMINAL | {"pp", "participle", "ger", "inf"}) & {*e.tags, *classes}:
                    e.senses = [Sense(text, s.classes, s.found, s.star) for s, text in zip(e.senses, infinitives([s.text for s in e.senses]))]
                elif e.word is not None and re.search("(?:kṛ|bhū)$", e.word.form) and not NOMINAL & {*e.tags, *classes}:       # ‹ākulī-kṛ, confuse, dim›
                    pieces = [(s, x) for s in e.senses for x in re.split(r"; (?![^()]*\))", s.text)]
                    e.senses = [Sense(text, s.classes, s.found, s.star) for (s, _), text in zip(pieces, infinitives([x for _, x in pieces]))]
                    e.tags = ["verb", *(t for t in e.tags if t not in ("pp", "participle", "verb"))]
                e.gloss = written_out(e.senses, bool(participle and not participle & classes and NOMINAL & classes))
            if e.word is not None and e.word.part in ("m", "ṃ") and e.gloss and not CLASSES & set(e.tags) and not re.match("one should|done!", e.gloss):
                e.tags.insert(0, "adv")                # ‹-m, ac. without cause›: an accusative used as an adverb
            if e.word is not None and e.word.part in ("m", "ṃ", "tas", "taḥ") and (m := OTHER_CASES.match(e.gloss)):    # ‹-tas, -m, in. without reserve›
                e.gloss = e.gloss[m.end():]
                other = [c for c in m[1].split(", ") if c != "accusative"]
                if other:
                    e.notes.append("likewise " + ("" if other[0].startswith("at ") else "the ") + ", ".join(other))
            while m := next((m for m in ACCENT.finditer(e.gloss) if bare(m[2]) != m[2]), None):          # ‹a-marman, n. no vital spot; a. (án) invulnerable›
                sense = re.split("[;,(]", e.gloss[m.end():])[0] if m[3] else re.split("[;,)]", e.gloss[:m.start()])[-1]
                e.notes.append(f"accented {m[2]}" + (f" in the sense ‹{sense.strip()}›" if m.start() else ""))
                e.gloss = e.gloss[:m.start()] + (" " if m[1] and m[3] else "") + e.gloss[m.end():]
            while m := FEMININE.search(e.gloss):       # ‹(ī) going before›
                e.notes.append("feminine in -" + m[2].replace("-", ""))
                e.gloss = e.gloss[:m.start()] + (" " if m[1] and m[3] else "") + e.gloss[m.end():]
            for find, replace in self.meanings.gaps.get((e.article.number, e.form), ()):       # meanings that come from the article of the verb
                if find in e.gloss and (e.article.number, e.form, find) not in self.meanings.filled:
                    e.gloss = e.gloss.replace(find, replace, 1)
                    self.meanings.filled.add((e.article.number, e.form, find))
            e.gloss = re.sub(r"\s+(?=[,;)])", "", governed(apposition(e.gloss), e.tags)).strip(" ,;:")
        idle = [(*k, find) for k, pairs in self.meanings.gaps.items() for find, _ in pairs if (*k, find) not in self.meanings.filled]
        self.idle = idle

    def check(self) -> None:
        assert not self.idle, f"gaps.csv names gaps that are not there: {self.idle}"

    def split(self) -> None:
        """Make two entries of a verb and a noun that stand under one headword: ‹preṅkhola, 〈1.〉 den. swing, oscillate; 〈2.〉 a. swinging›."""
        entries = []
        for e in self.entries:
            if e.verb is not None or "verb" not in e.tags or not (NOMINAL | {"participle"}) & set(e.tags):
                entries.append(e)
                continue
            verb = [s for s in e.senses if "verb" in s.classes.split() and not (NOMINAL | {"participle", "pp"}) & set(s.classes.split())]
            rest = [s for s in e.senses if s not in verb]
            nominal = [t for t in e.tags if t not in VERBAL]
            if not verb or not rest:
                e.tags = [t for t in e.tags if t != "verb"] if not verb else [t for t in e.tags if t not in NOMINAL]
                entries.append(e)
                continue
            first = [replace(e, senses=verb, tags=["verb", "denom"] if "denom" in e.tags else ["verb"], notes=[*e.notes]),
                     replace(e, senses=rest, tags=nominal, notes=[*e.notes])]
            entries += first if e.senses[0] is verb[0] else first[::-1]
        self.entries = entries

    def bring_together(self) -> None:
        """Make one entry of a word that an article gives in two places: ‹m., ā, f. arm-pit; ā, f. enclosure›. Words that only
        look alike, such as ‹1. bhoga-vat›, ‹2. bhoga-vat›, stay apart."""
        entries, at = [], {}
        for e in self.entries:
            name = (e.article.number, e.form, tuple(t for t in e.tags if t in CLASSES))
            if e.verb is not None or "verb" in e.tags or (e.article.number, e.form) in TWO_WORDS or name not in at:
                at.setdefault(name, e)
                entries.append(e)
                continue
            first = at[name]
            had = bool(first.senses)
            first.senses += [s for s in e.senses if s.text not in [x.text for x in first.senses]]
            first.tags = list(dict.fromkeys([*first.tags, *e.tags]))
            first.of += [v for v in e.of if v not in first.of]
            kept = [n for n in (first.notes if had else []) + (e.notes if e.senses else [])]
            first.notes = kept if first.senses else [*first.notes, *e.notes]
            first.forms += [f for f in e.forms if f not in first.forms]
            first.derivation = first.derivation or e.derivation
        self.entries = entries

    # ------------------------------------------------------------------ forms of verbs

    def homonyms(self, e: Entry, number: str | None, root: str, hint: str) -> list[Verb]:
        """The verbs that ‹√ vas, dwell› and ‹√ 2. dā› may mean."""
        number = number or WHICH.get(e.article.number)
        keys = self.verbs.roots.get(rootname(root), [])
        if number:
            keys = [k for k in keys if self.verbs.articles[k].article.homonym == number] or keys
        elif hint and len(keys) > 1:
            keys = [k for k in keys if any(re.search(rf"\b{hint}\b", s.text) for s in self.verbs.by_article[k][0].senses)] or keys
        return [self.verbs.by_article[k][0] for k in keys]

    def parts(self, root: Verb) -> list[Verb]:
        return self.verbs.by_article[root.article.number, 0 if root.word is None else root.word.place]

    def unit(self, root: Verb, pre: tuple[str, ...], stem: str, kind: str) -> tuple[list[Verb], bool]:
        """The parts of an article that are this form of the verb, and whether they are the form itself and not only its verb."""
        mine = self.parts(root)
        same = [v for v in mine if v.unit.pre == pre and v.unit.stem == stem and v.unit.kind == kind and v.senses]
        if same:
            return same, bool(stem) or kind != "verb"
        return next(([v] for v in mine if v.unit.pre == pre and v.unit.stem == stem and v.unit.kind == "verb" and v.senses), []), False

    def from_verb(self, e: Entry) -> None:
        """Give ‹anu-jāta, pp. √ jan› and ‹á-vocat, 3 sg. aor. √ vac› the meaning that the article of the verb has."""
        number, form = e.article.number, e.word.form
        remarks = list(self.meanings.of(e.word).roots)
        if (number, form) not in self.by_hand:
            e.senses = [s for s in (self.without_root(s, remarks) for s in e.senses) if s is not None]
        named = self.notes.get((number, form))
        for remark in remarks:
            remark = re.sub(r"√ ?(\d)\.? ?(&|and)? ?√? ?(\d)\.? ?(?=[^\s\d,;:().&]+)([^\s,;:().&]+)", r"√ \1. \4 \2 √ \3. \4", remark)
            m = LABELLED.match(remark)
            roots = list(ROOTS.finditer(remark))
            if not roots:
                continue
            labels, pre = (m["labels"], m["pre"]) if m else ("", "")
            if labels.strip(" (").startswith(("with ", "See also")):         # ‹with √ bhū, appear›
                continue
            settled = False
            stem = next((long for tag, name, long in STEMS if tag in e.tags or name in labels or GRAMMAR_OF[name] in labels), "")
            kind = next((t for t in e.tags if t in ("pp", "ger", "participle", "inf")), "verb")
            if stem and not NOMINAL & set(e.tags[:1]) and stem not in e.tags:
                e.tags.append(stem)
            if kind == "pp" and form.endswith("-vat"):
                kind = "pp active"
            parts = re.split("[-‿]", form)
            own = next((got for n in range(len(parts) - 1, 0, -1) if (got := tuple(preverbs("".join(parts[:n]))))), ())
            way = tuple(x for part in pre.split("+") if part.strip() for x in preverbs(part.strip())) or own
            if kind == "verb" and not pre and own == ("ā",):                 # ‹ā-raik, aor. of √ ric›: the augment
                way = ()
            units = []                                 # of each root that is named: the same form, or else its verb
            for r in roots:
                verbs = self.homonyms(e, r["number"], r["root"], (r["hint"] or "").strip(" ,"))
                spelled = [u for v in verbs for u in self.parts(v) if u.senses and key(u.form) == key(form) and (not u.finite or u.unit.stem)]
                if spelled:                            # the article of the verb has this very word: units() brings the two together
                    e.of += spelled
                    settled = True
                    continue
                found = [(v, got) for v in verbs if (got := self.unit(v, way, stem, kind))[0]]
                found = ([x for x in found if x[1][1]] if stem or kind != "verb" else []) or found[:1]
                units += [(u, same) for _, (us, same) in found for u in us]
                e.of += [u for _, (us, _) in found for u in us] or verbs[:1]
            if (number, form) not in self.by_hand and not NOMINAL & set(e.tags[:1]):
                classes = " ".join(t for t in e.tags if t in ("pp", "participle", "ger"))
                own_senses, more = list(e.senses), []
                exact = [v for v, same in units if same]
                for v in exact or ([v for v, _ in units] if not own_senses and not settled else []):
                    senses = [Sense(s.text if exact and kind != "verb" else to(s.text), classes, s.found, s.star) for s in v.senses]
                    more += missing_from([*own_senses, *more], senses if exact else brief(senses))
                e.senses = [*more, *own_senses]
                e.inflected = e.inflected or kind == "verb" and not stem and not own_senses and not CLASSES & set(e.tags)
            if named is None and (note := self.grammar(e, labels, pre, [f"{r['number']}. {r['root'].lower()}" if r["number"] and sum(x["root"] == r["root"] for x in roots) > 1 else r["root"].lower() for r in roots])):
                e.notes.append(note)
        if named:
            e.notes.append(named)

    @staticmethod
    def without_root(s: Sense, remarks: list[str]) -> Sense | None:
        """A sense without the bracket that derives the word: ‹(from cs. of √ lal) caressing›, ‹decay (√ sraṃs)›, and without ‹of √ kṛ, do›."""
        text = s.text
        outside = re.sub(r"\([^()]*\)", "", text).strip()
        if "√" in outside and not outside.startswith(("containing", "with ")):
            remarks.append(text)
            return None
        for m in re.finditer(r" ?\(([^()]*√[^()]*)\),? ?", text):
            if not m[1].startswith("with "):
                remarks.append(m[1])
                text = text.replace(m[0], " ")
        text = text.strip(" ,")
        return Sense(text, s.classes, s.found, s.star) if text else None

    @staticmethod
    def grammar(e: Entry, labels: str, pre: str, roots: list[str]) -> str:
        """‹3 singular subjunctive aor. of› as ‹3rd person singular subjunctive aorist of √ vah›."""
        text = re.sub(r"\b(\d)(?:st|nd|rd)?\b\.?", lambda m: {"1": "1st", "2": "2nd", "3": "3rd"}.get(m[1], m[1]), labels)
        for short, long in GRAMMAR.items():
            text = re.sub(rf"(?<!\w){re.escape(short)}", f" {long} ", text)
        words = re.findall(r"[\w‿]+", text)
        known = {w for slot in SLOTS for w in slot}
        if [w for w in words if w not in known and w not in LITTLE]:
            text = re.sub(r"\s+", " ", re.sub(r"^\W*(?:see|v)\b", "", text)).strip(" ,&=.")
            return f"{text} {pre}√ {' and √ '.join(roots)}".strip()
        if "past" in words or "pp" in e.tags and "participle" not in words:
            words += ["past", "participle"]
        finite = any(w in words for w in ("1st", "2nd", "3rd"))
        for tag in e.tags:
            if tag in FROM_TAG and FROM_TAG[tag] not in words and not (finite and tag in ("participle", "ger", "inf")):
                words.append(FROM_TAG[tag])
        if "pp" in e.tags and e.form.endswith("-vat"):
            words.append("active")
        if NOMINAL & set(e.tags[:1]) and "pp" not in e.tags:
            words = [w for w in words if w not in ("participle", "passive", "past")] if "participle" not in e.tags else words
        out = []
        for slot in SLOTS:
            here = [w for w in slot if w in words]
            if slot[0] == "1st" and here:
                out.append(" and ".join(here) + " person")
            elif here:
                out.append(" and ".join(here))
        lead = "from the " if NOMINAL & set(e.tags[:1]) and out else ""
        return f"{lead}{' '.join(out)} of {pre}√ {' and √ '.join(roots)}" if out else f"{'from' if lead or NOMINAL & set(e.tags[:1]) else 'see'} {pre}√ {' and √ '.join(roots)}"

    # ------------------------------------------------------------------ verbs

    def units(self) -> None:
        for (number, place), mine in self.verbs.by_article.items():
            for v in mine:
                if v.word is None and v is mine[0] and not v.senses and not v.target:
                    continue
                if not v.senses:
                    continue
                twin = next((e for e in self.by_key.get(key(v.form), ()) if e.verb is None and set(SAME.get(v.unit.kind, ())) & set(e.tags) and not ("pass" in e.tags and "fut" in e.tags)), None) if not v.finite else None
                if twin is None and not v.finite:      # ‹ut-tabh-ita, √ stabh› without a label
                    twin = next((e for e in self.by_key.get(key(v.form), ()) if e.verb is None and any(x.article.number == number for x in e.of)), None)
                if twin is None and v.unit.stem:       # ‹cikit-sa, des. of √ cit›
                    twin = next((e for e in self.by_key.get(key(v.form), ()) if e.verb is None and v.unit.stem.split()[0] in e.tags and any(x.article.number == number for x in e.of)), None)
                if twin is not None:
                    at = next((i for i, s in enumerate(twin.senses) if not ({"pp", "participle", "ger", "adv"} & set(s.classes.split()))), len(twin.senses)) if any(s.classes for s in twin.senses) else len(twin.senses)
                    classes = next((s.classes for s in twin.senses if {"pp", "participle", "ger", "adv"} & set(s.classes.split())), {"pp": "pp", "pp active": "participle", "ger": "ger", "adverb": "adv"}.get(v.unit.kind, "participle") if not v.finite else "")
                    twin.senses[at:at] = missing_from(twin.senses, v.senses, classes)
                    twin.tags = list(dict.fromkeys([*twin.tags, *v.tags]))
                    if v not in twin.of:
                        twin.of.append(v)
                    continue
                by_hand = self.notes.get((number, v.form))
                self.entries.append(Entry(v.article, v.unit.place, v.unit.page, v.form, v.senses, v.tags, [*v.notes, *([by_hand] if by_hand else []), *v.reading.forms], v.word if v.word is not None else None, v))
