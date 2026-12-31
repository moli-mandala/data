"""Decide where each word belongs. The first of these that applies counts:

1. DEDR has the word: it goes to that entry (dravidian.py).
2. The Lexicon calls it a corruption or dialect form of another word, or only says "See X" without an
   origin, and X is spelled alike: a variant of X. The Lexicon also says "See X" for synonyms.
3. The Lexicon derives it from words of its own: it hangs on those, a compound on all its members if
   each of them is known, else on the first.
4. The Lexicon derives it as a whole from a foreign word: a loan. It is linked to the Sanskrit word if
   that is a headword of Turner's dictionary (CDIAL).

What the Lexicon calls probable or only compares ("cf.") is no link; the audit lists it. Often it does
not say which homonym it means. Then it is the one with the same meaning, or the one that homonyms.csv
names for this etymon; if neither helps, there is no link.
"""

from __future__ import annotations

import csv
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import senses as meanings
from book import Article, Book, parts, skeleton, table
from dravidian import Dedr
from match import NUMBERS, Cdial, Match, content, sanskrit
from origin import Claim, Term
from senses import Senses

LENDERS = {  # languages of the book → names of donors in tags
    "Old Kannada": "Kannada", "Anglo-Indian": "English", "Arabic, Urdu": "Urdu", "Sinhala": "Sinhalese",
}
FORMED = {"caus": "caus", "redupl": "reduplicated", "fem": "f", "neg": "neg", "pl": "pl", "sing": "sg", "imp": "impv", "dim": "diminutive",
          "hon": "honorific", "pple": "participle", "masc": "m", "voc": "voc", "obl": "obl", "intens": "intensive"}
_SUFFIX = re.compile(r"\b(?:suff|neg|term|part|ending|pl|fem|masc|sing)\b")
OVER = 4  # how much meaning a word with another ending must share to be preferred
_SHORT = str.maketrans("āīūēō", "aiueo")
_ENDING = re.compile("(?:[aiu]?[mṉr]|ai|[aāiīuūō])$")
_NUMERAL = re.compile(rf"^(?:the )?(?:numeral |number |figure )?(\d+|{'|'.join(NUMBERS)})\b(?:$|,|;| used| \()")
_EUROPE = {"English", "Portuguese", "French", "Dutch", "Latin", "Greek", "Spanish", "Italian", "German"}
_INITIAL = {"ṭ": "t", "ṟ": "t", "ṇ": "n", "ṉ": "n"}  # muḷ-ṭāḷ, naṟ-ṟamiḻ, kaṇ-ṇīr, poṉ-ṉakar


@dataclass
class Link:
    number: str = ""  # an entry of DEDR
    variant: Article | None = None
    parents: list[Article] = field(default_factory=list)
    borrowed: str = ""  # an entry of CDIAL
    donor: str = ""  # the language a loan comes from
    tags: list[str] = field(default_factory=list)
    rule: str = ""
    left: list[str] = field(default_factory=list)  # for the audit: other candidates, and what stays open


def distance(a: str, b: str) -> int:
    before = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (x != y)))
        before = row
    return before[-1]


def likeness(a: str, b: str) -> float:
    x, y = skeleton(a), skeleton(b)
    return 1 - distance(x, y) / max(len(x), len(y), 1)


def joined(words: list[str]) -> str:
    """The members of a Sanskrit compound as one word: ēka + anta → ēkānta."""
    whole = words[0]
    for word in words[1:]:
        whole = whole[:-1] + "ā" + word[1:] if whole[-1:] in "aā" and word[:1] in "aā" else whole + word
    return whole


def loose(word: str) -> str:
    """A Sanskrit word without what its spellings differ in: alaṃkāra and alaṅkāra, karman and karma, puttra and putra."""
    word = re.sub(r"[ṃṅñṇnm](?=[kgcjṭḍtdpbšsṣh])", "ṃ", word)
    word = re.sub(r"([^aeiou])\1", r"\1", word)
    return re.sub("n$", "", word).translate(_SHORT) if len(word) > 3 else word


def alike(a: Article, b: Article) -> bool:
    """Whether two headwords are spellings of one word. Compounds that share a member must be alike in the rest."""
    if likeness(a.plain, b.plain) < .6:
        return False
    one, other = parts(a.head.roman), parts(b.head.roman)
    while len(one) > 1 and len(other) > 1 and skeleton(one[0]) == skeleton(other[0]):
        one, other = one[1:], other[1:]
    return likeness("".join(one), "".join(other)) >= .5


_NONE = Term("foreign", "")


def family(language: str) -> str:
    """The old languages of India, the European ones, and all others."""
    return "old" if language in ("", "Sanskrit", "Prakrit", "Pali") else "Europe" if language in _EUROPE else "other"


def begins(piece: str, word: str) -> bool:
    """Whether a member of a compound is the beginning of a word, all but its ending: kāla- of kālam."""
    stem = _ENDING.sub("", word)
    return piece == word or len(stem) > 1 and bool(re.match(re.escape(stem) + "(?:[aāiīuūeēoō]|$)", piece))


def _stems(source: Term, after: list[Claim]) -> list[str]:
    """The stem that the book gives with a form: "_kartā_ nom. of _kartṛ_", "_himavān_ nom. sing. of _himavat_"."""
    named = re.findall(r"\b(?:nom|loc|imp)\.? of\.? _([^_]+)_", source.note)
    return named + [c.terms[0].text for c in after[:1] if c.sign in ("sing", "pl", "masc", "imp") and c.terms and c.terms[0].kind == "foreign"]


def beside(repository: Path) -> dict[str, set[str]]:
    """The Sanskrit words that CDIAL prints in the head of an entry beside the headword: vartikā in 11359 várti."""
    found = defaultdict(set)
    with open(repository / "data/cdial/params.csv", encoding="utf8", newline="") as handle:
        for number, _, _, text, *_ in csv.reader(handle):
            first, *sections = re.split(r"(?<=[ >])(\d+)\. (?=<b>)", text)
            for ident, part in [(number, first), *zip((f"{number}-{n}" for n in sections[::2]), sections[1::2])]:
                for word in re.findall("<[ib]>([^<]+)</[ib]>", part.split("[")[0]):
                    word = word.strip(" ,-")
                    if len(word) > 3 and word[0] not in "*°√" and " " not in word:
                        found[sanskrit(word)].add(ident)
    return found


class Linker:
    def __init__(self, book: Book, senses: Senses, dedr: Dedr, cdial: Cdial, repository: Path):
        self.book, self.senses, self.dedr, self.cdial = book, senses, dedr, cdial
        self.meaning = {a.place: "; ".join(f"{s.text} {s.literal}" for s in senses.full(a)) for a in book.articles}
        self.words = {place: content(text)[0] for place, text in self.meaning.items()}
        self.numeral = {a.place: {NUMBERS.get(n, n) for s in senses.full(a) for n in _NUMERAL.findall(s.text)} for a in book.articles}
        count = Counter(w for words in self.words.values() for w in words)
        self.weight = {w: math.log(len(book.articles) / n) for w, n in count.items()}
        self.number = {a.place: dedr.entry(a) for a in book.articles}
        self.from_sanskrit: dict[str, list[Article]] = defaultdict(list)  # Sanskrit word → its Tamil forms
        self.nearly: dict[str, list[Article]] = defaultdict(list)  # the same by a rougher spelling
        self.perhaps: dict[str, list[Article]] = defaultdict(list)  # those that the book only compares or calls probable
        self.origin: dict[tuple[str, tuple[int, int]], Term] = {}  # the same word as the book writes it there
        for a in book.articles:
            for claim in a.claims:  # ñāṉam < Prakrit ñāna < jñāna
                if claim.sign != "<" or claim.more or not claim.terms or any(t.kind != "foreign" for t in claim.terms):
                    break
                word = joined([sanskrit(t.text) for t in claim.terms])
                self.nearly[loose(word)].append(a)
                self.origin.setdefault((loose(word), a.place), claim.terms[0])
                if len(claim.terms) == 1:
                    self.from_sanskrit[word].append(a)
                    self.origin[word, a.place] = claim.terms[0]
            first = self.claim(a)
            if first and first.sign in ("prob", "cf") and not first.more and len(first.terms) == 1 and first.terms[0].kind == "foreign":
                word = sanskrit(first.terms[0].text)
                self.perhaps[word].append(a)
                self.origin.setdefault((word, a.place), first.terms[0])
        self.beside = beside(repository)
        with open(repository / "cldf/merges.csv", encoding="utf8", newline="") as handle:
            self.merged = dict(list(csv.reader(handle))[1:])  # numbers of CDIAL's Addenda → the entry they belong to
        self.read = {(int(row["page"]), int(row["entry"])): row["cdial"] for row in table("loans.csv")}  # loans decided by reading
        self.usual, self.chosen = {}, {}  # etymon → the homonym meant; (article, etymon) → the same for one word
        for row in table("homonyms.csv"):
            to = self.book.by_place[int(row["to_page"]), int(row["to_entry"])] if row["to_page"] else None
            if row["page"]:
                self.chosen[int(row["page"]), int(row["entry"]), row["word"]] = to
            else:
                self.usual[row["word"]] = to

    @staticmethod
    def key(word: str) -> str:
        """An etymon as homonyms.csv writes it: without the hyphens inside, but with that of a verb root."""
        return re.sub("-(?=.)", "", word)

    @staticmethod
    def claim(a: Article) -> Claim | None:
        """The first statement of the origin note that names a word."""
        return next((c for c in a.claims if c.terms), None)

    # ------------------------------------------------------------ finding the word that is meant

    def named(self, word: str, a: Article) -> list[Article]:
        """The articles that a Tamil etymon names. The Supplement derives its words from those of the main work."""
        number, verb, spelling = meanings.name(word)
        for part in (False, True):
            found = [x for x in self.book.by_tamil.get((part, spelling), ())
                     if x is not a and x.verb == verb and (not number or x.head.number == number)]
            if found:
                return found
        return []

    def shared(self, a: Article, b: Article) -> float:
        """How much two meanings have in common."""
        weights: dict[str, float] = {}  # "serpent" and "serpents" count once, a number only if b is its name
        for w in self.words[a.place] & self.words[b.place]:
            if not w.isdigit() or w in self.numeral[b.place]:
                weights[w[:5]] = max(self.weight[w], weights.get(w[:5], 0))
        return sum(weights.values())

    def choose(self, a: Article, found: list[Article], word: str) -> Article | None:
        word = self.key(word)
        if (*a.place, word) in self.chosen:
            return self.chosen[*a.place, word]
        if len(found) < 2:
            return found[0] if found else None
        scores = sorted(((self.shared(a, x), -i) for i, x in enumerate(found)), reverse=True)
        best = found[-scores[0][1]]
        if scores[0][0] >= 4 and scores[0][0] >= 1.6 * scores[1][0]:
            return best
        if word in self.usual:
            return self.usual[word]
        numbers = {self.number[x.place][0] for x in found}
        return best if len(numbers) == 1 and numbers != {""} else None  # one word in several articles, as intransitive and transitive

    # ------------------------------------------------------------ members of a derivation

    def members(self, a: Article, claim: Claim, link: Link) -> list[Article]:
        """The articles of the words that this one is formed from: all of them, or only the first."""
        terms = [t for t in claim.terms if not _SUFFIX.search(t.note) or t is claim.terms[0]]
        pieces = parts(a.head.roman)
        first = self.member(a, terms[0], pieces[0], False)
        if not first:
            link.left.append(f"not one article: {terms[0].text}")
            return []
        rest: list[Article | None] = []
        for i, term in enumerate(terms[1:], 2):
            last = i == len(terms) and not claim.more
            rest.append(self.member(a, term, pieces[-1] if last else "", a.verb and last))
        if claim.more and len(pieces) > len(terms):
            rest.append(self.remainder(a, pieces[len(terms):]))
        if all(rest):
            return list(dict.fromkeys([first, *rest]))
        return [first]

    def member(self, a: Article, term: Term, piece: str, conjugated: bool) -> Article | None:
        if term.doubtful:
            return None
        if term.kind == "tamil":
            found = self.named(term.text, a)
            if conjugated:
                found = [x for x in found if x.head.ending == a.head.ending] or found
            return self.choose(a, found, term.text)
        if term.kind == "foreign" and piece:  # the Tamil form of a Sanskrit member
            word = sanskrit(term.text)
            key = self.key(f"{word}={piece}")
            if (*a.place, key) in self.chosen:
                return self.chosen[*a.place, key]
            if key in self.usual:
                return self.usual[key]
            if word[-1:] == "a" and word + "n" in self.from_sanskrit and not any(x.supplement <= a.supplement for x in self.from_sanskrit.get(word, ())):
                word += "n"  # rāja for rājan
            exact = word in self.from_sanskrit or len(word) < 5
            found = self.kindred(a, term, *((word, self.from_sanskrit) if exact else (loose(word), self.nearly)))
            main = [x for x in found if x.supplement <= a.supplement]
            if not any(begins(piece, x.plain) for x in main):
                main = [x for x in self.kindred(a, term, word, self.perhaps) if x.supplement <= a.supplement and re.fullmatch(re.escape(piece) + "[mṉ]?", x.plain)] or main
            chosen = None
            for spelled, forms in ((piece, main), (piece, found), (a.plain if a.plain.startswith(piece) else "", found)):
                chosen = chosen or self.nominative(a, spelled, forms, key, term.text[:1].isupper() and "id." not in term.note)
            usual = self.usual.get(f"{word}=")  # the word itself rather than others of its stem: cuttam, not cuttaṉ
            if usual and (not chosen or _ENDING.sub("", chosen.plain) == _ENDING.sub("", usual.plain)):
                return usual
            return chosen or (self.choose(a, main, key) if exact or len(word) > 6 else None)
        return None

    def kindred(self, a: Article, term: Term, word: str, among: dict[str, list[Article]]) -> list[Article]:
        """The articles that come from a foreign word of the same language."""
        return [x for x in among.get(word, ()) if x is not a and not x.verb and family(self.origin[word, x.place].language) == family(term.language)]

    def nominative(self, a: Article, piece: str, found: list[Article], key: str, name: bool = False) -> Article | None:
        """The word that a member belongs to: kālam for kāla-, tulai for tulā-, itam for the first half of itōpatēcam."""
        usual = "ai" if key.split("=")[0].endswith("ā") else "m"  # sabhā is capai, kāla kālam
        forms = defaultdict(lambda: defaultdict(list))  # how near a spelling is → how likely its ending → articles
        for x in found:
            stem = _ENDING.sub("", x.plain)
            ending = x.plain[len(stem):]
            rank = -1 if x.plain == piece and not piece.endswith("a") else 0 if ending.endswith(usual) else 1 if ending[-1:] in ("m", "ṉ") else 3 if ending.endswith("r") else 2
            if begins(piece, x.plain):
                forms[0, x.supplement, -len(piece if rank < 0 else stem)][rank].append(x)
            elif piece and (likeness(piece, x.plain) >= .6 or likeness(piece, stem) >= .75):
                forms[1, x.supplement, -round(likeness(piece, x.plain), 1)][rank].append(x)
        if not forms:
            return None
        nearest = forms[min(forms)]  # articles that differ only in the ending
        if name:  # Kīcaka is not kīcaka 'bamboo'
            word = key.split("=")[0]
            nearest = {r: names for r, group in nearest.items() if (names := [x for x in group if self.origin.get((word, x.place), _NONE).text[:1].isupper()])} or nearest
        rank = min(nearest)
        first = self.choose(a, nearest[rank], key)
        others = [x for r, group in nearest.items() if r > rank >= 0 for x in group]
        best = max(others, key=lambda x: self.shared(a, x), default=None)
        if best and self.shared(a, best) >= max(OVER, 1.6 * max(self.shared(a, x) for x in nearest[rank])):
            return best
        return first

    def remainder(self, a: Article, pieces: list[str]) -> Article | None:
        """The last member of a compound that the book leaves out ("< ‹இடுப்பு› +."): the rest of the headword."""
        whole = "".join(pieces)
        for word in dict.fromkeys((whole, _INITIAL.get(whole[0], whole[0]) + whole[1:])):
            found = [x for x in self.by_plain.get(word, ()) if x is not a and x.verb == a.verb and (a.supplement or not x.supplement)]
            if a.verb:
                found = [x for x in found if x.head.ending == a.head.ending]
            if found:
                return self.choose(a, found, "+" + word + "-" * a.verb)
        return None

    @property
    def by_plain(self) -> dict[str, list[Article]]:
        if not hasattr(self, "_plain"):
            self._plain = defaultdict(list)
            for a in self.book.articles:
                self._plain[a.plain].append(a)
        return self._plain

    # ------------------------------------------------------------ the link

    def links(self) -> dict[tuple[int, int], Link]:
        """The links of all articles, without circles."""
        out = {a.place: self.link(a) for a in self.book.articles}
        done: set[tuple[int, int]] = set()
        for start in out:
            path = [start]
            while path[-1] not in done:
                link = out[path[-1]]
                above = [x.place for x in ([link.variant] if link.variant else link.parents) if x.place not in done]
                if not above:
                    done.add(path.pop())
                    if not path:
                        break
                elif above[0] in path:
                    self.cut([out[p] for p in path[path.index(above[0]):]], path[path.index(above[0]):])
                    path = [start]
                else:
                    path.append(above[0])
        return out

    def cut(self, circle: list[Link], places: list[tuple[int, int]]) -> None:
        """Open a circle: kaṇṇi² stands for aḻu-kaṇṇi, so that is not made from it. "See X" counts least, then the second member of a
        compound, which the book does not name."""
        above = places[1:] + places[:1]
        for link in circle:
            if link.rule == "see, alike":
                link.left.append(f"see {link.variant}")
                link.variant, link.rule = None, ""
                return
        for link, place in zip(circle, above):
            if not link.variant and link.parents[0].place != place:
                link.parents = [x for x in link.parents if x.place != place]
                return
        link = circle[-1]
        link.left.append(f"{link.rule} {link.variant or link.parents[0]}, which is derived from this word")
        link.variant, link.parents, link.rule = None, [], ""

    def link(self, a: Article) -> Link:
        out = Link()
        out.number, others = self.number[a.place]
        out.left += [f"DEDR {f.number}: {f.gloss}" for f in others if f.good]
        claim = self.claim(a)
        if any(c.sign == "onom" or any("onom" in t.note for t in c.terms) for c in a.claims):
            out.tags.append("onomatopoeia")
        if claim and claim.sign in FORMED:
            out.tags.append(FORMED[claim.sign])
        if out.number:
            out.rule = "DEDR"
            return out
        own = self.senses.own[a.place].senses
        target = own[0].target if own and not own[0].text else None
        if claim and claim.sign in meanings.VARIANT and not claim.rivals:
            term = claim.terms[0]
            if term.kind == "tamil" and not term.doubtful:
                main = target if target and target in self.senses.find(term.text, a) else self.choose(a, self.senses.find(term.text, a), term.text)
                if main:
                    out.variant, out.rule = main, claim.sign
                    return out
            out.left.append(f"variant of {claim}")
        elif not claim and target and len(own) == 1:
            if alike(a, target):
                out.variant, out.rule = target, "see, alike"
                return out
            out.left.append(f"see {target}")
        elif claim and not claim.rivals and (claim.sign == "<" or claim.sign in FORMED):
            term = claim.terms[0]
            whole = len(claim.terms) == 1 and not claim.more
            if term.kind in ("foreign", "english") and whole and claim.sign == "<" and not term.doubtful:
                self.loan(a, claim, out)
            elif not term.doubtful:
                out.parents = self.members(a, claim, out)
                out.rule = claim.sign if out.parents else ""
        elif claim:
            out.left.append(str(claim))
        return out

    def loan(self, a: Article, claim: Claim, out: Link) -> None:
        term = claim.terms[0]
        out.donor = LENDERS.get(term.language, term.language.split(", ")[0]) or "Sanskrit"
        out.tags += ["loanword", f"loan:{out.donor.replace(' ', '')}"]
        out.rule = "loan"
        after = a.claims[a.claims.index(claim) + 1:]
        source = next((c.terms[0] for c in [claim, *after] if c.sign == "<" and c.terms and c.terms[0].kind == "foreign" and not c.terms[0].language
                       and len(c.terms) == 1 and not c.terms[0].doubtful), None)
        if source:
            meaning, word = self.meaning[a.place], source.text
            for word in (source.text, *_stems(source, after)):
                found = self.cdial.etymon([word.replace("š", "ś").replace("Š", "ś")], meaning)
                if found.parent or found.rejected:
                    break
            if a.place in self.read:
                out.borrowed = self.read[a.place]
                if not out.borrowed:
                    out.left.append("CDIAL's headword of this form is another word")
            elif found.parent and self.trusted(word, meaning, found):
                out.borrowed = found.parent
            elif found.parent or found.rejected:
                chosen = [self.cdial._show(self.cdial.head[found.parent])] if found.parent else []
                out.left.append(f"CDIAL has other words of this form: {'; '.join(chosen + found.rejected)}")
            if not out.borrowed and a.place not in self.read:
                inside = [n for n in self.beside.get(sanskrit(source.text.replace("š", "ś")), ()) if n in self.cdial.head and self.cdial.supports(n, meaning)]
                if len(inside) == 1:
                    out.borrowed = inside[0]
            out.borrowed = self.merged.get(out.borrowed, out.borrowed)
            out.borrowed = re.sub(r"-\d+x$", "", out.borrowed)  # the build cannot name a section like 113-3x, only its entry

    def trusted(self, etymon: str, meaning: str, found: Match) -> bool:
        """Whether the headword is the word that is meant. The meaning must agree unless there is no doubt about the form."""
        head = self.cdial.head[found.parent]
        if self.cdial.supports(head.ident, meaning):
            return True
        same = re.findall("[śṣs]", unicodedata.normalize("NFC", head.form.casefold())) == re.findall("[śṣs]", etymon.casefold().replace("š", "ś"))
        return same and not found.rejected and not head.form.startswith("*") and len(etymon) > 2
