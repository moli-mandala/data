"""Decide where each Pali word belongs, from CDIAL and from the dictionary's own bracket.

1. CDIAL prints this Pali word with this meaning: its placing is taken over, a loan as a loan. Where CDIAL lists the
   word under more than one entry, the others are kept as second choices.
2. The bracket names a Vedic or Sanskrit word as the same word, and CDIAL has exactly one such headword that fits the
   meaning: the word continues it.
3. The bracket builds the word from other Pali words: it hangs on those that have an article.

A form that hangs on another word ("Caus. of", "aor. of", another spelling) goes to an entry of its own where CDIAL
prints that very form with this meaning under another number: vaḍḍheti under vardháyati, vaḍḍhati under vardhatē.

Claims with "perhaps", "probably", "?" or an alternative are recorded in the audit and not used. ``editorial.csv``
overrides the rules: its field "link" holds a CDIAL number ("borrowed" in front of it for a loan, "borrowed?" for a
doubtful one), several of them joined by "|", the first being preferred, "formed" and the places of the articles it is
formed from ("5.5:agghāpeti" is a form in the article 5.5), "parts" (only the third rule applies), or "none". "link vaḍḍheti" is the same for a form inside the article.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import origin
from labels import read_label
from match import Cdial, Match, shares, spelling
from model import Article, Book

PREFIXES = {                                             # the part of a bracket → the article that treats it
    "a": (1, 2), "an": (1, 2), "ana": (30, 30), "ā": (93, 1), "su": (715, 1), "du": (324, 12), "dus": (324, 12), "dur": (324, 12), "duh": (324, 12),
    "sa": (655, 9), "saŋ": (655, 11), "ni": (351, 12), "nis": (351, 12), "nir": (351, 12), "vi": (611, 11), "ud": (132, 19), "ut": (132, 19), "u": (132, 19),
    "o": (162, 13), "ava": (80, 7), "ati": (18, 1), "adhi": (27, 11), "anu": (34, 1), "abhi": (62, 1), "apa": (50, 15), "api": (54, 19), "upa": (138, 14),
    "sa^1^": (655, 10), "sa^2^": (655, 9), "du^1^": (324, 12), "du^2^": (324, 13),       # not the numbers of the headwords
    "pa": (378, 17), "para": (419, 1), "parā": (420, 9), "pari": (421, 10), "pali": (440, 28), "paṭi": (391, 11), "pati": (405, 24), "na": (344, 2),
}


@dataclass
class Link:
    parent: str = ""                                     # a CDIAL entry
    kind: str = ""                                       # reflex or borrowed
    others: list[tuple[str, str]] = field(default_factory=list)     # second choices: (parent, kind)
    formed: list[Article] = field(default_factory=list)  # the articles of the words it is formed from
    through: dict[str, str] = field(default_factory=dict)  # Entry_Key of such an article → the form in it that is meant
    tags: list[str] = field(default_factory=list)
    rule: str = ""
    rejected: list[str] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)
    doubt: str = ""                                      # for review: the meanings have no word in common

    @property
    def sidecar(self) -> bool:
        """Whether the etymology sidecar has to hold the link: a parent without a number, several parents, or a loan
        from a numbered form inside an article (13574-2), which the build would drop from ``Borrowed_From_Key``."""
        return self.parent.startswith("f_") or bool(self.others) or (self.kind == "borrowed" and "-" in self.parent)


def older_forms(word: str, head: str) -> str:
    """A Sanskrit word in this dictionary's spelling, brought to the usual one: "śankha" → śaṅkha, "aŋśa" → aṃśa."""
    word = word.strip(" {}()") or head
    word = re.sub("n(?=[kg])", "ṅ", word.replace("ŋ", "ṃ"))
    return re.sub(r"\^\d\^", "", word)


class Linker:
    def __init__(self, book: Book, cdial: Cdial, convert):
        self.book, self.cdial, self.convert = book, cdial, convert
        self.glosses: dict[Article, str] = {}            # article → its meaning, filled in by the rows
        self.places: dict[Article, str] = {}             # article → number of the CDIAL entry that it belongs to
        self.spelled: dict[Article, list[str]] = {}      # article → the headwords of the articles that point to it as a spelling
        for article in book.articles:
            if article.relation.kind == "variant":
                self.spelled.setdefault(article.relation.targets[0], []).append(article.head)

    # ------------------------------------------------------------------ the three sources of a link

    def same_word(self, article: Article, meaning: str, named: str = "") -> Match:
        """CDIAL's placing of the headword, else of one of its other spellings."""
        first = None
        forms = [*(form.text for form in article.heading.forms), *self.spelled.get(article, ())]
        forms += [re.sub("ar$", "ā", form) for form in forms if form.endswith("ar")]           # bhātar: CDIAL has bhātā
        for form in dict.fromkeys(forms):
            if re.search("[˚-]", form.strip("˚-")) or form.startswith(("˚", "-")):
                continue
            match = self.cdial.same_word(self.convert(form.strip("˚-")), meaning, named)
            if match.parent:
                if form != article.head:
                    match.rule += f", as {form}"
                return match
            first = first or (match if match.rule else None)
        return first or Match()

    def claims(self, article: Article) -> list[origin.Claim]:
        """What the bracket says; "(1) …", "(2) …" belong to single senses and are left out."""
        return [claim for bracket in article.heading.origin if not re.match(r"\(\d\) ", bracket) for claim in origin.claims(bracket)]

    def named(self, article: Article, claim: origin.Claim, meaning: str) -> Match:
        forms = [older_forms(word, article.head.strip("˚-")) for word in claim.words]
        forms += [re.sub("ar$", "ṛ", form) for form in forms if form.endswith("ar")]           # bhrātar: CDIAL has bhrā́tr̥
        starred = claim.how.startswith("*") or any(word.startswith("*") for word in claim.words)
        return self.cdial.etymon(["*" + form.lstrip("*") if starred else form for form in forms], meaning)

    def formed(self, article: Article, claim: origin.Claim, meaning: str) -> tuple[list[Article], list[str]]:
        """(the articles of all parts, the parts that are not exactly one article). Endings are no parts."""
        found, missing = [], []
        bare = [re.sub(r"\^\d\^", "", word).strip(" ˚-*") for word in claim.words]
        parts = [n for n, word in enumerate(bare) if claim.kind != "parts" or n == 0 or word not in origin.ENDINGS]
        for n in parts:
            text, first = claim.words[n].strip(), claim.kind == "parts" and n < parts[-1]
            if bare[n] in origin.NEIGHBOUR:
                found.append(self.book.neighbour(article, origin.NEIGHBOUR[bare[n]]))
            elif first and text.strip("˚-") in PREFIXES:
                found.append(self.book.by_place[PREFIXES[text.strip("˚-")]])
            elif text.startswith("{") or claim.kind == "parts" and not first and text.endswith("˚"):
                missing.append(text)
            elif len(articles := self._articles(text, article, meaning, n < len(bare) - 1)) == 1:
                found += articles
            else:
                missing.append(text)
        if claim.kind == "parts" and not missing and all(one.place in PREFIXES.values() for one in found):
            missing.append(claim.text)                   # paṭi+i
        return list(dict.fromkeys(found)), missing

    def _articles(self, word: str, article: Article, meaning: str, first: bool = False) -> list[Article]:
        """The article of a Pali word; of several homonyms the one whose meaning has a word in common. The first part of
        a compound can have its article under "ti˚"."""
        named = [*self.book.find(word, article), *(self.book.find(word.strip("˚-") + "˚", article) if first and "^" not in word else ())]
        articles = [one for one in dict.fromkeys(named) if not one.relation.kind.startswith("left out")]
        exact = [one for one in articles if word.lower().strip("˚-*") == one.head.strip("˚-") or "^" in word]
        articles = exact or articles
        if len(articles) > 1:
            closer = [one for one in articles if shares(meaning, self.glosses[one])]
            articles = closer if len(closer) == 1 else articles
        return articles

    # ------------------------------------------------------------------ the decision

    def link(self, article: Article, meaning: str) -> Link:
        link = Link()
        claims = self.claims(article)
        plain = [claim for claim in claims if not claim.doubtful]
        link.remarks += [f"doubtful in the book: {claim.text}" for claim in claims if claim.doubtful]
        if self.hangs(article) and not self.book.decision(article, "link"):
            base = article.relation.targets[0]
            if apart := self.apart(article.heading.forms[0].text, (meaning, self.glosses[base]), self.place(base)):
                return apart
            link.rule = f"hangs on {base.key}"
            return link
        older = next((claim for claim in plain if claim.kind == "older"), None)
        named = self.named(article, older, meaning) if older else Match()
        same = self.same_word(article, meaning, named.parent)
        fixed = self.book.decision(article, "link") or ""
        if fixed == "none":
            link.rule = "no link, decided by hand"
            return link
        if fixed.startswith("formed "):
            link.rule = "decided by hand"
            for part in fixed.split()[1:]:               # "5.5:agghāpeti" is the form agghāpeti in the article 5.5
                place, _, form = part.partition(":")
                link.formed.append(self.book.by_place[tuple(map(int, place.split(".")))])
                if form:
                    link.through[link.formed[-1].key] = form
            return link
        if fixed == "parts":                             # the Sanskrit word named is a comparison only
            named = same = Match()
        elif fixed:
            self._decided(link, fixed, [form.text for form in article.heading.forms])
        if link.parent:
            pass
        elif same.parent:
            link.parent, link.kind, link.rule, link.rejected, link.others = same.parent, same.kind, same.rule, same.rejected, same.others
        elif named.parent:
            link.parent, link.kind, link.rule, link.rejected = named.parent, named.kind, named.rule, named.rejected
            if not self.cdial.supports(named.parent, meaning):
                link.doubt = f"{', '.join(older.words)}: {self.cdial.head[named.parent].gloss}"
        else:
            link.rule = same.rule or named.rule
            link.rejected = [*same.rejected, *named.rejected]
        if link.kind == "borrowed":
            link.tags[:0] = ["loanword", "loan:Sanskrit"]
        if link.parent:
            if named.parent and self.root(named.parent) not in {self.root(link.parent), *(self.root(parent) for parent, _ in link.others)}:
                link.remarks.append(f"the book names the word of CDIAL {named.parent}: {older.text}")
            return link
        for claim in plain:                              # no older word: the Pali words that it is made of
            if claim.kind in ("parts", "formed"):
                found, missing = self.formed(article, claim, meaning)
                if missing:
                    link.remarks.append(f"not exactly one article: {', '.join(missing)}")
                elif found:
                    link.formed = found
                    link.rule = f"{claim.how} {', '.join(claim.words)}".strip()
                    break
        return link

    @staticmethod
    def root(ident: str) -> str:
        return ident.split("-")[0]

    @staticmethod
    def hangs(article: Article) -> bool:
        """Whether the article is only a form or a spelling of another word."""
        relation = article.relation
        return bool(relation.kind == "variant" or relation.kind == "inflected" and relation.targets and not read_label(relation.label).derived)

    def place(self, article: Article, seen: tuple = ()) -> str:
        """The number of the CDIAL entry that an article belongs to, directly or through the word it hangs on."""
        if article in seen:
            return ""
        if article not in self.places:
            link = self.link(article, self.glosses[article])
            self.places[article] = self.root(link.parent)
            if not link.parent and self.hangs(article):
                self.places[article] = self.place(article.relation.targets[0], (*seen, article))
        return self.places[article]

    def apart(self, word: str, meanings: tuple[str, ...], base: str, decided: str = "") -> Link | None:
        """The entry of a form that CDIAL lists under another number than its headword's (``base``). ``meanings`` are those
        of the form and of the headword. A word that CDIAL prints without a meaning needs an entry that fits."""
        link = Link(rule="CDIAL lists this form apart from its headword")
        if decided:
            self._decided(link, decided, [word])
        else:
            words = self.cdial.words.get((self.cdial.language, spelling(self.convert(word.strip("˚-")))), ())
            for meaning in meanings:
                fitting = [one for one in words if meaning and (shares(meaning, one.gloss) if one.gloss else self.cdial.supports(one.parent, meaning))]
                if fitting:
                    break
            else:
                return None
            if base in {self.root(one.parent) for one in fitting}:
                return None
            (link.parent, link.kind), *link.others = dict.fromkeys((one.parent, one.kind) for one in fitting)
        if link.kind == "borrowed":
            link.tags[:0] = ["loanword", "loan:Sanskrit"]
        return link

    def _decided(self, link: Link, decision: str, forms: list[str]) -> None:
        """An entry chosen by hand and how the word hangs on it: a loan where the decision or CDIAL says so."""
        chosen = []
        for choice in decision.split("|"):
            loan, _, number = choice.rpartition(" ")
            if number not in self.cdial.head:
                raise SystemExit(f"editorial.csv: CDIAL has no main entry {number} ({forms[0]})")
            words = [word for form in forms for word in self.cdial.words.get((self.cdial.language, spelling(self.convert(form.strip("˚-")))), ())]
            kind = next((word.kind for word in words if word.parent == number), "reflex")
            chosen.append((number, "borrowed" if loan else kind))
            if loan.endswith("?"):
                link.tags.append("uncertain")
        (link.parent, link.kind), *link.others = chosen
        link.rule = "decided by hand"
