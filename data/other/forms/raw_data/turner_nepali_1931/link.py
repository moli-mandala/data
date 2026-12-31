"""Decide where each Nepali word belongs, from CDIAL and from Turner's own bracket.

1. CDIAL prints this Nepali word: its placing is taken over (Turner's later judgement). Where CDIAL
   lists the word under more than one entry, the others are kept as second choices. CDIAL also lists
   loans among the inherited words, often without a remark, so a word that the bracket calls a loan
   is borrowed, from the lender's word if that stands under the same entry.
2. The bracket opens with a Sanskrit word that is a CDIAL headword: the word continues it.
3. The bracket calls the word a loan: it is borrowed from the lender's word, if CDIAL prints that, or
   else from the Sanskrit word behind it. ``loanword`` and ``loan:<language>`` are set either way.
4. The bracket derives the word from other Nepali words: it hangs on those.

Claims with "perhaps", "probably" or "?" are recorded in the audit and not used. ``editorial.csv``
overrides rules 1 to 3: "etymon" holds a CDIAL number or the permanent ID of a lender's word, several
of them joined by "|" (the first is preferred) or by "+" (the parts of a compound), or "none"; in
front of a number, "inherited" says that the word is no loan although the bracket calls it one, and
"formed" that it is derived from the Sanskrit word. "loan" names the lender ("unknown" if it is left
open) where only the end of the bracket ("N. X, with ṛ, is lw.") or CDIAL's text ("N. X ← H.") calls
the word a loan.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import origin
from match import Cdial, Match, shares, spelling
from model import Article, Book, marks

LENDERS = {"Hindi": "H", "Punjabi": "P", "Bengali": "B", "Bihari": "Bi", "Kumaoni": "Ku"}
FOREIGN = {"Persian", "Arabic", "English", "Portuguese", "French", "Turkish", "Turkic", "Tibetan", "Chinese", "Munda"}
FORM_TAGS = (("redup", "reduplicated"), ("caus", "caus"), ("pass", "pass"), ("diminutive", "diminutive"), ("cmpd", "compound"),
             ("emph", "emph"), ("jingle", "echo"))


@dataclass
class Link:
    parent: str = ""                                     # a CDIAL entry, or the lender's word (f_…)
    kind: str = ""                                       # reflex or borrowed
    others: list[tuple[str, str]] = field(default_factory=list)     # second choices: (parent, kind)
    parents: list[str] = field(default_factory=list)     # entry keys of the words it is formed from
    formed: list[Article] = field(default_factory=list)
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


class Linker:
    def __init__(self, book: Book, cdial: Cdial, convert):
        self.book, self.cdial, self.convert = book, cdial, convert
        self.under = {word.ident: word.parent for words in cdial.words.values() for word in words}
        self.spelled = {}                                # article → the headwords that say "v." this article
        for article in book.articles:
            if article.kind == "see":
                for main, forms in book.mains(article):
                    if not forms:
                        self.spelled.setdefault(main, []).append(article.head)

    def same_word(self, article: Article, meaning: str, named: str) -> Match:
        """CDIAL's placing of the headword, else of one of its other spellings."""
        first = None
        others = [form for form, variant in self.book.alternates(article) if "emph" not in variant["labels"]]
        for form in dict.fromkeys((article.head, *others, *self.spelled.get(article, ()))):
            if form.startswith("-") or form.endswith("-"):
                continue
            match = self.cdial.same_word(self.convert(form), meaning, named)
            if match.parent:
                if form != article.head:
                    match.rule += f", as {form}"
                return match
            first = first or (match if match.rule else None)
        return first or Match()

    def link(self, article: Article, meaning: str) -> Link:
        link = Link()
        claims = [c for bracket in article.brackets for c in origin.claims(bracket)]
        if not claims:
            claims = [c for extra in article.addenda for bracket in extra.brackets for c in origin.claims(bracket)]
        plain = [c for c in claims if not c.hedged]
        for claim in claims:
            if claim.hedged:
                link.remarks.append(f"doubtful in the book: {claim.text}")
        inherited = next((c for c in plain if c.kind == "inherited"), None)
        loan = next((c for c in plain if c.kind == "loan"), None)
        if inherited and loan:                           # the one that stands first
            inherited, loan = (inherited, None) if plain.index(inherited) < plain.index(loan) else (None, loan)
        lender_named = self.book.decision(article, "loan")
        if lender_named:
            names = [] if lender_named == "unknown" else lender_named.split("|")
            inherited, loan = None, origin.Claim("loan", languages=names, forms=[""], text=f"loan, from {' or '.join(names) or 'an unknown source'}")
        formed = [c for c in plain if c.kind == "formed"]
        for claim in plain:
            if claim.kind == "sound word":
                link.tags.append("echo" if claim.how.startswith("jingle") else "onomatopoeia")
        for claim in formed:
            link.tags += [tag for sign, tag in FORM_TAGS if sign in claim.how]

        named = self._etymon(inherited, meaning) if inherited else Match()
        same = self.same_word(article, meaning, named.parent)
        fixed = self.book.decision(article, "etymon") or ""
        lender = Match()
        if loan:
            lender = self._lender(article, loan, meaning)
        if fixed == "none":
            link.rule = "no link, decided by hand"
        elif "+" in fixed or fixed.startswith("formed "):
            link.parents, link.rule = [f"id:{ident}" for ident in fixed.removeprefix("formed ").split("+")], "decided by hand"
        elif fixed:
            (link.parent, link.kind), *link.others = [self._chosen(article, choice, loan) for choice in fixed.split("|")]
            link.rule = "decided by hand"
        elif same.parent:
            link.parent, link.kind, link.rule, link.rejected = same.parent, same.kind, same.rule, same.rejected
            link.others = same.others
            if loan and same.kind == "reflex":
                link.kind, link.rule = "borrowed", f"{same.rule}; a loan, as the book says"
                link.others = [(ident, "borrowed") for ident, _ in same.others]
                if lender.parent and self.root(lender.parent) == self.root(same.parent):
                    link.parent = lender.parent
        elif inherited:
            link.parent, link.kind, link.rule, link.rejected = named.parent, named.kind, named.rule, named.rejected
            if named.parent and not self._fits(named.parent, meaning, inherited.gloss):
                link.doubt = f"{inherited.forms} '{inherited.gloss}'"
        elif loan:
            link.parent, link.kind, link.rule, link.rejected = lender.parent, lender.kind and "borrowed", lender.rule, lender.rejected
            if lender.parent and not lender.parent.startswith("f_") and not self._fits(lender.parent, meaning, loan.gloss):
                link.doubt = f"{loan.forms} '{loan.gloss}'"
        elif same.rule:
            link.rule, link.rejected = same.rule, same.rejected
        if link.kind == "borrowed" or (loan and not link.parent):
            link.tags += ["loanword", *(f"loan:{name}" for name in (loan.languages if loan else ()))]
        elif loan:
            link.remarks.append(f"inherited after all, as CDIAL has it; the book calls it a loan: {loan.text}")
        for match, claim in ((named, inherited), (lender, loan)):
            if link.parent and match.parent and self.root(match.parent) != self.root(link.parent):
                link.remarks.append(f"the book names {match.parent} here: {claim.text}")

        if not link.parent and not link.parents:
            self._formed(article, meaning, formed, plain, link)
        link.tags = list(dict.fromkeys(link.tags))
        return link

    def root(self, ident: str) -> str:
        """The CDIAL article that an entry, a numbered form or a lender's word belongs to."""
        return self.under.get(ident, ident).split("-")[0]

    def _chosen(self, article: Article, choice: str, loan) -> tuple[str, str]:
        """An entry chosen by hand and how the word hangs on it: as stated, as the book says, or as CDIAL has it."""
        if choice.startswith("inherited "):
            return choice.removeprefix("inherited "), "reflex"
        if loan or choice.startswith("f_"):
            return choice, "borrowed"
        return choice, next((word.kind for word in self.cdial_words(article) if word.parent == choice), "reflex")

    def cdial_words(self, article: Article) -> list:
        """CDIAL's Nepali words of the same spelling as the headword or one of its alternates."""
        forms = [article.head, *(form for form, _ in self.book.alternates(article))]
        return [w for form in forms for w in self.cdial.words.get((self.cdial.language, spelling(self.convert(form))), ())]

    def _etymon(self, claim: origin.Claim, meaning: str) -> Match:
        return self.cdial.etymon(claim.forms, meaning, claim.gloss) if claim.forms else Match()

    def _fits(self, ident: str, meaning: str, gloss: str) -> bool:
        head = self.cdial.head.get(ident)
        return self.cdial.supports(ident, meaning) or bool(gloss and head and shares(gloss, head.gloss))

    def _lender(self, article: Article, claim: origin.Claim, meaning: str) -> Match:
        """The word that a loan was taken from: the lender's own, or the Sanskrit word behind it."""
        if claim.compared or not claim.languages:
            return Match(rule="loan whose source the book leaves open: only tagged")
        if claim.compound:
            return Match(rule="loan of a compound: only tagged")
        if claim.languages[0] == "Sanskrit":
            own = re.sub("w", "v", article.head)
            match = self.cdial.etymon([own if form == "" else form for form in claim.forms], meaning, claim.gloss)
        else:
            match = Match()
            word = article.head if claim.forms in ([], [""]) else claim.forms[0].split(" ")[0]
            for language in claim.languages:             # lw. EH. or Bi. {kerā}
                if language in LENDERS and not FOREIGN & set(claim.languages) and not match.parent:
                    match = self.cdial.donor(LENDERS[language], self.convert(word), f"{meaning}; {claim.gloss}")
            if not match.parent and claim.older:
                behind = self.cdial.etymon(claim.older, meaning, claim.gloss)
                behind.rule = f"through {claim.languages[0]}: {behind.rule}"
                behind.rejected += match.rejected
                match = behind
        return match

    def _formed(self, article: Article, meaning: str, formed: list, plain: list, link: Link) -> None:
        for claim in formed:
            if not claim.forms:
                continue
            found = [self.book.word(form, but=article) for form in claim.forms]
            found = [self._closest(words, meaning) for words in found]
            members = found if claim.compound else found[:1]          # der. {thān} or {thānu}: the first
            missing = [form for form, words in zip(claim.forms, members) if len(words) != 1]
            if missing:
                link.remarks.append(f"not found as one headword: {', '.join(missing)}")
            if missing and "cmpd" not in claim.how:                   # der. {ek} and {thar}: at least the first
                members = members[:1]
            if members and all(len(words) == 1 for words in members):
                link.formed = list(dict.fromkeys(words[0] for words in members))
                link.rule = f"{claim.how} {', '.join(claim.forms)}"
                return
        for claim in plain:
            if claim.kind == "formed from Sanskrit":
                match = self._etymon(claim, meaning)
                if match.parent and self._fits(match.parent, meaning, claim.gloss):
                    link.parents, link.rule = [f"id:{match.parent}"], f"formed from a CDIAL headword: {claim.how}"
                    return
                link.rejected += match.rejected

    def _closest(self, words: list[Article], meaning: str) -> list[Article]:
        """Of several homonyms, the one whose meaning has a word in common."""
        if len(words) > 1:
            closer = [a for a in words if shares(meaning, "; ".join(a.record["senses"]))]
            return closer if len(closer) == 1 else words
        return words
