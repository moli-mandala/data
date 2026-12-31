"""Find the word that ‹see X›, ‹i.q. X›, ‹f. of X› or ‹id.› names, and the meaning printed there."""
from __future__ import annotations

import collections
import re
import unicodedata as ud
from dataclasses import dataclass

from definitions import BESIDE, SAME, plain
from lemmas import Form
from nagari import RAISED
from parse import Article, expand_rest


def reference_key(value: str) -> str:
    """A word as the DSAL text may have it in a reference: later raised vowels are not reliable there."""
    out = []
    for word in ud.normalize("NFD", value.lower()).strip(" .,;:").split():
        first = RAISED.search(word)
        out.append(word if not first else word[:first.end()] + RAISED.sub("*", word[first.end():]))
    return " ".join(out)


@dataclass
class Target:
    roman: str
    number: str = ""
    mark: str = ""
    printed: str = ""                # with the numbers of all the words of one spelling: ‹shē̃kh 1 and 2›


def targets(value: str) -> list[Target]:
    """``shē̃kh 1 and 2`` or ``gö̃ḍ, gā̃ḍay``: every word that one reference names."""
    out = []
    for part in re.split(r"\s*,\s*(?=\D)|\s+(?:and|or)\s+(?=\D)", value.strip(" .,;:")):
        mark = re.match(r"\s*(-{1,2})(?=\S)", part)
        part = part[mark.end():] if mark else part
        numbered = re.fullmatch(r"(.*?\D)\s*(\d+)(?:\s*(?:,|and|or|&)\s*\d+)*", part.strip())
        word, number = (numbered[1], numbered[2]) if numbered else (part, "")
        if re.search(r"[^\W\d_]", word):
            out.append(Target(word.strip(" .,;:"), number, mark[1] if mark else "", part.strip(" .,;:")))
    return out


@dataclass
class Place:
    article: Article
    number: int                      # which node
    form: Form
    inflected: bool = False


CONSONANTS = [("ʦh", "c"), ("ʦ", "c"), ("ts", "c"), ("ch", "c"), ("j", "z"), ("sh", "s"), ("ṣ", "s"), ("ś", "s"), ("ph", "p"), ("f", "p"), ("q", "k"), ("x", "k"),
              ("v", ""), ("w", ""), ("y", ""), ("h", "")]


def skeleton(value: str) -> str:
    """Consonants alone, blind to aspiration, glides and the ways of writing a nasal."""
    value = ud.normalize("NFD", value.lower())
    value = re.sub(r"[\u0300-\u036f]", lambda m: "~" if m[0] == "\u0303" else "", value.replace("n\u0303", "n"))
    for old, new in CONSONANTS:
        value = value.replace(old, new)
    value = re.sub(r"~(?=[^aeiou]|$)", "n", value).replace("~", "n")
    value = re.sub(r"[^bcdgjklmnprstzʦ]", "", value)
    value = re.sub(r"[nm](?=[bcdgjkpstz])", "", value)
    return re.sub(r"(.)\1", r"\1", value)


def bare_key(value: str) -> str:
    """Letters alone: ‹chönch› and ‹chö̃ch› are one word to a reader who follows a reference, ‹vānur› and ‹wānur› too."""
    value = RAISED.sub("", ud.normalize("NFD", value.lower()).replace("m\u0303", "m").replace("v", "w"))
    value = re.sub(r"([aeiou][\u0300-\u036f]*)\u0303([\u0300-\u036f]*)(?=[cʦjzṭḍtdkgpbs])", r"\1\2n", value)
    return "".join(c for c in value if c.isalpha() and not ud.combining(c))


# What goes on from the word named: i.q. ‹x›, but only in poetry; esp. of a horse
GOES_ON = re.compile(r"but |also |\(also\) |especially |as subst\.|\(in Kāshmīrī\) |\(usually|used familiarly in addressing ")


# References without a number to a word that has several entries: the entry that is meant.  ‹nau› and ‹nav› are the word for
# new and not the ceremony, ‹shĕ-› is six and not a king, ‹mǖnthᵘ̈rᵘ̈› is said to be the same as ‹mö̃thᵃr 2›
MEANT = {(618, 8): "2", (665, 1): "2", (868, 14): "2", (582, 23): "2"}


class References:
    """Finds the word that ‹see X›, ‹i.q. X› or ‹f. of X› names."""

    def __init__(self, articles: list[Article]):
        self.articles = [article for article in articles if article.nodes]
        self.order = {article.key: n for n, article in enumerate(self.articles)}
        self.places: dict[str, list[Place]] = collections.defaultdict(list)
        self.loose: dict[str, list[Place]] = collections.defaultdict(list)
        self.bare: dict[str, list[Place]] = collections.defaultdict(list)
        self.senses: dict[tuple[str, int], Sense] = {}
        self.printed: dict[str, set[str]] = {}                    # article -> its words, in Roman and in Persian letters
        for article in articles:
            self.printed[article.key] = {reference_key(f.roman) for node in article.nodes for f in node.forms + node.inflections} | {
                word for _, word in (article.nodes[0].entry.persian if article.nodes else [])}
            for number, node in enumerate(article.nodes):
                for form, bent in [(f, False) for f in node.forms] + [(f, True) for f in node.inflections]:
                    place = Place(article, number, form, bent)
                    self.places[reference_key(form.roman)].append(place)
                    self.loose[re.sub(r"[\s-]", "", reference_key(form.roman))].append(place)
                    self.bare[bare_key(form.roman)].append(place)

    def ranked(self, found: list[Place], target: Target, article: Article, number: int) -> list[Place]:
        """The best first; of several entries with one spelling the one that prints the very word that refers to it."""
        found = [p for p in found if (p.article.key, p.number) != (article.key, number)]
        meant = target.number or MEANT.get((article.page, article.ordinal), "")
        if meant:
            found = [p for p in found if meant in re.findall(r"\d+", p.form.number)] or found
        node = article.nodes[number]
        own = {reference_key(f.roman) for f in node.forms} | {word for _, word in node.entry.persian}
        return sorted(found, key=lambda p: (bool(number) and p.article is not article, p.inflected, p.number > 0, not own & self.printed[p.article.key],
                                            not p.article.nodes[p.number].meaning.gloss,
                                            abs(self.order[p.article.key] - self.order[article.key]) if p.number else 0))

    def spelled(self, target: Target, article: Article, number: int) -> str:
        """The word referred to, written out: ‹naba-grᵒ› under -grañ, ‹dᵃha-˚› under -golᵘ, ‹kȧnḍⁱ-pⁱ› for ‹kȧnḍⁱ-pᵒ›."""
        own = article.nodes[number].forms[:1]
        value = ud.normalize("NFD", target.roman)
        if own:
            value = re.sub(r"-[˚ᵒ]?$", lambda m: "-" + re.split(r"[- ]", own[0].roman)[-1], value)
        value = re.sub(r"(?<=-)([^\W\d_aeiou][\u0300-\u036f]*(?:h)?)[ᵃᵉⁱᵒᵘ][\u0300-\u036f]*$", "\\1ᵒ", value)
        form = Form(ud.normalize("NFC", value))
        expand_rest(form, article.nodes[0].forms + [Form(w) for f in own for w in re.split(r"[- ]", f.roman) if len(w) > 1])
        return form.roman

    def find(self, target: Target, article: Article, number: int, page: int = 0) -> Place | None:
        if target.mark:                                       # ‹-wakth›, above or below in the same article
            for n, node in enumerate(article.nodes):
                for form, full in zip(node.entry.forms, node.forms):
                    if n != number and form.mark == target.mark and reference_key(form.roman) == reference_key(target.roman):
                        return Place(article, n, full)
            for n, node in enumerate(article.nodes):          # ‹-kinⁱ› for ‹mihrböniyĕ-kinⁱ›, printed in full
                for form in node.forms:
                    if n != number and re.split(r"[\s-]", form.roman, maxsplit=1)[1:] and form.roman.endswith(target.mark.replace("--", " ") + target.roman):
                        return Place(article, n, form)
        value = self.spelled(target, article, number)
        key, near, bare = reference_key(value), re.sub(r"[\s-]", "", reference_key(value)), bare_key(value)
        found = self.places.get(key) or self.loose.get(near) or []
        found = self.ranked(found, target, article, number)
        if found:
            return found[0]
        # not in this spelling: in the same article, on the page named, or the only word so spelled
        alike = self.ranked(self.bare.get(bare, []) if len(bare) > 1 else [], target, article, number)
        for one in alike:
            if one.article is article or (page and abs(one.article.page - page) <= 1):
                return one
        homes = {(p.article.key, p.number) for p in alike if not p.inflected} or {(p.article.key, p.number) for p in alike}
        if not homes and target.roman.endswith("-"):          # ‹candan-›, incorr. for ‹ʦandan-›
            return self.find(Target(target.roman.rstrip("-"), target.number, target.mark), article, number, page)
        return alike[0] if len(homes) == 1 else None

    def under(self, article: Article, number: int, heading: str) -> Place | None:
        """‹wach ʦᵒ›, s.v. ‹wach 1›: the same phrase in the article named, not the article's own word."""
        own = article.nodes[number].forms[:1]
        for one in targets(heading):
            home = self.find(one, article, number)
            if not home or not own:
                continue
            wanted = bare_key(own[0].roman)
            for n, node in enumerate(home.article.nodes):
                for form in node.forms:
                    if (home.article is not article or n != number) and bare_key(form.roman) == wanted:
                        return Place(home.article, n, form)
        return None

    def found_in(self, target: Target, within: str, article: Article, number: int, page: int = 0) -> Place | None:
        """``see ‹na kē̃h› under ‹na kū̃h›``: first in the article named, then anywhere."""
        if within:
            wanted = bare_key(self.spelled(target, article, number))
            home = next(filter(None, (self.find(x, article, number) for x in targets(within))), None)
            for n, other in enumerate(home.article.nodes if home else []):
                for form in other.forms:
                    if (home.article is not article or n != number) and bare_key(form.roman) == wanted:
                        return Place(home.article, n, form)
        return self.find(target, article, number, page)

    def beside(self, article: Article, number: int, step: int) -> Place | None:
        """The lemma printed just before or after this one."""
        other = number + step
        if 0 <= other < len(article.nodes):
            forms = article.nodes[other].forms
            return Place(article, other, forms[0]) if forms else None
        place = self.order[article.key] + step
        if not 0 <= place < len(self.articles):
            return None
        article = self.articles[place]
        number = 0
        return Place(article, number, article.nodes[number].forms[0]) if article.nodes[number].forms else None

    def named(self, article: Article, number: int) -> tuple[str, Place | None, str]:
        """How this lemma points to another one, the lemma, and the reference as printed."""
        node = article.nodes[number]
        meaning = node.meaning
        text = plain(node.entry.definition)
        place = re.search(r"\bpp?\. ?(\d+)", text)
        page = int(place[1]) if place else 0
        if meaning.relation:
            what, target = meaning.relation
            if re.match(BESIDE, target):
                return what, self.beside(article, number, -1 if re.search(r"preceding|foregoing", target) else 1), target
            for one in targets(target):
                return what, self.find(one, article, number, page), target
        near = re.match(r"\W*(?:see|i\.q\.|the same as)?\s*(?:the )?(preceding|foregoing|last|ab\.?|following|next|bel\.?)\b", text)
        if near and all(how.startswith(("cf", "opp")) for how, *_ in meaning.crosses):
            step = -1 if re.match(r"(?:preceding|foregoing|last|ab)", near[1]) else 1
            return "see", self.beside(article, number, step), near[0]
        for how, target, within in meaning.crosses:
            if how.startswith(("cf", "opp")):
                continue
            if not target:
                return "s.v.", self.under(article, number, within), "s.v. " + within
            for one in targets(target):
                return how, self.found_in(one, within, article, number, page), target
        if page and node.forms:                               # ‹kañi-phürᵘ̈›, p. 461 b, l. 28, q.v.
            own = node.forms[0]
            return "page", self.find(Target(own.roman, own.number), article, number, page), place[0]
        return "", None, ""

    def sense(self, article: Article, number: int, trail: tuple = ()) -> Sense:
        key = (article.key, number)
        if key in self.senses:
            return self.senses[key]
        node = article.nodes[number]
        own = node.meaning.gloss
        same = "id." in node.entry.labels
        if key in trail or len(trail) > 8:
            return Sense("", "circular")
        if same:
            place = self.beside(article, number, -1)
            while place and "id." in (before := place.article.nodes[place.number]).entry.labels and before.meaning.gloss.startswith("but "):
                place = self.beside(place.article, place.number, -1)        # ‹ʦala biñ›, id., but …, after ‹ʦala bā›, id., but …
            base = self.sense(place.article, place.number, trail + (key,)) if place else Sense("", "none")
            joiner = " " if re.match(r"(?:\(|of\b|or\b|to\b|in\b|for\b|with\b)", own) else "; " if own.startswith("also") else ", "
            result = Sense(joiner.join(filter(None, (base.gloss, own))), "id.", place)
        elif SAME in own:                                     # 'food-smarting', id.
            place = self.beside(article, number, -1) if number else None
            base = self.sense(place.article, place.number, trail + (key,)) if place else Sense("", "none")
            result = Sense(own.replace(SAME, base.gloss or "the same"), "own")
        elif GOES_ON.match(own) and (named := self.named(article, number))[1]:
            how, place, printed = named
            base = self.sense(place.article, place.number, trail + (key,))
            result = Sense("; ".join(filter(None, (base.gloss, own))), how, place, printed)
        elif own:
            result = Sense(own, "own")
        else:
            how, place, printed = self.named(article, number)
            base = self.sense(place.article, place.number, trail + (key,)) if place else Sense("", "none")
            result = Sense(base.gloss, how or "none", place, printed)
        if not trail:
            self.senses[key] = result
        return result


@dataclass
class Sense:
    """A definition and where it was found."""
    gloss: str
    how: str                         # own, id., i.q., see, sg. dat. of …, none
    place: Place | None = None
    printed: str = ""
