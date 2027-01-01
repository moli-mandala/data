"""The words of the dictionary, the references between them, their meanings, and which of them get a row of their own.

A ``Word`` is a headword with its other spellings, or a word inside an article. A cross-reference takes the meaning of the
word that it names. A word that the book prints twice gets one row.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import NamedTuple

import labels
import relations
from book import Book, key, loose_key
from letters import compose
from likeness import alike, likeness, ratio, respelled, shares
from meaning import Meaning, of_a_woman, read_meaning, senses
from parse import Article, Form, Item, Section

NUMBER_AND_GENDER = {"f", "m", "pl", "sg"}
ALSO = {"noun": "n.", "adjective": "a.", "adverb": "adv.", "conjunction": "conj.", "pronoun": "pro."}
NO_MEANING = ("cp", "opp", "seealso", "correl")                # references that give a word no meaning


@dataclass(eq=False)
class Word:
    article: Article
    number: int                                                # 0 = the headword, else its place in the article
    text: str                                                  # in Bengali letters, with the headword in place of ~
    homonym: str = ""
    is_phrase: bool = False
    forms: list[Form] = field(default_factory=list)            # its spellings, the first one first
    items: list[Item] = field(default_factory=list)
    inflected_from: Word | None = None                         # "fem. X the hen"
    row_of: Word | None = None                                 # the word whose row stands for this one too
    names_several: bool = False                                # a reference to several articles that all print the word
    also_under: list[Article] = field(default_factory=list)    # other articles that list it

    @property
    def sections(self) -> list[Section]:
        return [section for item in self.items for section in item.sections]

    @property
    def place(self) -> str:
        return f"p{self.article.page}:e{self.article.number}"

    @property
    def key(self) -> str:
        return self.place + (f":sub:{self.number}" if self.number else "")

    @property
    def order(self) -> tuple[int, int, int]:
        return self.article.page, self.article.number, self.number

    def settled(self) -> Word:
        """The word whose row stands for this one."""
        word = self
        for _ in range(9):
            word = word.row_of or word
        return word


class Target(NamedTuple):
    """What a reference leads to. ``label`` is that of an inflected form: "fem"."""

    word: Word
    form: Form
    label: str = ""


class Named(NamedTuple):
    """One word that a reference names, in Bengali letters, with the words that it can mean."""

    name: str
    targets: list[Target]
    is_inside: bool = False                                    # "X see A", and X stands in the article A


class Link(NamedTuple):
    relation: str
    kind: str
    named: list[Named]
    section: Section
    word_class: str = ""


class Variant(NamedTuple):
    """The word of which another one is a variant or an inflected form."""

    target: Target
    relation: str
    kind: str
    name: str
    inside: Target | None = None                               # "X see Y": the X in the article of Y


class Sense(NamedTuple):
    gloss: str
    classes: list[str]                                         # tags of the word class and the inflection
    labels: list[str]                                          # tags of the register


def unique(items) -> list:
    return list(dict.fromkeys(items))


class Words:
    def __init__(self, book: Book, decisions: list[dict[str, str]] = ()):
        self.book = book
        self.words: list[Word] = []
        self.of: dict[Article, list[Word]] = {}
        self.spelled: dict[str, list[tuple[Word, Form]]] = {}              # spelling → words
        self.inflected: dict[str, list[tuple[Word, str, Form]]] = {}       # spelling → (word, label, its inflected form)
        self.remarks: dict[Article, list[str]] = defaultdict(list)
        self.decisions = {(f"p{d['page']}:e{d['entry']}", compose(d["word"]), d["field"]): compose(d["value"]) for d in decisions}
        self.decided = {place for place, _, _ in self.decisions}
        self.used: set[tuple[str, str, str]] = set()
        self._read: dict[int, Meaning] = {}
        self._senses: dict[tuple, Sense] = {}
        self._standing: dict[Word, list[str]] = {}
        for article in book.articles:
            self.take_apart(article)
        self.near = defaultdict(list)
        for spelling, found in self.spelled.items():
            self.near[loose_key(spelling)] += found
        self.also: dict[str, list[tuple[Word, Section, str]]] = {}         # "… (also X)": spelling → the meaning
        self.class_of: dict[Word, list[str]] = {}              # the word classes that do not stand beside the word itself
        book.spell_alike(self.inflections())
        self.spell()
        self.class_of = {word: self.meaning(word).classes for word in self.words if not self.classes(word) or word.place in self.decided}
        self.spell()

    # ------------------------------------------------------------ the words of an article

    def full(self, word: Word, text: str | Form) -> str:
        return self.book.full(word.article, text if isinstance(text, str) else text.text)

    def texts(self, word: Word) -> list[str]:
        return [self.full(word, form) for form in word.forms]

    def take_apart(self, article: Article) -> None:
        """Items with the same word belong together. An item is a phrase if all its forms have a blank."""
        words, seen, n = [], {}, 0
        for j, item in enumerate(article.items):
            self.join_parts(article, item)
            single = [form for form in item.forms if j == 0 or " " not in self.book.full(article, form.text)]
            first = (single or item.forms)[0]
            text, is_phrase = self.book.full(article, first.text), not single
            word = seen.get((text, first.homonym))
            if word is None and not first.homonym:
                word = seen.get((text, article.items[0].forms[0].homonym))
            if word is None or word.is_phrase != is_phrase:
                n += j > 0
                word = Word(article, n, text, first.homonym, is_phrase)
                gender = j and item.sections and re.fullmatch(r"(?:fem|masc|mas|fem\. n)\.?", item.sections[0].word_class.strip())
                if (item.inflects or gender) and self.decide(word, "stand") != "word":
                    named = (self.decide(word, "base") or "").split("@")[0]                    # decided by hand: not the last one
                    word.inflected_from = next((w for w in reversed(words) if not w.is_phrase and not w.inflected_from
                                                and named in ("", w.text)), None)
                words.append(word)
            word.items.append(item)
            for form in item.forms:
                text = self.book.full(article, form.text)
                if not any(self.full(word, f) == text and f.homonym == form.homonym for f in word.forms):
                    word.forms.append(form)
                seen.setdefault((text, form.homonym), word)
        for i, word in enumerate(words):                       # a feminine after a phrase belongs to the word before the phrase
            before = next((w for w in reversed(words[:i]) if not w.is_phrase and not w.inflected_from), None)
            if word.is_phrase and word.number and before:
                for section in word.sections:
                    single = [(label, forms) for label, forms in section.inflected if not any(" " in form.text for form in forms)]
                    before.sections[-1].inflected += single
                    section.inflected = [pair for pair in section.inflected if pair not in single]
        self.of[article] = words
        self.words += words
        for word in words:
            for form in word.forms:
                self.spelled.setdefault(key(self.full(word, form)), []).append((word, form))
            for section in word.sections:
                for label, forms in section.inflected:
                    for form in forms:
                        self.inflected.setdefault(key(self.full(word, form)), []).append((word, label, form))

    def join_parts(self, article: Article, item: Item) -> None:
        """A sentence with a comma is one phrase, not two: "ঘুঘু দেখেছ, ফাঁদ দেখনি"."""
        whole = item.forms[:1]
        for form in item.forms[1:]:
            decided = f"p{article.page}:e{article.number}", self.book.full(article, form.text), "stand"
            if self.decisions.get(decided) == "part":
                self.used.add(decided)
                whole[-1].text += f", {form.text}"
            else:
                whole.append(form)
        item.forms = whole

    def inflections(self) -> Iterator[tuple[Article, str, Article, str]]:
        """(article, inflected form, article, the word it belongs to) in the whole book, for the roman spelling"""
        def nearest(word: Word, text: str) -> str:
            """The spelling of a word that has the longest beginning in common with the inflected form."""
            def common(form: Form) -> int:
                pairs = list(zip(self.full(word, form), text))
                return next((i for i, (a, b) in enumerate(pairs) if a != b), len(pairs))
            return max(word.forms, key=common).text

        for word in self.words:
            if word.inflected_from:
                yield word.article, word.forms[0].text, word.inflected_from.article, nearest(word.inflected_from, word.text)
            for section in word.sections:
                for _, forms in section.inflected:
                    for form in forms:
                        yield word.article, form.text, word.article, nearest(word, self.full(word, form))
                for reference in section.references:
                    if relations.kind(relations.mend(reference.relation)) == "infl":
                        paired = len(reference.forms) == len(word.forms)
                        for i, form in enumerate(word.forms):
                            yield word.article, form.text, word.article, reference.forms[i if paired else 0].text

    def spell(self) -> None:
        """Teach the book the spelling of all words. The meanings name Bengali words in roman letters, so they are read again."""
        while self.book.learn(self.spellings()):               # compounds of compounds need a second round
            pass
        self._read.clear()
        self._senses.clear()
        self.also = defaultdict(list)
        for word in self.words:
            for section in word.sections:
                for sense, text in self.also_named(word, section):
                    self.also[key(self.full(word, text))].append((word, section, sense))

    def is_adjective(self, word: Word) -> bool | None:
        classes = set(self.class_of.get(word) or self.classes(word))
        return True if "adj" in classes else False if classes & {"noun", "verb"} else None

    def classes(self, word: Word) -> set[str]:
        return {tag for section in word.sections for tag in labels.class_tags(section.word_class)}

    def spellings(self) -> dict[str, set[str]]:
        found = defaultdict(set)
        for word in self.words:
            for i, form in enumerate(word.forms):
                text = self.full(word, form)
                if not re.search(r"[\s-]", text):
                    found[text].add(self.roman(word, form.text, self.is_adjective(word), word.number == 0 and i == 0))
        return found

    def roman(self, word: Word, text: str, adjective: bool | None, is_head: bool) -> str:
        """The roman spelling of a word as the article prints it, with ~ for the headword."""
        decided = self.decide_form(word, self.full(word, text), "form")
        return decided or self.book.form(word.article, text, adjective, word.article.pronounced if is_head else "")

    # ------------------------------------------------------------ decisions made by hand (editorial.csv)

    def decide(self, word: Word, what: str, text: str | None = None) -> str | None:
        """A decision for a word, or for one of its other spellings alone."""
        place = word.place
        if place not in self.decided:
            return None
        found = (place, word.text, what)
        if text and text != word.text:
            own = (place, text, what)
            if own in self.decisions:
                found = own
            elif what in ("base", "link", "stand") or any((place, t, what) in self.decisions for t in self.texts(word)[1:]):
                return None
        if found not in self.decisions:
            return None
        self.used.add(found)
        return self.decisions[found]

    def decide_form(self, word: Word, text: str, what: str) -> str | None:
        """A decision for one form of a word, such as its feminine."""
        place = (word.place, text, what)
        if place in self.decisions:
            self.used.add(place)
        return self.decisions.get(place)

    def by_hand(self, word: Word, decided: str) -> Target:
        """The word that a decision names: "লাভ@927.21" is লাভ in the 21st article of page 927."""
        name, _, place = decided.partition("@")
        page, _, number = place.partition(".")
        found = [t for t in self.words_spelled(key(name)) if not place or t.word.place == f"p{page}:e{number}"]
        if not found:
            raise ValueError(f"editorial.csv: {word.key} {word.text}: {decided} is no word")
        return found[0]

    # ------------------------------------------------------------ one section

    def read(self, word: Word, section: Section) -> Meaning:
        if id(section) not in self._read:
            self._read[id(section)] = read_meaning(section, word.article, self.book)
        return self._read[id(section)]

    def section_labels(self, word: Word, section: Section) -> tuple[str, str]:
        """The labels before the word class of a section and at the beginning of its meaning."""
        before = re.sub(r"[{}।]", "", section.before).strip(" ,.")
        if before == "in":                                                              # what is left of the label "in comp."
            before = ""
        elif before.count("(") <= 1:
            before = before.strip("() ")
        return before, self.read(word, section).label

    def covering_labels(self, word: Word, section: Section) -> list[str]:
        """The labels that hold for all that a section says: before the word class, or with every single meaning."""
        before, first = self.section_labels(word, section)
        repeated = f"({labels.expand_group(first)}) "
        has_all = all(sense.startswith(repeated) for sense in senses(self.read(word, section).gloss)[1:])
        return [label for label, covers in ((before, True), (first, has_all)) if label and covers]

    def own_meaning(self, word: Word, section: Section, is_only: bool) -> tuple[str, list[str]]:
        """The meaning that a section gives itself. A label of the whole word becomes a tag, another one stays in brackets."""
        found, tags = self.read(word, section), []
        gloss = re.sub(r"^\((?:(?:colloquial|poetic|dialectal|popular|obsolete|formal) )?(?:form|corruption|variant|feminine|masculine|"
                       r"diminutive|correlative)(?: form)? of [^()]*\)\s*", "", found.gloss)
        covering = self.covering_labels(word, section)
        for label in self.section_labels(word, section):
            if not label:
                continue
            if label.startswith("also ") and (classes := labels.class_tags(label[5:])) and labels.is_group(label[5:].rstrip(".") + "."):
                tags += classes                                                         # "a. (also adv.)"
                continue
            group, says_all = labels.group_tags(label)
            is_group = labels.is_group(label.removesuffix(".") + ".") or labels.is_group(label)
            text = labels.expand_group(label) if is_group else label
            if says_all and group and is_only and label in covering:
                gloss = "; ".join(sense.removeprefix(f"({text}) ") for sense in senses(gloss))
                if word.is_phrase and word.number and gloss:                            # a phrase stands in a text, which has no tags
                    gloss = f"({text}) {gloss}"
                else:
                    tags += group
            elif gloss:
                gloss = f"({text}) {gloss}" if text.strip() else gloss
            else:
                tags += group
        for name in re.findall(r"\(also (noun|adjective|adverb|conjunction|pronoun)\)", gloss):
            tags += labels.class_tags(ALSO[name])
        return gloss, tags

    def also_named(self, word: Word, section: Section) -> list[tuple[str, str]]:
        """(sense, word) for each "(also X)" of a section"""
        found = self.read(word, section)
        named = list(found.also)
        for reference in section.references:
            if relations.kind(relations.mend(reference.relation)) != "also":
                continue
            for form in reference.forms:
                text = self.full(word, form)
                if not any(text in self.full(word, other) or key(text) == key(self.full(word, other)) for _, other in named):
                    named.append((found.gloss, form.text))
        return [(sense, piece.strip(" ।")) for sense, text in named for piece in re.split(r"\s*[,;]\s*", text) if piece.strip(" ।")]

    def only_refers(self, word: Word) -> bool:
        return any(section.references for section in word.sections) and not any(
            self.read(word, section).gloss for section in word.sections)

    # ------------------------------------------------------------ what a reference names

    def find(self, word: Word, form: Form, section: Section | None = None, articles: list[Article] = (),
             own_text: str | None = None) -> list[Target]:
        """The words that a reference inside ``word`` can mean: one, or several homonyms if the book does not tell which.

        ``articles`` are looked at first ("same as Y (see X)"). ``own_text`` is the spelling whose reference this is.
        """
        text = self.full(word, form)
        if decided := self.decide(word, "base", own_text):
            return [self.by_hand(word, decided)]
        targets = [target for target in self.words_spelled(key(text)) if target.word is not word]
        entries, inflected = [t for t in targets if not t.label], [t for t in targets if t.label]

        def best(found: list[Target]) -> list[Target]:
            return [t for t in found if self.full(t.word, t.form) == text] or found

        for article in articles:
            if found := [t for t in targets if t.word.article is article]:
                return best(found)[:1]
        same = [t for t in targets if t.word.article is word.article]
        heads = [t for t in entries if t.word.number == 0]
        if same and form.text.startswith("~"):
            return best(same)[:1]
        if same and word.number and not form.homonym:
            inside = [t for t in same if t.word.number or t.label]
            if inside or all(t.word.article is word.article for t in heads):
                return best(inside or same)[:1]
        if form.homonym and (found := [t for t in heads if t.form.homonym == form.homonym]):
            return found[:1]
        if heads:
            heads = best(heads)
            if len(heads) > 1 and not form.homonym:
                classes = set(labels.class_tags(section.word_class)) if section else set()
                heads = [t for t in heads if classes & self.classes(t.word)] or heads
                heads = [t for t in heads if not self.only_refers(t.word)] or heads
            return heads
        for found in (same, entries, inflected):
            if found:
                return best(found)[:1]
        if " " in text:                                                                 # "X করা বা হওয়া"
            for spelling, words in self.spelled.items():
                if spelling.startswith(key(text) + "বা") and (found := [Target(*w) for w in words if w[0] is not word]):
                    return found[:1]
        near = [Target(*w) for w in self.near.get(loose_key(text), ()) if w[0] is not word]
        return sorted(near, key=lambda t: (t.word.number > 0, -ratio(self.full(t.word, t.form), text)))[:1]

    def words_spelled(self, spelling: str) -> list[Target]:
        return [Target(*found) for found in self.spelled.get(spelling, ())] + [
            Target(word, form, label) for word, label, form in self.inflected.get(spelling, ())]

    def words_inside(self, article: Article, text: str, word: Word) -> list[Target]:
        """The word ``text`` in the article to which ``word`` refers."""
        found = [t for t in self.words_spelled(key(text)) if t.word.article is article and t.word is not word and (t.word.number or t.label)]
        found.sort(key=lambda t: self.full(t.word, t.form) != text)                     # X-Y before "X Y"
        return found or [Target(w, form) for w in self.of[article] if w.number and w is not word for form in w.forms
                         if loose_key(self.full(w, form)) == loose_key(text)]

    def found_inside(self, inside: Target, link: Link, named: Named) -> Variant:
        """"X see Y", and X stands in the article of Y: as "fem. X", as "fem. X the hen" or as a word like any other."""
        word, label = inside.word, inside.label
        if not label and word.inflected_from:
            word, label = word.inflected_from, word.items[0].sections[0].word_class
        if not label:
            return Variant(inside, link.relation, link.kind, named.name, inside)
        own = self.book.text(self.full(inside.word, inside.form))
        closest = max(word.forms, key=lambda form: likeness(self.book.text(self.full(word, form)), own))
        return Variant(Target(word, closest), f"{label} of", "infl", named.name, inside)

    def names_meant(self, word: Word, text: str, section: Section, kind: str, names: list[str]) -> list[int]:
        """"X, Y var. of A, B": which of the names belong to the spelling ``text``."""
        everything, texts = list(range(len(names))), self.texts(word)
        if len(names) < 2 or len(texts) < 2 or len(set(names)) == 1:                    # "X, Y var. of A¹ & A²": each has both meanings
            return everything
        i, paired, romans, own = texts.index(text), len(names) == len(texts), [self.book.text(n) for n in names], self.book.text(text)
        respectively = "respectively" in section.text()
        closest = max(everything, key=lambda n: likeness(own, romans[n]))
        if paired and (respectively or kind in ("variant", "infl", "see")):
            meant = [i]
        elif (len(names) >= len(texts) and respectively) or alike(own, romans[closest]):
            meant = [closest]
        else:
            meant = everything
        if paired and len(meant) == 1 and kind != "infl" and likeness(own, romans[closest]) > likeness(own, romans[i]) + 0.15:
            # the order is not always the same in both lists
            if max(range(len(texts)), key=lambda n: likeness(self.book.text(texts[n]), romans[closest])) == i:
                meant = [closest]
        return meant

    def references(self, word: Word, text: str | None = None) -> list[Link]:
        """The references of a word, or of one of its spellings."""
        out, decided = [], self.decide(word, "base", text)
        for section in word.sections:
            links = [(relation := relations.mend(r.relation), relations.kind(relation), r) for r in section.references]
            articles = [t.word.article for _, kind, r in links if kind == "see" for form in r.forms
                        for t in self.find(word, form, section) if t.word.number == 0]
            says_what = any(kind not in ("see", "also", "seealso", "cp", "opp") for _, kind, _ in links)
            for relation, kind, reference in links:
                if kind == "also" or kind == "see" and says_what:                       # "same as Y (see X)": only the way to Y
                    continue
                names = [self.full(word, form) for form in reference.forms]
                meant = range(len(names)) if text is None else self.names_meant(word, text, section, kind, names)
                named = []
                for i in meant:
                    targets, inside = self.find(word, reference.forms[i], section, () if kind == "see" else articles, text), []
                    if kind == "see" and text is not None and not decided:              # "X, Y see A": X stands inside A
                        inside = [t for target in targets for t in self.words_inside(target.word.article, text, word)]
                    is_inside = bool(inside) or kind == "see" and text is not None and decided is not None
                    named.append(Named(names[i], inside[:1] or targets, is_inside))
                out.append(Link(relation, kind, named, section, reference.word_class))
        if decided and not out and not word.inflected_from:
            target = self.find(word, word.forms[0], None, (), text)[0]
            out.append(Link("var. of", "variant", [Named(self.full(target.word, target.form), [target])], word.sections[0]))
        return out

    # ------------------------------------------------------------ the meaning of a word

    def meaning_of(self, target: Target, classes: set[str] | None = None, seen: tuple = ()) -> Sense:
        return self.meaning(target.word, None if target.label else self.full(target.word, target.form), classes, seen)

    def meaning(self, word: Word, text: str | None = None, classes: set[str] | None = None, seen: tuple = ()) -> Sense:
        """The meaning of a word or of one of its spellings. A section without one takes that of the word it names.

        ``classes`` limits the answer to these word classes, if the word has them.
        """
        cached = (word, text, tuple(sorted(classes or ())))
        if cached in self._senses:
            return self._senses[cached]
        if (word, text) in seen:
            return Sense("", [], [])
        seen = (*seen, (word, text))
        sections = word.sections
        if classes:
            sections = [s for s in sections if set(labels.class_tags(s.word_class)) & classes] or sections
        telling = [s for s in sections if self.read(word, s).gloss or any(
            relations.kind(relations.mend(r.relation)) in ("same", "variant", "infl", "see", "dim") for r in s.references)]
        is_only = len({tuple(labels.group_tags(" ".join(self.covering_labels(word, section)))[0]) for section in telling}) <= 1
        glosses, class_tags, label_tags = [], [], []
        links = self.references(word, text)
        for section in sections:
            own_classes = labels.class_tags(section.word_class)
            gloss, tags = self.own_meaning(word, section, is_only)
            label_tags += tags
            glosses.append(gloss)
            for link in links:
                if link.section is not section:
                    continue
                inflection = relations.inflection_tags(re.sub(r"\bof\b", "", link.relation)) if link.kind == "infl" else []
                if gloss:
                    if own_classes:
                        class_tags += [tag for tag in inflection if tag not in ("noun", "adj", "pron")]
                        continue
                    if link.kind in ("same", "variant", "infl", "dim"):
                        for named in link.named:
                            for target in named.targets:
                                class_tags += self.meaning_of(target, None, seen).classes
                elif link.kind not in NO_MEANING:
                    for named in link.named:
                        if link.kind == "see" and not named.is_inside and not (
                                named.targets and text and respelled(self.book.text(text), self.book.text(named.name))):
                            continue
                        for target in named.targets:
                            named_class = [tag for tag in inflection if tag in ("noun", "adj", "pron")]                   # "a. fem. of"
                            wanted = set(labels.class_tags(link.word_class) or own_classes or named_class
                                         or relations.classes_of(inflection)) - NUMBER_AND_GENDER
                            sense = self.meaning_of(target, wanted or None, seen)
                            glosses.append(of_a_woman(sense.gloss) if "fem" in link.relation else sense.gloss)
                            if not own_classes:
                                class_tags += relations.of_the_base(sense.classes, inflection) + relations.inflection_tags(target.label)
                class_tags += inflection
            class_tags += own_classes
        gloss = "; ".join(unique(sense for gloss in glosses for sense in senses(gloss)))         # "n. fasting. a. fasting"
        if word.inflected_from and not set(class_tags) - NUMBER_AND_GENDER:                      # "a. & n. …. fem. X a hen"
            base = self.meaning(word.inflected_from, None, None, seen).classes
            base = [tag for tag in base if tag not in NUMBER_AND_GENDER]
            class_tags = (["noun"] if "noun" in base and re.match("(an?|the) ", gloss) else base) + class_tags
        sense = Sense(gloss, unique(class_tags), unique(label_tags))
        if not sense.gloss and text:                           # another article gives the meaning: "… (also X)"
            for other, section, gloss in self.also.get(key(text), ()):
                if other is not word and gloss:
                    sense = Sense(gloss, sense.classes or labels.class_tags(section.word_class), sense.labels)
                    break
        decided = self.decide(word, "gloss", text)
        if decided is not None and not classes:
            sense = sense._replace(gloss="" if decided == "-" else decided.replace("{}", self.gloss_of_named(word, text, seen)))
        decided = self.decide(word, "tags", text)
        if decided is not None:
            sense = Sense(sense.gloss, decided.replace("-", "").split() if decided == "-" else decided.split(), [])
        self._senses[cached] = sense
        return sense

    def gloss_of_named(self, word: Word, text: str | None = None, seen: tuple = ()) -> str:
        """The meanings of the words that a word refers to."""
        found = []
        for link in self.references(word, text):
            if link.kind not in NO_MEANING:
                wanted = set(labels.class_tags(link.word_class or link.section.word_class)) - NUMBER_AND_GENDER
                found += [self.meaning_of(target, wanted or None, seen).gloss for named in link.named for target in named.targets]
        return "; ".join(unique(g for g in found if g))

    # ------------------------------------------------------------ which word another one is a variant of

    def variant_of(self, word: Word, text: str) -> Variant | None:
        """The first reference that makes a word another form of an other one."""
        decided, own = self.decide(word, "link", text), self.book.text(text)
        if decided == "none":
            return None
        for link in self.references(word, text):
            for named in link.named:
                for target in named.targets:
                    if target.word is word:
                        continue
                    if link.kind == "see" and named.is_inside and target.word.article is not word.article:
                        if (variant := self.found_inside(target, link, named)).kind == "infl":
                            return variant
                    if (decided == "yes" or link.kind in ("variant", "infl") or link.kind in ("same", "see") and not named.is_inside
                            and self.only_refers(word) and respelled(own, self.book.text(named.name))):
                        return Variant(target, link.relation, link.kind, named.name)
        return None

    def standing(self, word: Word) -> list[str]:
        """How each spelling stands to the first: "" for the first itself, "variant", or "synonym" for another word."""
        if word not in self._standing:
            texts, first = self.texts(word), word.forms[0]
            both_refer = self.only_refers(word) and any(self.variant_of(word, text) for text in texts)     # "X, Y see A"

            def short(form: Form) -> str:                      # without the headword, if both have it
                return self.book.text(form.text[1:].lstrip("-") or texts[0]) if form.text.startswith("~") else self.book.text(self.full(word, form))

            found = [""]
            for form, text in zip(word.forms[1:], texts[1:]):
                if first.text.startswith("~") and form.text.startswith("~"):
                    pair = short(first), short(form)
                else:
                    pair = self.book.text(texts[0]), self.book.text(text)
                is_variant = respelled(*pair) and not both_refer and not self.decide(word, "base", text)
                found.append(self.decide(word, "stand", text) or ("variant" if is_variant else "synonym"))
            self._standing[word] = found
        return self._standing[word]

    # ------------------------------------------------------------ which words get a row of their own

    def choose(self) -> None:
        heads, inside = defaultdict(list), defaultdict(list)
        for word in self.words:
            if not word.is_phrase:
                for text in self.texts(word):
                    (inside if word.number else heads)[key(text)].append(word)
        self.drop_references()
        self.drop_doubles(heads)
        self.drop_words_with_an_article(heads)
        self.drop_shared_compounds(inside)

    def refers_to(self, word: Word, other: Word) -> bool:
        """Whether a word only leads to the other one, or to the article of the other one."""
        head = self.of[other.article][0]
        return any(target.word in (other, head) or target.word.article is other.article and link.kind == "see"
                   for link in self.references(word, word.text) for named in link.named for target in named.targets)

    def same_meaning(self, word: Word, other: Word) -> bool:
        one, two = self.meaning(word).gloss, self.meaning(other).gloss
        return not one or not two or one == two or shares(one, two)

    def drop_references(self) -> None:
        """"X see Y" where the article Y has X beside its headword, or in "X: another spelling of X"."""
        def printed_by(word: Word, text: str) -> Word | None:
            for link in self.references(word, text):
                if link.kind not in ("see", "same", "variant"):
                    continue
                for named in link.named:
                    for target in named.targets:
                        other = target.word
                        if (other is not word and not other.is_phrase and not other.row_of and not target.label and not named.is_inside
                                and text in self.texts(other) and (link.kind != "variant" or self.full(other, target.form) == text)):
                            return other
            return None

        for word in self.words:
            if word.number or word.is_phrase or not self.only_refers(word):
                continue
            texts = self.texts(word)
            printed = [printed_by(word, text) for text in texts]
            named = [n.targets for link in self.references(word, word.text) for n in link.named]
            if all(printed):
                if len(named) > 1:                             # "X see Y and Z": no row only if both articles print X
                    if not all(any(word.text in self.texts(t.word) for t in targets) for targets in named):
                        continue
                    word.names_several = True
                word.row_of = printed[0]
                self.remarks[word.article].append(f"{word.text}: only a reference; row at {printed[0].place}")
            elif printed[0]:                                   # "X, Y, Z see A" where A prints X, but not Y and Z
                for form, text, other in list(zip(word.forms, texts, printed)):
                    if other:
                        word.forms.remove(form)
                        self.spelled[key(text)].remove((word, form))
                        self.remarks[word.article].append(f"{text}: only a reference; row at {other.place}")
                word.text = self.full(word, word.forms[0])

    def drop_doubles(self, heads: dict[str, list[Word]]) -> None:
        """One word with the same meaning in two articles."""
        for spelling, words in heads.items():
            words = [w for w in unique(words) if not w.row_of and key(w.text) == spelling and not self.only_refers(w)]
            for word in words:
                for other in words:
                    if other is word or word.row_of or other.row_of or other.text != word.text or word.homonym != other.homonym:
                        continue
                    one, two = (set(self.meaning(w).gloss.split("; ")) for w in (word, other))
                    order = [(w.article.page, w.article.number) for w in (other, word)]
                    if one and one <= two and not (one == two and order[0] > order[1]):
                        word.row_of = other
                        self.remarks[word.article].append(f"{word.text}: the same word as {other.place}")

    def drop_words_with_an_article(self, heads: dict[str, list[Word]]) -> None:
        for word in self.words:
            if word.is_phrase or not word.number:
                continue
            for other in heads.get(key(word.text), []):
                homonym = other.article.items[0].forms[0].homonym
                if (other.article is word.article or other.row_of or other.names_several
                        or word.homonym and homonym and word.homonym != homonym
                        or not any(key(text) == key(word.text) for text in self.texts(other))):
                    continue
                if self.refers_to(other, word) or self.same_meaning(other, word):
                    word.row_of = other
                    other.also_under.append(word.article)
                    self.remarks[word.article].append(f"{word.text}: row of its own article {other.place}")
                    break

    def drop_shared_compounds(self, inside: dict[str, list[Word]]) -> None:
        """The same compound in the articles of both its members: the fuller text gets the row."""
        for spelling, words in inside.items():
            words = [w for w in unique(words) if not w.row_of and key(w.text) == spelling]
            if len(words) < 2:
                continue
            words.sort(key=lambda w: (self.only_refers(w), -len(self.meaning(w).gloss)))
            for word in words[1:]:
                other = next((w for w in words if w is not word and not w.row_of and w.article is not word.article
                              and (self.refers_to(word, w) or self.same_meaning(w, word))), None)
                if other and not word.row_of:
                    word.row_of = other
                    other.also_under.append(word.article)
                    self.remarks[word.article].append(f"{word.text}: row under {other.place}")
