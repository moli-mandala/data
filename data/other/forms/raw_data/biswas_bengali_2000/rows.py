"""The rows, the entry texts and the audit remarks.

Row keys: ``p297:e17`` is the 17th article of DSAL's page 297, ``:sub:<n>`` a word inside it, ``:variant:<n>`` another
spelling of a word, ``:synonym:<n>`` another word for it in the same heading, ``:homonym:<n>`` the further meanings of a word
that is only "same as" several homonyms, ``:inflection:<n>`` a feminine, participle or other form that the book names, and
``:also:<n>`` a word named as "(also X)". Phrases and examples go to the entry texts.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from os.path import commonprefix

import labels
import relations
from book import installed, key
from likeness import likeness, respelled, shares
from meaning import aside, of_a_woman, trim
from parse import Article, Form, Section, consonants
from words import Sense, Target, Variant, Word, Words, unique

SOURCE = "biswas2000"
FIELDS = ("Language_ID Parameter_ID Form Gloss Native Phonemic Notes Source Cognateset Etymology Entry_Key Variant_Of_Key "
          "Borrowed_From_Key Derivation_Parent_Keys Tags").split()
RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
SHORT = str.maketrans("īū", "iu")
# labels before another spelling for which there is no tag
FORM_NOTES = {"rare": "rare", "rarely": "rare", "loos": "loose form", "inc": "incorrect form", "rej": "rejected spelling",
              "erron": "erroneous form", "ori": "original form", "corrup": "corruption", "abbr": "abbreviation"}
WORD_CLASSES = ("noun", "adj", "pron")
REGISTER_TAGS = set(labels.REGISTER.values()) - {"figurative"}


def set_close(text: str) -> str:
    """A phrase without the blanks before its question mark and inside its quotation marks."""
    return re.sub(r"^'\s+|\s+'$", "'", re.sub(r"\s+(?=[?!])", "", text))


@dataclass(eq=False)
class Row:
    key: str
    word: Word
    form: str
    native: str
    gloss: str
    tags: list[str]
    notes: list[str]
    source: str
    variant_of: str = ""
    form_of: Variant | None = None                             # the word of which it is another form
    parents: list[Target] = field(default_factory=list)        # words from which it is derived
    derived_from: list[str] = field(default_factory=list)      # the keys of their rows
    inherited_from: str = ""                                   # a number in Turner's dictionary, set in link.py
    borrowed_from: str = ""                                    # "id:" and a number, or the key of a source word in Sen's dictionary

    def fields(self) -> dict[str, str]:
        return dict.fromkeys(FIELDS, "") | {
            "Language_ID": "B", "Parameter_ID": self.inherited_from, "Form": self.form, "Gloss": self.gloss, "Native": self.native,
            "Notes": "; ".join(self.notes), "Source": self.source, "Entry_Key": f"{SOURCE}:{self.key}", "Tags": " ".join(self.tags),
            "Variant_Of_Key": f"{SOURCE}:{self.variant_of}" if self.variant_of else "",
            "Borrowed_From_Key": self.borrowed_from,
            "Derivation_Parent_Keys": "|".join(f"{SOURCE}:{k}" for k in self.derived_from)}


class Rows:
    def __init__(self, words: Words):
        self.words, self.book = words, words.book
        self.rows: list[Row] = []
        self.by_key: dict[str, Row] = {}
        self.of_word: dict[Word, dict[str, Row]] = defaultdict(dict)       # word → spelling → row
        self.main: dict[Word, Row] = {}
        self.usage: dict[str, dict[str, Article]] = {}                     # row key → the lines of its entry text, and where they stand
        self.also_phrases: dict[Article, list[tuple[Word, str, str]]] = defaultdict(list)       # "(also X)" with a blank
        self.has_inflection: set[tuple[str, str]] = set()
        self.has_also: set[str] = set()
        self.article_of: dict[str, Word] = {}                              # key of a spelling with an article of its own → that word
        self.labels_elsewhere: list[tuple[Word, str, list[str], list[str]]] = []             # labels of a spelling whose row stands there

    def build(self) -> None:
        words = [word for word in self.words.words if not (word.is_phrase and word.number)]
        self.words.choose()
        for word in sorted(words, key=lambda word: word.row_of is not None):             # the words with a row of their own first
            self.add_word(word)
        self.add_labels()
        for word in words:
            self.add_inflections(word)
        for word in words:
            self.add_also(word)
        for article in self.book.articles:
            self.write_usage(article)
        self.pass_on_labels()
        self.follow_variants()
        self.derive()
        self.rows.sort(key=lambda row: (row.word.article.page, row.word.article.number))
        if unused := set(self.words.decisions) - self.words.used:
            raise ValueError(f"editorial.csv: decisions without effect: {sorted(unused)[:20]}")

    # ------------------------------------------------------------ one row

    def source(self, article: Article) -> str:
        head = article.items[0].forms[0]
        word = self.words.of[article][0]
        roman = self.words.roman(word, head.text, self.words.is_adjective(word), True)
        return f"{SOURCE}[p. {article.page}, s.v. {installed(roman)}{head.homonym.translate(RAISED)}]"

    def add(self, word: Word, row_key: str, text: str, gloss: str, tags: list[str], notes: list[str] = (), is_head: bool = False,
            variant_of: str = "", parents: list[Target] = (), form_of: Variant | None = None) -> Row:
        """``text`` is the word as the article prints it, with ~ for the headword."""
        article, full = word.article, self.words.full(word, text)
        gloss, remarks = aside(gloss)
        adjective = True if "adj" in tags else False if {"noun", "verb"} & set(tags) else None
        roman = self.words.roman(word, text, adjective, is_head)
        if " " in full:
            tags = [*tags, "multiword-expression"]
        row = Row(row_key, word, installed(roman), installed(full), gloss, unique(tags), unique(n for n in [*notes, *remarks] if n),
                  self.source(article), variant_of, form_of, list(parents))
        self.rows.append(row)
        self.by_key[row_key] = row
        return row

    def named(self, text: str, own: str | None = None) -> str:
        """A word named in a note, in Bengali letters if it sounds like the word of the row."""
        roman = self.book.text(text)
        return installed(text) if own and roman == self.book.text(own) else f"<i>{installed(roman)}</i>"

    @staticmethod
    def form_label(label: str) -> tuple[list[str], list[str]]:
        """Tags and notes for the label of another form: "(rare)", "(coll. corrup.)"."""
        label = re.sub(r"[{}]", "", label).strip(" .,")
        if not label:
            return [], []
        tags, says_all = labels.group_tags(label)
        if says_all:
            return tags, []
        if re.search(r"[a-z]{4}", label) and not labels.is_group(label + "."):
            return [], [trim(labels.expand_text(label))]
        return tags, [FORM_NOTES[name] for name in re.findall("[a-z]+", label) if name in FORM_NOTES] or [labels.expand_group(label)]

    # ------------------------------------------------------------ to which row a variant belongs

    def root(self, word: Word, text: str | None = None, seen: tuple = ()) -> str:
        """The key of the row to which the other forms of a word are linked. "" = a phrase, which has no row."""
        text, word = text or word.text, word.settled()
        if word.is_phrase and word.number:
            return ""
        if (word, text) in seen:
            return word.key
        if variant := self.words.variant_of(word, text):
            if found := self.root_of(variant.target, (*seen, (word, text))):
                return found
        if text != word.text:
            if row := self.of_word[word].get(text):
                return row.variant_of or row.key
            i = next((i for i, other in enumerate(self.words.texts(word)) if other == text), 0)
            if i and self.words.standing(word)[i] != "variant":
                return f"{word.key}:synonym:{i}"
        return word.key

    def root_of(self, target: Target, seen: tuple = ()) -> str:
        return self.root(target.word, None if target.label else self.words.full(target.word, target.form), seen)

    # ------------------------------------------------------------ notes on the relation to another word

    def relation_notes(self, word: Word, text: str, only: Variant | None = None) -> tuple[list[str], list[str]]:
        """(notes, tags): what the references say beyond the link, or what the one to a certain word says"""
        notes, tags = [], []
        linked, own = only or self.words.variant_of(word, text), self.book.text(text)
        links = self.words.references(word, text)
        if only:
            links = [link._replace(named=[n for n in link.named if (only.inside or only.target) in n.targets]) for link in links]
        for link in links:
            if only and not link.named:
                continue
            named = " and ".join(unique(self.named(n.name, text) for n in link.named))
            all_found = all(n.targets for n in link.named)
            match link.kind:
                case "variant":
                    tags += relations.tags(link.relation)
                    if relations.says_more(link.relation) or not linked or not all_found:
                        notes.append(f"{relations.in_words(link.relation)} of {named}")
                case "infl":
                    tags += relations.tags(link.relation)
                    notes.append(f"{relations.in_words(link.relation)} of {named}")
                case "same":
                    if label := re.match(r"\(([^()]*)\)", link.relation):
                        tags += labels.group_tags(label[1])[0]
                    if not linked or not all_found or not all(respelled(own, self.book.text(n.name)) for n in link.named):
                        notes.append(("almost " if link.relation.startswith("almost") else "") + f"same as {named}")
                case "see":
                    for n in link.named:
                        for target in n.targets[:1]:
                            if n.is_inside and (found := self.words.found_inside(target, link, n)).kind == "infl":
                                base = self.words.full(found.target.word, found.target.form)
                                notes.append(f"{relations.inflection_in_words(found.relation)} of {self.named(base)}")
                    is_link = linked and (linked.relation, linked.kind) == (link.relation, "see")
                    if not all(n.is_inside for n in link.named) and not is_link and not any(
                            self.words.read(word, section).gloss for section in word.sections):
                        notes.append(f"see {named}")
                case "dim":
                    tags.append("diminutive")
                    notes.append(f"diminutive of {named}")
                case kind:
                    words = {"seealso": "see also", "cp": "compare", "opp": "opposite", "correl": "correlative of"}
                    notes.append(f"{words[kind]} {named}")
        decided = self.words.decide(word, "note", text)
        if decided is not None:
            notes = [] if decided == "-" else [decided]
        return notes, tags

    def word_notes(self, word: Word) -> list[str]:
        notes = ["used in compounds" for section in word.sections if re.search(r"\bin\b", section.word_class) and "comp" in section.word_class
                 or section.word_class.strip(" .") in ("comp", "in")]
        if word.number == 0 and word.article.stem:
            notes.append(f"stem <i>{installed(self.book.text(word.article.stem))}</i>")
        return notes

    # ------------------------------------------------------------ the rows of a word

    def add_word(self, word: Word) -> None:
        standing = self.words.standing(word)
        listed_under = [self.words.of[article][0] for article in [word.article] * (word.number > 0) + word.also_under]
        rows, variants, homonyms = self.of_word[word], 0, 1
        for i, (form, text) in enumerate(zip(word.forms, self.words.texts(word))):
            if text in rows:
                continue
            row_key, is_variant = word.key, standing[i] == "variant"
            sense = self.words.meaning(word, text)
            form_tags, form_notes = self.form_label(form.label)
            notes, relation_tags = self.relation_notes(word, text)
            if word.row_of and (other := word.settled() if key(text) == key(word.text) else self.with_row(word, text)):
                self.labels_elsewhere.append((other, text, [*sense.labels, *relation_tags, *form_tags], form_notes))
                continue
            if i:
                if other := self.with_own_article(word, form, text):
                    self.words.remarks[word.article].append(f"{text}: row of its own article {other.place}")
                    self.article_of[f"{word.key}:synonym:{i}"] = other
                    self.labels_elsewhere.append((other, text, form_tags, form_notes))
                    continue
                variants += is_variant
                row_key = f"{word.key}:variant:{variants}" if is_variant else f"{word.key}:synonym:{i}"
            own_notes = form_notes + (self.word_notes(word) if i == 0 else [])
            variant = is_linked = self.words.variant_of(word, text)
            for n, homonym in enumerate(self.homonyms(word, text) or [None]):
                gloss, classes, variant_of, parents = sense.gloss, sense.classes, "", self.bases(word, text, listed_under)
                if homonym:
                    notes, relation_tags = self.relation_notes(word, text, homonym)
                    inflection = relations.inflection_tags(homonym.relation) if homonym.kind == "infl" else []
                    other = self.words.meaning_of(homonym.inside or homonym.target, relations.classes_of(inflection) or None)
                    gloss, classes = other.gloss or gloss, other.classes or classes
                    if inflection:
                        inflection = [tag for tag in inflection if tag not in WORD_CLASSES]
                        classes = relations.of_the_base(classes, inflection) + inflection
                        gloss = of_a_woman(gloss) if "fem" in homonym.relation else gloss
                    stands = self.words.decide(word, "link", text) == f"none {n + 1}"               # only this one of the homonyms
                    variant = homonym if is_linked and not stands else None
                    if homonym.kind == "see":
                        parents = [self.nearest(self.words.of[homonym.target.word.article][0], text)]
                    if n:
                        homonyms += 1
                        row_key = f"{word.key}:homonym:{homonyms}"
                tags = [*classes, *sense.labels, *relation_tags, *form_tags]
                if i and is_variant:
                    variant_of = self.root(word)
                    tags.append("alternate")
                elif variant:
                    variant_of = self.root_of(variant.target)
                    if variant_of == row_key:
                        variant_of = ""
                    elif variant_of and variant.kind != "infl":
                        tags.append("alternate")
                decided = self.words.decide(word, "tags", text)
                if decided is not None:
                    tags = decided.replace("-", "").split() if decided == "-" else decided.split()
                    tags += [*form_tags, "alternate"] if i and is_variant else form_tags if i else []
                if variant_of and "colloquial" in tags:
                    gloss = labels.without_formal(gloss)
                row = self.add(word, row_key, form.text, gloss, tags, [*notes, *own_notes], word.number == 0 and i == 0, variant_of,
                               [] if variant_of else parents, None if i and is_variant else variant)
                if n == 0:
                    rows[text] = row
                    if i == 0:
                        self.main[word] = row
        if word.inflected_from:                                                          # "fem. X, Y the hen"
            for text, row in rows.items():
                self.make_inflection(row, text, word.inflected_from, word.items[0].sections[0].word_class)

    def bases(self, word: Word, text: str, heads: list[Word]) -> list[Target]:
        """The headwords from which a word is made, of those in whose articles it stands: both parts of a compound, the nearer
        one of two that are alike (samakoṇī under koṇ and samakoṇ), and only those that it has (hālkhātā, hālcāl under khātā)."""
        if decided := self.words.decide(word, "from", text):
            return [] if decided == "-" else [self.words.by_hand(word, decided)]
        own, targets, found = consonants(text), [self.nearest(head, text) for head in heads], []
        for target in targets:
            letters = consonants(self.words.full(target.word, target.form))
            length, start = max(((len(commonprefix([own[i:], letters])), -i) for i in range(len(own))), default=(0, 0))
            if length >= min(2, len(letters)):
                found.append((length, -start, target))
        kept = []
        for length, start, target in sorted(found, key=lambda part: -part[0]):
            if all(start + length <= other or other + more <= start for more, other, _ in kept):
                kept.append((length, start, target))
        return [target for target in targets if any(target is base for _, _, base in kept)] or targets[: word.number > 0]

    def nearest(self, head: Word, text: str) -> Target:
        """The spelling of a headword from which a word is made, of "gopinī, gopī" that of gopīcandan: the longest one that the
        word contains, or else the one of which its beginning leaves least."""
        def fits(form: Form) -> tuple[int, int, int]:
            spelled = self.book.text(self.words.full(head, form)).replace("-", "")
            short, begins = spelled.translate(SHORT), len(commonprefix([spelled, own]))
            left = len(short) - len(commonprefix([short, own.translate(SHORT)]))
            return len(short) * (short in own.translate(SHORT)), -left, begins

        own = self.book.text(text).replace("-", "")
        return Target(head, max(head.forms, key=fits))

    def make_inflection(self, row: Row, text: str, base: Word, label: str) -> None:
        base = base.settled()
        of = max(self.words.texts(base), key=lambda t: likeness(self.book.text(t), self.book.text(text)))
        row.variant_of, row.parents = self.root(base, of), []
        row.notes = [f"{relations.inflection_in_words(label)} of {self.named(of)}", *row.notes]

    def homonyms(self, word: Word, text: str) -> list[Variant]:
        """The words to which a word refers, if it gets one row for each of them: several homonyms ("var. of X¹, X²"), words
        whose meanings have nothing in common ("var. of X & Y"), or the articles in which it stands ("see X¹, X²")."""
        if not self.words.only_refers(word):
            return []
        by_root = {}
        for link in self.words.references(word, text):
            for named in link.named:
                for target in named.targets:
                    if link.kind == "see" and named.is_inside:
                        by_root.setdefault(target.word.article, self.words.found_inside(target, link, named))
                    elif link.kind in ("variant", "infl", "same"):
                        by_root.setdefault(self.root_of(target), Variant(target, link.relation, link.kind, named.name))
        found = list(by_root.values())
        if len({key(variant.name) for variant in found}) > 1:
            meanings = [self.words.meaning_of(variant.target).gloss for variant in found]
            if all(variant.kind != "variant" for variant in found) or any(
                    shares(one, two, 2) for i, one in enumerate(meanings) for two in meanings[i + 1:]):
                return []
        return found if len(found) > 1 else []

    def with_row(self, word: Word, text: str) -> Word | None:
        """The word whose row has this spelling of a word that is merged with one in another article."""
        for other, _ in self.words.spelled.get(key(text), []):
            settled = other.settled()
            if other is not word and any(key(text) == key(spelling) for spelling in self.of_word[settled]) and (
                    settled is word.settled() or other.article is word.row_of.article or self.words.same_meaning(other, word)):
                return settled
        return None

    def with_own_article(self, word: Word, own: Form, text: str) -> Word | None:
        """The word that has another spelling as its own headword, with the same meaning or a reference back."""
        found = self.words.spelled.get(key(text), [])
        for other, form in sorted(found, key=lambda pair: pair[1] is not pair[0].forms[0]):                # headwords first
            if (other is word or other.is_phrase or other.names_several or other.settled() is word
                    or (other.article is word.article) == (other.number == 0)
                    or own.homonym and form.homonym and own.homonym != form.homonym):
                continue
            is_mutual = form is not other.forms[0] and (other.article is word.article) == (word.number > 0)
            if is_mutual and word.order < other.order:                                   # the first one in the book has the row
                continue
            other_text = self.words.full(other, form)
            back = self.words.variant_of(other, other_text)
            one, two = self.words.meaning(other, other_text).gloss, self.words.meaning(word, text).gloss
            if back and back.target.word.settled() is word.settled() or (
                    one and (not two or one == two or shares(one, two)) and other_text == text):
                return other if other.row_of and form is not other.forms[0] and other_text not in self.words.texts(other.settled()) else other.settled()
        return None

    def add_labels(self) -> None:
        """The labels that a word has in one article, if its row stands under another one: "(vul.)", "(pop.)"."""
        for word, text, tags, notes in self.labels_elsewhere:
            rows = self.of_word[word]
            row = next((row for spelling, row in rows.items() if key(spelling) == key(text)), None)
            if row:
                row.tags = unique([*row.tags, *(tag for tag in tags if tag in REGISTER_TAGS)])
                row.notes += [note for note in notes if not any(note in other for other in row.notes)]

    def pass_on_labels(self) -> None:
        """A form without a label of its own has that of the word to which it belongs: "X var. of Y", and "Y poet. corrup. of Z"."""
        def register(row: Row, seen: tuple = ()) -> list[str]:
            own = [tag for tag in row.tags if tag in REGISTER_TAGS]
            if own or row.form_of is None or "older" in row.form_of.relation or row in seen:
                return own
            word, form, _ = row.form_of.target
            base = self.of_word[word.settled()].get(self.words.full(word, form)) or self.main.get(word.settled())
            return register(base, (*seen, row)) if base else []

        for row, tags in [(row, register(row)) for row in self.rows]:
            last = [tag for tag in row.tags if tag in ("alternate", "multiword-expression")]
            row.tags = unique([*(tag for tag in row.tags if tag not in last), *tags, *last])

    def add_inflections(self, word: Word) -> None:
        """Rows for "fem. X", "pt. X" and the like, which have no meaning of their own."""
        n = 0
        for section in word.sections:
            for label, forms in section.inflected:
                label = re.sub(r"[{}]", "", label)
                for form in forms:
                    text = self.words.full(word, form)
                    if decided := self.words.decide_form(word, text, "base"):                         # printed after another word
                        target = self.words.by_hand(word, decided)
                        base, of, place = target.word, self.words.full(target.word, target.form), target.word.sections[-1]
                    else:
                        base, place = word, section
                        of = max(self.words.texts(word), key=lambda t: likeness(self.book.text(t), self.book.text(text)))
                    link = self.root(base, of)
                    if text == of or (link, text) in self.has_inflection:
                        continue
                    self.has_inflection.add((link, text))
                    if self.words.decide(word, "stand", text) == "word":
                        self.words.remarks[word.article].append(f"{text}: a word of its own")
                        continue
                    if own := self.with_own_row(base, text, link):
                        self.words.remarks[word.article].append(f"{text}: row of {own.place}")
                        continue
                    n += 1
                    sense, (form_tags, notes) = self.sense_of_inflection(base, of, text, place, label), self.form_label(form.label)
                    if re.search("coll|obs|poet|dial|pop|form", label) and not re.search(r"fem|masc|per\b", label):
                        tags = [*sense.classes, *labels.group_tags(re.sub(r"\bform\b", "", label))[0], *form_tags, "alternate"]
                    else:
                        found, words = relations.inflection_tags(label), relations.inflection_in_words(label)
                        classes = [t for t in found if t in WORD_CLASSES] or [t for t in sense.classes if t not in "mf"]
                        tags = [*classes, *(t for t in found if t not in WORD_CLASSES), *sense.labels, *form_tags]
                        notes = [f"{words} of {self.named(of)}" if words else "", *notes]
                    if decided := self.words.decide_form(word, text, "tags"):
                        tags = decided.split()
                    self.add(word, f"{word.key}:inflection:{n}", form.text, sense.gloss, tags, notes, variant_of=link)

    def sense_of_inflection(self, word: Word, of: str, text: str, section: Section, label: str) -> Sense:
        """The meaning in the word class of the form: khepi is the feminine of *khepā* 'mad' and not of *khepā* 'to go mad'.

        A feminine at the end of the noun is also that of the adjective before it. Senses that fit only a man are left out by
        hand (editorial.csv), unless the book gives their feminine: "a master (fem. a mistress)".
        """
        sense = self.words.meaning(word, of)
        classes = {tag for tag in labels.class_tags(label) if tag in WORD_CLASSES}
        if not classes:                                                                      # "fem." alone
            classes = {tag for tag in labels.class_tags(section.word_class) if tag in WORD_CLASSES}
            if classes == {"noun"}:
                classes.add("adj")
        if classes and sense.gloss and self.words.decide(word, "gloss", of) is None:
            sense = self.words.meaning(word, of, classes)
        decided = self.words.decide_form(word, text, "gloss")
        if decided is not None:
            return sense._replace(gloss=decided.removeprefix("-"))
        return sense._replace(gloss=of_a_woman(sense.gloss)) if "fem" in label else sense

    def with_own_row(self, word: Word, text: str, link: str) -> Word | None:
        """The word that is this inflected form and has a row already."""
        for other, form in self.words.spelled.get(key(text), []):
            settled = other.settled()
            if other is word or other.is_phrase or settled not in self.main:
                continue
            if settled is word.settled():                                                # both stand in one heading, "X, Y see Z"
                if text in self.of_word[settled]:
                    return settled
                continue
            if self.main[settled].variant_of == link or other.article is word.article or self.root(settled) == link or any(
                    target.word.settled() is word.settled() for found in self.words.references(other, text)
                    for named in found.named for target in named.targets):
                return settled
            one, two = self.words.meaning(other).gloss, self.words.meaning(word).gloss
            if self.words.full(other, form) == text and one and two and shares(one, two):
                return settled
        return None

    def add_also(self, word: Word) -> None:
        """Rows for the words named as "(also X)" that the book has nowhere else."""
        n = 0
        for section in word.sections:
            for sense, form in self.words.also_named(word, section):
                text = self.words.full(word, form)
                decided = {what: self.words.decisions.get((word.place, text, what)) for what in ("gloss", "tags")}
                self.words.used |= {(word.place, text, what) for what, value in decided.items() if value is not None}
                gloss = decided["gloss"] or sense or self.words.meaning(word).gloss
                if " " in text:
                    self.also_phrases[word.article].append((word, text, gloss))
                elif text in self.has_also or any(not other.is_phrase for other, _ in self.words.spelled.get(key(text), [])):
                    self.words.remarks[word.article].append(f"{text} (also …): has a row")
                else:
                    n += 1
                    self.has_also.add(text)
                    tags = (decided["tags"] or "").split() or labels.class_tags(section.word_class) or self.words.meaning(word).classes
                    self.add(word, f"{word.key}:also:{n}", form, gloss, tags, parents=[self.nearest(word, word.text)])

    # ------------------------------------------------------------ phrases and examples

    def in_both_scripts(self, text: str) -> str:
        text = set_close(text)
        return f"*{installed(self.book.text(text))}* ({installed(text)})"

    def write_usage(self, article: Article) -> None:
        def put(word: Word, line: str) -> None:
            self.usage.setdefault(word.settled().key, {}).setdefault(line, article)

        def put_examples(owner: Word, word: Word, gloss: str) -> None:
            for sense, text, translation in self.words.read(word, section).examples:
                text = self.in_both_scripts(self.words.full(word, text.strip(" ।")))
                put(owner, f"{text} {translation}" if translation else f"{sense}: {text}" if sense and sense != gloss else text)

        head = self.words.of[article][0]
        for word in self.words.of[article]:
            gloss = self.words.meaning(word).gloss
            if not (word.is_phrase and word.number):
                for section in word.sections:
                    put_examples(word, word, gloss)
                continue
            decided = self.words.decide(word, "gloss")
            if decided:
                gloss = decided.replace("{}", self.words.gloss_of_named(word, word.text))
            if not gloss:
                gloss = "; ".join(
                    ("see " if link.kind == "see" else "same as ") + " and ".join(f"*{installed(self.book.text(n.name))}*" for n in link.named)
                    for link in self.words.references(word) if link.kind in ("see", "same", "variant"))
            texts = [set_close(text) for text in self.words.texts(word)]
            romans = " or ".join(f"*{installed(self.book.text(text))}*" for text in texts)
            forms = [f"{relations.inflection_in_words(label)} {self.in_both_scripts(self.words.full(word, form))}"
                     for section in word.sections for label, inflected in section.inflected for form in inflected]
            put(head, "; ".join([f"{romans} ({', '.join(map(installed, texts))}) {gloss}".strip(), *forms]))
            for section in word.sections:
                put_examples(head, word, gloss)
                for sense, text in self.words.read(word, section).also:
                    put(head, f"{self.in_both_scripts(self.words.full(word, text))} {sense or gloss}")
        for word, text, gloss in self.also_phrases[article]:
            put(word, f"{self.in_both_scripts(text)} {gloss}")

    def texts(self) -> list[dict[str, str]]:
        """The rows of data/other/entry_texts/20261231-biswas-bengali.csv"""
        out = []
        if unknown := self.usage.keys() - self.by_key.keys():
            raise ValueError(f"entry texts of words without a row: {sorted(unknown)}")
        for row_key, lines in ((row.key, self.usage[row.key]) for row in self.rows if row.key in self.usage):
            content = "\n".join(f"- {line}" if len(lines) > 1 else line for line in lines)
            out.append({"Form_ID": "", "Entry_Key": f"{SOURCE}:{row_key}", "Position": "20", "Kind": "usage", "Format": "markdown",
                        "Content": content, "Source": ";".join(unique(self.source(article) for article in lines.values()))})
        return out

    # ------------------------------------------------------------ links between the rows

    def with_a_row(self, row_key: str) -> str:
        """The key itself, or that of the word in whose article another spelling has its row."""
        return self.root(self.article_of[row_key]) if row_key in self.article_of else row_key

    def follow_variants(self) -> None:
        """Link every variant to a word that is not itself a variant."""
        def end(row_key: str, seen: tuple) -> str:
            row_key = self.with_a_row(row_key)
            row = self.by_key.get(row_key)
            return row_key if row is None or row_key in seen or not row.variant_of else end(row.variant_of, (*seen, row_key))

        for row in self.rows:
            if row.variant_of:
                found = end(row.variant_of, (row.key,))
                row.variant_of = "" if found == row.key else found

    def derive(self) -> None:
        """Link the words inside an article to its headword, unless that closes a circle."""
        above = {row.key: [row.variant_of] if row.variant_of else [] for row in self.rows}

        def leads_to(start: str, goal: str) -> bool:
            todo, seen = [start], set()
            while todo:
                row_key = todo.pop()
                if row_key == goal:
                    return True
                if row_key not in seen:
                    seen.add(row_key)
                    todo += above.get(row_key, [])
            return False

        for row in self.rows:
            for parent in row.parents:
                parent_key = self.with_a_row(self.root_of(parent))
                if parent_key in row.derived_from or parent_key == row.key:
                    continue
                if leads_to(parent_key, row.key):
                    self.words.remarks[row.word.article].append(f"{row.key}: derivation from {parent_key} left out, a circle")
                else:
                    row.derived_from.append(parent_key)
            above[row.key] += row.derived_from
