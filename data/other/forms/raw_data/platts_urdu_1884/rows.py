"""The installed rows: headwords, their other spellings, and compounds that have a word class.

Every row gets at most one kind of relation.  A word hangs on the word it is a variant of, or on a parent
outside this dictionary (CDIAL, or a Persian or Arabic word), or on the headwords it is formed from.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from describe import class_tags, markdown, remark_tags
from entries import Dictionary, Entry, brackets, house, native
from link import CLAUDE, Link
from lookup import kin
from origins import evenly, in_roman, loan_tags, paired
from parse import plain
from spelling import INDIC, PERSO

STEMS = {INDIC: "20261231-platts-urdu", PERSO: "20261231-platts-urdu-persoarabic"}
KEY = "platts1884"
LANGUAGE = "H"
FIELDS = ("Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
          "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source")
TEXT_FIELDS = ("Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source")
CDIAL = re.compile(r"\d+[a-z]?(?:-\d+x?)?")
NUMBER = re.compile(r"\d+")
ABROAD = {"P", "A", "T", "E", "PORT."}                      # language letters of words that came from outside India
# remarks before a second spelling that no tag expresses
REMARKS = ((r"\b[Cc]orr|\bincor|\bimprop", "a corrupt form"), (r"\bprop", "the proper form"), (r"in comp", "in compounds"),
           (r"\brarely", "rare"), (r"in P\.", "in Persian"), (r"in Urdū", "in Urdū"))
NOTE_TAGS = {"nom.": "nom", "permissive": "permissive", "completive": "completive"}      # notes that Jambu has a tag for
VULGAR = re.compile(r"vulg|corr|pop|dialec|prov|colloq|rustic|Braj|incor")


@dataclass
class Row:
    key: str
    entry: Entry
    profile: str
    values: dict[str, str]
    links: list[tuple[str, str]] = field(default_factory=list)      # parents outside this dictionary, best first
    why: str = ""                                                   # the rule that found them
    by: str = ""                                                    # who stands behind them, if not Platts himself

    @property
    def stem(self) -> str:
        return STEMS[self.profile]


def locator(entry: Entry) -> str:
    """``platts1884[p. 12, entry 5]``: the printed page, and the number that the article has on DSAL's page."""
    record = entry.record
    last = record.article.page
    pages = f"p. {last}" if record.page == last else f"pp. {record.page}–{last}"
    return f"{KEY}[{pages}, entry {record.article.number}{record.part}]"


def credit(by: str, parent: str, entry: Entry) -> str:
    """Who made a link, as ``Link_Source`` has it: each work with the number of the parent, or Platts with the article."""
    places = {"CDIAL": f"CDIAL[{parent.split('-')[0]}]", "dedr": f"dedr[entry {parent.removeprefix('d')}]", KEY: locator(entry)}
    return ";".join(places.get(work, work) for work in by.split(";"))


def foreign(entry: Entry) -> bool:
    """Whether the book marks a word as Persian, Arabic, Turkish, English or Sanskrit alone."""
    letters = set(entry.record.letters.split())
    return bool(letters) and letters <= ABROAD | {"S"}


def installed(entry: Entry) -> bool:
    """A compound printed without a word class stays in the text of its article."""
    return not entry.merged_into and (not entry.sub or bool(entry.sub.word_class))


class Rows:
    def __init__(self, dictionary: Dictionary, links: dict[Entry, Link], linker=None, noted=frozenset()):
        self.dictionary, self.links, self.linker = dictionary, links, linker
        self.noted = noted                               # links with a status or a note of their own: (Entry_Key, parent)
        self.rows: list[Row] = []
        self.texts: list[dict[str, str]] = []
        self.log: Counter = Counter()
        self.placed: dict[Entry, Link] = {}              # the link that each entry's row gets
        self.apart: dict[Entry, str] = {}                # variants that keep a link of their own → "= X"

    # --------------------------------------------------------------------------- relations

    def parents(self, entry: Entry) -> list[Entry]:
        """The words an entry is formed from; an article's headword stands in for a compound that has no row."""
        out: list[Entry] = []
        for base in entry.derived_from:
            base = base.merged_into or base
            if not installed(base):
                base = base.derived_from[0]
            if base is not entry and base not in out:
                out.append(base)
        return out

    @staticmethod
    def main(entry: Entry) -> Entry | None:
        """The word with a row of its own that an entry is directly a variant of."""
        target = entry.variant_of and (entry.variant_of.merged_into or entry.variant_of)
        return target if target and installed(target) else None

    def root(self, entry: Entry) -> Entry:
        """The word that an entry hangs on as a variant: the end of its chain, or before it a word that stands apart."""
        seen = {entry}
        while (target := self.main(entry)) and target not in seen:
            entry = target
            seen.add(entry)
            if entry in self.apart:
                break
        return entry

    def settle(self) -> None:
        """Give each group of variants its link: that of its root, or the one that its variants agree on.

        A variant that keeps a link of its own stands apart, and the variants that hang on it go with it.  So does a
        word that the book marks as Persian, Arabic, Turkish, English or Sanskrit alone, with or without a link, beside
        an inherited Hindi word: it did not come down with that word.
        """
        direct: dict[Entry, list[Entry]] = defaultdict(list)
        roots: list[Entry] = []
        seen: set[Entry] = set()
        for entry in self.dictionary.entries:
            while entry not in seen:
                seen.add(entry)
                target = self.main(entry)
                if target is None:
                    roots.append(entry)
                    break
                direct[target].append(entry)
                entry = target
        for root in roots:                              # grows by the words that stand apart
            if root in self.apart:
                top = self.placed[root]
            else:
                below = [root]
                for word in below:
                    below += direct[word]
                top = self.links.get(root) or self.lent(root, [m for m in below[1:] if self.links.get(m)])
                self.placed[root] = top
            group = [root]
            for word in group:
                for member in direct[word]:
                    link = self.links.get(member) or Link()
                    same = link and top and link.kind == top.kind and link.parent.split("-")[0] == top.parent.split("-")[0]
                    other = top and top.kind == "reflex" and not same and foreign(member)
                    if not other and (not link or same or top and not self.firm(member, link)):
                        group.append(member)
                        continue
                    if not top and not root.sub:
                        self.log["variants with different links under a root without one"] += 1
                    self.placed[member] = link
                    self.apart[member] = f"= {root.form}"
                    roots.append(member)
                    self.log["variant with a link of its own" if link else "foreign word beside an inherited one"] += 1

    def lent(self, root: Entry, others: list[Entry]) -> Link:
        """The link that a main word without one takes from its variants, if they agree on the parent.

        None for a word formed from another one, or for one that was read by hand and left without a link: what the
        variant belongs to is then another word.  Nor does a Persian, Arabic, Turkish or English word take a parent in
        CDIAL.  A Sanskrit word is a loan in any case, even if its Hindi variant is inherited.
        """
        own, letters = self.links.get(root), set(root.record.letters.split())
        if root.sub or self.parents(root) or own is not None and own.rule.startswith("read by hand"):
            return Link()
        if len({self.links[m].parent.split("-")[0] for m in others}) != 1:
            return Link()
        kind = "borrowed" if "S" in letters else "reflex"
        found = next((self.links[m] for m in others if self.links[m].kind == kind), self.links[others[0]])
        if letters and letters <= ABROAD and CDIAL.fullmatch(found.parent):
            return Link()
        self.log["link taken from a variant"] += 1
        return replace(found, kind="borrowed", others=[(parent, "borrowed") for parent, _kind in found.others]) if "S" in letters else found

    @staticmethod
    def firm(member: Entry, link: Link) -> bool:
        """Whether a variant keeps a link that differs from its main word's.

        Not one that rests on the Sanskrit word in Platts's bracket alone, unless the article only says that the two
        words mean the same.
        """
        if link.rule.startswith("the cited word"):
            return member.reference == "equal"
        return "CDIAL" in link.rule or "by hand" in link.rule

    # -------------------------------------------------------------------------------- tags

    def loans(self, entry: Entry) -> list[str]:
        """``loanword loan:<Language>`` for a headword.

        A lender written down by hand counts before the article's own letters and bracket, also where the source word
        itself is not in Jambu.  It does not count for a second form that the book marks as foreign by itself.
        """
        root = entry if entry in self.apart else self.root(entry)
        link, own = self.placed.get(root) or Link(), self.links.get(root)
        if link.kind == "reflex":
            return []
        if root.sub:
            return loan_tags(entry.record.letters, brackets(entry))
        lender = link.lender if link else own.lender if own is not None else ""
        if lender and (root is entry or not foreign(entry)):
            return ["loanword"] if lender == "?" else ["loanword", f"loan:{lender}"]
        tags = loan_tags(root.record.letters, brackets(root)) or (loan_tags(entry.record.letters, brackets(entry)) if root is not entry else [])
        if not tags and link.kind == "borrowed" and CDIAL.fullmatch(link.parent):
            tags = ["loanword", "loan:Sanskrit"]
        return tags

    @staticmethod
    def lent_by(link: Link) -> list[str]:
        """The same for a compound or a second form with a link of its own, which is a loan from Sanskrit if no lender stands there."""
        return ["loanword", f"loan:{link.lender or 'Sanskrit'}"] if link.kind == "borrowed" else []

    # -------------------------------------------------------------------------------- rows

    def add(self, key: str, entry: Entry, word, **values: str) -> Row:
        row = Row(key, entry, word.profile, {name: "" for name in FIELDS})
        row.values |= {"Language_ID": LANGUAGE, "Form": word.form, "Source": locator(entry), "Entry_Key": key, **values}
        row.values["Etymology"] = paired(evenly(row.values["Etymology"]))
        notes = in_roman(evenly(row.values["Notes"])).split("; ")
        row.values["Notes"] = "; ".join(note for note in notes if note not in NOTE_TAGS)
        row.values["Tags"] = " ".join([row.values["Tags"], *(NOTE_TAGS[note] for note in notes if note in NOTE_TAGS)]).strip()
        if row.values["Notes"].lower() == row.values["Gloss"].lower():      # "A form of Durgā" is the meaning of ćāmuṇḍā too
            row.values["Notes"] = ""
        self.rows.append(row)
        return row

    def relate(self, row: Row, link: Link | None = None, variant_of: str = "", parts: list[Entry] = ()) -> None:
        """Write one kind of relation into a row, or leave the links to the etymology sidecar.

        ``Link_Source`` stays empty where the book itself says it.
        """
        if link:
            row.links = [(link.parent, link.kind), *link.others]
            row.why, row.by = link.rule, link.by
            if len(row.links) == 1 and NUMBER.fullmatch(link.parent) and (row.key, link.parent) not in self.noted:
                if link.kind == "reflex":
                    row.values["Parameter_ID"] = link.parent
                else:
                    row.values["Borrowed_From_Key"] = f"id:{link.parent}"
                row.values["Link_Source"] = credit(link.by, link.parent, row.entry)
        elif variant_of:
            row.values["Variant_Of_Key"] = variant_of
        elif parts:
            row.values["Derivation_Parent_Keys"] = "|".join(p.key for p in parts)
            if row.entry in self.dictionary.formed:         # the book does not say it
                row.values["Link_Source"] = CLAUDE

    @staticmethod
    def said(remark: str) -> tuple[list[str], list[str]]:
        """Tags and notes from the remark before a second spelling."""
        tags = remark_tags(remark)
        notes = [] if tags else [note for pattern, note in REMARKS if re.search(pattern, remark)]
        if "(?)" in remark:
            tags = [*tags, "uncertain"]
        return tags, notes

    def headword(self, entry: Entry) -> None:
        first, root = entry.spellings[0], self.root(entry)
        loans = self.loans(entry)
        notes = list(entry.notes)
        link = self.placed.get(entry)
        variant = root is not entry and entry not in self.apart
        parts = self.parents(entry)
        if entry.variant_of and root is entry:                          # a variant of a compound that has no row
            parts = parts or [entry.variant_of.derived_from[0]]
        if entry in self.apart and not any(n.startswith("=") for n in notes):
            notes.append(self.apart[entry])
        lead = entry.lead in (None, entry)
        shared = entry.lead is not None and not lead and (variant or bool(entry.lead.etymology))
        row = self.add(entry.key, entry, first, Gloss=entry.gloss, Native=native(first, first.profile),
                       Notes="; ".join(dict.fromkeys(notes)), Etymology="" if shared else entry.etymology,
                       Tags=" ".join(dict.fromkeys([*entry.tags, *loans])))
        self.relate(row, link, root.key if variant else "", parts)
        self.spellings(entry, row, root.key if variant else entry.key, loans)

    def spellings(self, entry: Entry, main: Row, target: str, loans: list[str]) -> None:
        """The other spellings of a headword: variants if they are forms of the same word."""
        shown = {house(entry.form, entry.profile): main}
        for number, word in enumerate(entry.spellings[1:], 2):
            form, scripts = house(word.form, word.profile), native(word, word.profile)
            if form in shown:                                           # only written differently
                known = shown[form].values
                known["Native"] = "; ".join(dict.fromkeys([*known["Native"].split("; "), *scripts.split("; ")])).strip("; ")
                self.log["spelling that is the same in Jambu's writing"] += 1
                continue
            tags, notes = self.said(word.remark)
            hindi = bool(re.search(r"\bH\b", word.remark)) and "H" not in entry.record.letters.split()
            same = kin(house(entry.form, entry.profile), form, bool(VULGAR.search(word.remark)), headword=True)
            own = self.linker.printed(form, entry.gloss) if self.linker and (hindi or not same) else Link()
            if own and self.placed.get(entry) and own.parent == self.placed[entry].parent and own.kind == self.placed[entry].kind:
                own = Link()
            variant = same and not own
            key = f"{entry.key}:{'variant' if variant else 'alternate'}:{number}"
            chosen = self.linker.chosen(key) if self.linker else Link()
            own = chosen or own
            if not variant or chosen:
                notes.append(f"= {entry.form}")
            kept = [t for t in entry.tags if t not in ("colloquial", "dialectal", "archaic", "poetic")]
            lent = self.lent_by(chosen) if chosen else [] if own.kind == "reflex" or hindi and not own else loans
            row = self.add(key, entry, word, Gloss=entry.gloss, Native=scripts, Notes="; ".join(notes),
                           Tags=" ".join(dict.fromkeys([*kept, *tags, *lent])))
            self.relate(row, own, target if variant else "")
            shown[form] = row
            self.log["second spelling, " + ("variant" if variant else "own link" if own else "no form of the same word")] += 1

    def compound(self, entry: Entry) -> None:
        first, parts, link = entry.spellings[0], self.parents(entry), self.links.get(entry) or Link()
        row = self.add(entry.key, entry, first, Gloss=entry.gloss, Notes="; ".join(dict.fromkeys(entry.notes)),
                       Etymology=entry.etymology, Tags=" ".join(dict.fromkeys([*entry.tags, *self.lent_by(link)])))
        self.relate(row, link, parts=parts)
        shown = {house(first.form, first.profile)}
        for number, word in enumerate(entry.spellings[1:], 2):
            form = house(word.form, word.profile)
            if form in shown:
                continue
            shown.add(form)
            tags, notes = self.said(word.remark)
            variant = kin(house(first.form, first.profile), form, bool(VULGAR.search(word.remark)))
            key = f"{entry.key}:{'variant' if variant else 'alternate'}:{number}"
            chosen = self.linker.chosen(key) if self.linker else Link()
            if not variant or chosen:
                notes.append(f"= {first.form}")
            own = class_tags(word.word_class) if word.word_class else [t for t in entry.tags if t not in ("compound", "multiword-expression")]
            own = [*own, word.joint] if word.joint else own
            lent = self.lent_by(chosen or (link if variant else Link()))
            new = self.add(key, entry, word, Gloss=entry.gloss, Notes="; ".join(notes), Etymology=word.origin,
                           Tags=" ".join(dict.fromkeys([*own, *tags, *lent])))
            self.relate(new, chosen, entry.key if variant else "", parts)

    # ------------------------------------------------------------------------------- texts

    def article(self, entry: Entry) -> None:
        """The full article, where it says more than the rows do."""
        article = entry.record.article
        meaning = markdown(article.text)
        if meaning and re.sub(r"\W+", " ", plain(article.text)).strip().casefold() != re.sub(r"\W+", " ", entry.gloss).strip().casefold():
            self.text(entry, 10, "definition", meaning)
        items = [f"- {markdown(sub.raw)}" for sub in article.subs]
        if items:
            self.text(entry, 11, "usage", "\n".join(items))

    def text(self, entry: Entry, position: int, kind: str, content: str) -> None:
        self.texts.append(dict(zip(TEXT_FIELDS, ("", entry.key, str(position), kind, "markdown", content, locator(entry)))))

    def build(self) -> "Rows":
        self.settle()
        for entry in self.dictionary.entries:
            self.headword(entry)
            if entry.lead in (None, entry):
                self.article(entry)
                for new in entry.compounds:
                    if installed(new):
                        self.compound(new)
        return self
