"""The installed rows: one for each word, its other spellings, and the other forms that an article names.

Every row gets at most one kind of relation: it is lent from a word, a form of one, or formed from one or more.
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, replace

from compounds import LITTLE, Compounds
from describe import markdown
from entries import KEY, LANGUAGES, Dictionary, Entry, Spelling, clean_roman
from extract import HERE, read_table
from parse import plain
from relate import Relator, same_word

STEM = "20270101-steingass-persian"
LANGUAGE = "Pers"
FIELDS = ("Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology",
          "Entry_Key", "Variant_Of_Key", "Borrowed_From_Key", "Derivation_Parent_Keys", "Tags", "Link_Source")
CLAUDE = "claude-opus-5-6"                                                              # who found the parts of the compounds
TEXT_FIELDS = ("Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source")

# the book's abbreviations in remarks on the origin, written out
SPELLED_OUT = [
    (r"\bv\. ?n\. (\d+) of\b", r"verbal noun (form \1) of"), (r"\bv\. ?n\. of\b", "verbal noun of"), (r"\bv\. ?n\.(?!\w)", "verbal noun"), (r"\bpl\. fem\. of\b", "feminine plural of"),
    (r"\bpl\. of\b", "plural of"), (r"\bdu\. of\b", "dual of"), (r"\b(?:fem|f)\. of\b", "feminine of"), (r"\bdim(?:in)?\. of\b", "diminutive of"), (r"\b[Ii]mp\. of\b", "imperative of"),
    (r"\bpart\. of\b", "participle of"), (r"\bcomp\. of\b", "comparative of"), (r"\bag\. of\b", "agent noun of"), (r"\bcontr\. of\b", "contraction of"), (r"\bpret\. of\b", "preterite of"),
    (r"\bcorr\. of\b", "corruption of"), (r"\bcorr\. from\b", "corrupted from"), (r"\bcaus\. of\b", "causative of"), (r"\bpass\. of\b", "passive of"), (r"\bcf\. ", "compare "), (r"\bprob\. ", "probably "), (r"\bm\. ?c\.,?", "modern colloquial"),
    (r"\bpoet\. ", "poetic "), (r"\bvulg\. ", "vulgar "), (r"\bin comp(?:os)?\. at the end of compounds", "at the end of compounds"), (r"\bin comp(?:os)?\.", "in compounds"),
    (r"\bS\.(?= |$|,|;)", "Sanskrit"), (r"\bZ\.(?= |$|,|;)", "Avestan"), (r"\b(?:G|Gr)\.(?= |$|,|;)", "Greek"), (r"\bP\.(?= |$|,|;)", "Persian"), (r"\b(?:A|Ar)\.(?= |$|,|;)", "Arabic"), (r"\bT\.(?= |$|,|;)", "Turkish"),
    (r"\bH\.(?= |$|,|;)", "Hindi"), (r"\bHeb\.(?= |$|,|;)", "Hebrew"), (r"\bSyr\.(?= |$|,|;)", "Syriac"), (r"\bPehl\.(?= |$|,|;)", "Pahlavi"), (r"\bFr\.(?= |$|,|;)", "French"), (r"\bIt\.(?= |$|,|;)", "Italian"),
    (r"\bL(?:at)?\.(?= |$|,|;)", "Latin"), (r"\bR\.(?= |$|,|;)", "Russian"), (r"\bE(?:ngl)?\.(?= |$|,|;)", "English"), (r"\bM\.(?= |$|,|;)", "Mongolian"), (r"\bPort\.(?= |$|,|;)", "Portuguese"),
]
SPELLED_OUT = [(re.compile(pattern), text) for pattern, text in SPELLED_OUT]
# brackets inside a meaning that say how far it can be trusted, or where a modern word comes from
DOUBT = re.compile(r"\((?:[^()]*\b(?:doubtful|unsupported|misreading|misprint|suspected)\b[^()]*)\)")
MODERN = re.compile(r"\(mm?\. ?cc?\.?\)")
MODERN_OF = re.compile(r"\([^()]*[,;] m\. ?c\.(?: from [^()]*)?\)")                     # "(of a play, m.c. from Fr. or E.)"
LENT = re.compile(r"(?P<of>[^{}]*, )?(?:m\. ?[cd]\.?,? ?)?(?P<said>(?:corr\. )?(?:from|for) (?:an? )?(?P<language>Fr|E|It|R|L|G)\.(?: or (?P<other>Fr|E|It|R)\.)?.*?)(?:, see .*)?"
                  r"|(?P<named>(?P<origin>Lat|G)\. .*), m\. ?c\.")                       # "(Lat. through R., m.c.)"
LENDERS = {"Fr": "French", "E": "English", "It": "Italian", "R": "Russian", "L": "Latin", "Lat": "Latin", "G": "Greek"}
REGIONAL = re.compile(r"\((in the (?:dialect|language|idiom) of [^()]+|in the \w+ dialect|dialectal)\)")
NAME = re.compile(r"^(?:\([^()]*\) )?(?:an? |the )?(?:proper name|pr\. ?n\.)", re.I)
IN_REMARKS = {**LANGUAGES, **LENDERS, "Ar": "Arabic", "Gr": "Greek", "Heb": "Hebrew", "Syr": "Syriac", "Engl": "English"}
LABELS = {"fem": "f", "f": "f", "pl": "pl", "du": "du", "dual": "du", "imp": "impv", "imper": "impv", "caus": "caus", "pass": "pass", "sing": "sg"}


@dataclass
class Row:
    key: str
    entry: Entry
    form: str
    kind: str                                               # "word" | "variant" | "alternate" | "form"
    values: dict[str, str]


@dataclass
class Plan:
    """A row before its relations are written."""
    key: str
    spelling: Spelling
    kind: str
    natives: list[str]
    tags: list[str]
    notes: list[str]


def spelled_out(remark: str) -> str:
    for pattern, text in SPELLED_OUT:
        remark = pattern.sub(text, remark)
    return re.sub(r"\s+", " ", remark).strip(" ,;")


def lenders(found: re.Match) -> list[str]:
    """The languages that a remark names as the source of a word.  G. is German in the words that the book calls modern."""
    named = [LENDERS[letter] for letter in (found["language"] or found["origin"], found["other"]) if letter]
    return ["German" if name == "Greek" and re.search(r"m\. ?c\.", found.group()) else name for name in named]


def simple(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().casefold()


class Rows:
    def __init__(self, relator: Relator, compounds: Compounds):
        self.r, self.c, self.d = relator, compounds, relator.d
        self.rows: list[Row] = []
        self.texts: list[dict[str, str]] = []
        self.plans: dict[int, list[Plan]] = {}
        with (HERE / "pages.csv").open(encoding="utf-8", newline="") as handle:
            self.begins = {int(row["Page"]): row["First_Entry_From"] for row in csv.DictReader(handle) if row["First_Entry_From"]}
        self.unprinted, self.printed = read_table(HERE / "unprinted.csv"), read_table(HERE / "corrections.csv")

    def locator(self, entry: Entry) -> str:
        """``steingass1892[p. 949]``, and for an article that runs over a page break ``steingass1892[pp. 948–949]``."""
        page, number = entry.at
        return f"{KEY}[pp. {self.begins[page]}–{page}]" if number == 1 and page in self.begins else f"{KEY}[p. {page}]"

    # ------------------------------------------------------------------------- which rows there are

    def hangs(self, other: Entry, entry: Entry) -> bool:
        return entry in (other.variant_of, other.borrowed_from, *other.derived_from)

    def plan(self, entry: Entry) -> list[Plan]:
        first = entry.spellings[0]
        out = [Plan(entry.key, first, "word", [first.native] if first.native else [], [], [])]
        shown = {first.form: out[0]}

        def add(spelling: Spelling, kind: str, tags=(), notes=()) -> None:
            if not spelling.form or spelling.form in shown:
                if spelling.form and spelling.native and spelling.native not in shown[spelling.form].natives:
                    shown[spelling.form].natives.append(spelling.native)
                return
            plan = Plan(f"{entry.key}:{kind}:{len(out) + 1}", spelling, kind, [spelling.native] if spelling.native else [], list(tags), list(notes))
            out.append(plan)
            shown[spelling.form] = plan

        for spelling in entry.spellings[1:] + entry.alternates:
            same = same_word(first.form, spelling.form)
            add(spelling, "variant" if same else "alternate", notes=[] if same else [f"= {first.form}"])
        for spelling in entry.further:
            same = same_word(first.form, spelling.form)
            own = [e for e in self.d.by_roman.get(spelling.form, ()) if e is not entry and (self.hangs(e, entry) or self.hangs(entry, e))]
            if not own:
                label = spelled_out(self.said(re.sub(r"^(?:or|also|and)\b ?|,$", "", spelling.label)))
                add(spelling, "variant" if same else "alternate", notes=[n for n in ([] if same else [f"= {first.form}"]) + [label] if n])
        for spelling in entry.others:
            tag = LABELS.get(re.match(r"\w*", spelling.label).group(), "")
            there = [e for e in self.d.by_roman.get(spelling.form, ()) if e is not entry]
            if any(self.hangs(e, entry) for e in there):
                continue
            free = [e for e in there if not (e.variant_of or e.borrowed_from or e.derived_from) and self.r.shared(entry, e) > .3]
            if free:
                free[0].derived_from = [entry]
                free[0].tags.append(tag)
                continue
            add(spelling, "form", tags=[tag] if tag else [])
        return out

    @staticmethod
    def said(label: str) -> str:
        """The remark before another pronunciation: "in Persian", "vulgar"."""
        label = re.sub(r"\b(?:pronounced|spelt|written|or|and|also|more|most|mostly|often|generally|commonly|usually|now|better)\b,?", "", label)
        return {"vulg.": "vulgar", "vulg": "vulgar", "poet.": "poetic", "prop.": "the proper form", "pop.": "popular", "P.": "in Persian", "in P.": "in Persian",
                "in Pers.": "in Persian"}.get(label.strip(" ,"), label.strip(" ,"))

    # ------------------------------------------------------------------------------- what a row says

    def remarks(self, entry: Entry) -> tuple[list[str], list[str], list[str], str]:
        """Tags, notes and remarks on the origin that stand inside the meanings, and the meanings without them."""
        tags, notes, origin, text = [], [], [], entry.text
        flat = text
        while flat != (shorter := re.sub(r"\([^()]*\)", "", flat)):
            flat = shorter
        one = ";" not in flat.strip(" ;")                                           # the remark is about the whole word
        modern = one and bool(MODERN_OF.search(text))
        for bracket in re.findall(r"\([^()]*\)", text):
            if found := LENT.fullmatch(bracket[1:-1]):
                said = plain(found["said"] or found["named"])
                origin.append(re.sub(r"\bG\.", "German", said) if "German" in lenders(found) else said)
                if one:
                    tags += ["loanword", *(f"loan:{language}" for language in lenders(found))]
                    modern |= bool(re.match(r"m\. ?[cd]", bracket[1:]))
                    text = text.replace(bracket, f"({found['of'].strip(' ,')})" if found["of"] else "")
        if one:
            if modern or MODERN.search(text):
                tags.append("colloquial")
                text = MODERN.sub("", text)
            if doubt := DOUBT.search(text):
                tags.append("uncertain")
                notes.append(re.sub(r"^this ", "", spelled_out(re.sub(r"\bq\. ?v\.", "", plain(doubt.group()[1:-1])))))
                text = text.replace(doubt.group(), "")
            if place := REGIONAL.search(text):
                notes.append(plain(place.group(1)))
                text = text.replace(place.group(), "")
        if NAME.search(plain(text)):
            tags.append("proper-noun")
        return tags, notes, origin, text

    def languages(self, entry: Entry) -> tuple[list[str], str]:
        """``loanword loan:Arabic`` for a capital letter before the article; for a small one a remark on the origin."""
        letter = entry.letter.split()
        if entry.word.kind == "formed":                                             # formed in Persian from a foreign word
            letter = [x.lower() for x in letter]
        tags, part = [], []
        for x in letter:
            if x.upper() in LANGUAGES:
                if x.isupper():
                    tags += ["loanword", f"loan:{LANGUAGES[x]}"]
                else:
                    part.append(LANGUAGES[x.upper()])
        if not tags and not (entry.borrowed_from or entry.variant_of or entry.derived_from):         # "(for A. {p:دودة}) a worm", no word of the book
            for relation in entry.relations:
                lender = next((IN_REMARKS.get(language) for language, _, _ in relation.targets), None)
                if relation.kind in ("short", "from") and lender and not any(re.search(r"\?|\b(?:prob|perh)", x) for x in entry.origin):
                    tags = ["loanword", f"loan:{lender}"]
            for remark in entry.origin:                                                 # "from G. στύραξ", "m.c. from Fr. or E."
                if (found := LENT.fullmatch(remark)) and "?" not in remark:
                    tags = ["loanword", *(f"loan:{language}" for language in lenders(found))]
                    tags += ["colloquial"] if remark.startswith("m.") else []
        return tags, f"partly or perhaps {' and '.join(part)}" if part else ""

    def shape(self, entry: Entry, form: str, parts: list[Entry]) -> list[str]:
        """Tags that follow from the form."""
        if " " in form:
            return ["multiword-expression"]
        members = re.split("-", form)
        if len(parts) > 1 and members[0] not in LITTLE and not re.fullmatch(r"(?:farā|firo|faro|wā|bāz|bī)", members[0]):
            return ["compound"]
        return ["verb"] if re.search("[dt]an$", form) and re.match(r"(?:\([^()]*\) )?[Tt]o (?!a |the |an )", plain(entry.sense)) else []

    # ------------------------------------------------------------------------------------ relations

    def key_of(self, target: Entry, entry: Entry) -> str:
        """The row of the spelling that is meant: sarishta is another form of sar-rishta, the second word of the article
        "sar-rasan, sar-rishta"."""
        plans = [p for p in self.plans[target.index] if p.kind in ("word", "alternate")]
        named = re.sub("[ -]", "", self.r.named.get((entry.index, target.index), ""))
        if exact := next((p.key for p in plans if re.sub("[ -]", "", p.spelling.form) == named), None):
            return exact
        longest = sorted(plans, key=lambda p: -len(p.spelling.form))
        return next((p.key for p in longest if p.spelling.form.rstrip("t") in entry.form), target.key)

    def root(self, entry: Entry) -> str:
        return self.key_of(entry.variant_of, entry) if entry.variant_of else entry.key

    def relate(self, values: dict[str, str], plan: Plan, entry: Entry) -> None:
        if plan.kind == "word":
            if entry.borrowed_from:
                values["Borrowed_From_Key"] = self.key_of(entry.borrowed_from, entry)
            elif entry.variant_of:
                values["Variant_Of_Key"] = self.root(entry)
            elif entry.derived_from:
                values["Derivation_Parent_Keys"] = "|".join(dict.fromkeys(self.key_of(parent, entry) for parent in entry.derived_from))
                values["Link_Source"] = CLAUDE * entry.worked_out
        elif plan.kind == "variant":
            values["Variant_Of_Key"] = self.root(entry)
        elif plan.kind == "form":
            values["Derivation_Parent_Keys"] = entry.key
        elif parts := self.own_parts(entry, plan):
            values["Derivation_Parent_Keys"] = "|".join(dict.fromkeys(self.key_of(parent, entry) for parent in parts))
            values["Link_Source"] = CLAUDE

    def own_parts(self, entry: Entry, plan: Plan) -> list[Entry]:
        """The members of a compound that an article names beside its headword: ḵẖāna-farosh, ḵẖāna-firosh."""
        if not re.search(r"[\s-]", plan.spelling.form):
            return []
        stand_in = replace(entry, spellings=[plan.spelling], variant_of=None, derived_from=[], borrowed_from=None)
        return [e for e in self.c.parts(stand_in) if e is entry or not self.c.comes_from(e, entry)]      # ḥūr, ḥūri bihishtī

    # ----------------------------------------------------------------------------------------- rows

    def write(self, entry: Entry) -> None:
        lent, partly = self.languages(entry)
        inside, said, origin, rest = self.remarks(entry)
        for n, plan in enumerate(self.plans[entry.index]):
            values = {name: "" for name in FIELDS}
            values |= {"Language_ID": LANGUAGE, "Form": plan.spelling.form, "Gloss": entry.gloss, "Native": "; ".join(plan.natives),
                       "Source": self.locator(entry), "Entry_Key": plan.key}
            self.relate(values, plan, entry)
            parts = entry.derived_from if plan.kind == "word" else [1, 2] if "|" in values["Derivation_Parent_Keys"] else []
            tags = [*(entry.tags if plan.kind != "form" else []), *plan.tags, *self.shape(entry, plan.spelling.form, parts), *inside, *lent]
            if re.match("A proper name", entry.gloss):
                tags.append("proper-noun")
            notes = [*plan.notes, *entry.notes, *said] if plan.kind != "form" else list(plan.notes)
            if not entry.gloss and (other := re.search(r"(?:=|for) ?\{p:([^{}]*)\}", entry.text)):       # a word that the book does not have
                notes.append(f"= {other.group(1)}")
            if n == 0:
                for row in self.unprinted.get(entry.at, ()):
                    if row["Vowels_Known"] == "no" and not entry.word.part:
                        tags.append("uncertain")
                        notes.append("the book prints no vowels")
                for row in self.printed.get(entry.at, ()):
                    if row["Printed"] and plan.spelling.form in clean_roman(re.sub("<[^>]*>", "", row["Replace"])):
                        notes.append(f"printed {re.sub('<[^>]*>', '', row['Find']).strip(' ;,')}")
                values["Etymology"] = "; ".join(dict.fromkeys(filter(None, [partly, *map(spelled_out, [*entry.origin, *origin])])))
            values["Notes"] = "; ".join(dict.fromkeys(note for note in notes if note and simple(note) != simple(entry.gloss)))
            values["Tags"] = " ".join(dict.fromkeys(tag for tag in " ".join(tags).split()))
            self.rows.append(Row(plan.key, entry, plan.spelling.form, plan.kind, values))
        self.describe(entry, rest)

    def describe(self, entry: Entry, rest: str) -> None:
        """The full meanings where they say more than the row, and the phrases."""
        if entry.text and simple(plain(rest)) != simple(entry.gloss) and entry.meaning_of is None:
            self.text(entry, 10, "definition", markdown(entry.text))
        if phrases := [f"- {text}" for phrase in entry.word.phrases if (text := markdown(phrase).strip(" ,;"))]:
            self.text(entry, 11, "usage", "\n".join(phrases))

    def text(self, entry: Entry, position: int, kind: str, content: str) -> None:
        self.texts.append(dict(zip(TEXT_FIELDS, ("", entry.key, str(position), kind, "markdown", content, self.locator(entry)))))

    def build(self) -> "Rows":
        for entry in self.d.entries:
            self.plans[entry.index] = self.plan(entry)
        for entry in self.d.entries:
            self.write(entry)
        return self


def build() -> Rows:
    relator = Relator(Dictionary())
    relator.resolve()
    relator.connect()
    compounds = Compounds(relator)
    compounds.apply()
    return Rows(relator, compounds).build()
