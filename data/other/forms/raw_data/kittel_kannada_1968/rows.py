"""Turn the dictionary into Jambu rows and an audit.

Every entry gives a row, under the key ``kittel1968:p<page of the digital edition>:e<number on it>``. Rows of their own, with
the key of the entry before theirs, get

- ``:variant:<n>`` other spellings of the word that have no entry,
- ``:inflection:<n>`` the participles, plurals and cases that the book prints as whole words,
- ``:form:<n>`` forms that it gives with a meaning of their own (ಶೀಘ್ರಂ "quickly" under ಶೀಘ್ರ "quick"),
- ``:sub:<n>`` the compounds that run on under the entry, if they have a meaning and are no sentences.

Twenty entries for letters and syllables give no row. The audit has a line for each entry, compound, spelling, form and
reference, with what became of it.
"""

from __future__ import annotations

import re
from collections import defaultdict

from formation import Formation
from kannada import roman, sounds, spelling
from markup import KANNADA
from model import (
    LANGUAGES, SOURCE, Dictionary, Word, comparison, definition, forms_of, is_same_word, means_to_do, second_reading, shares,
    tight, words_of,
)
from references import REFERENCE

LANGUAGE = "Kannada"
COLUMNS = (
    "Language_ID Parameter_ID Form Gloss Native Phonemic Notes Source Cognateset Etymology Entry_Key Variant_Of_Key"
    " Borrowed_From_Key Derivation_Parent_Keys Tags Link_Source"
).split()
CLAUDE = "claude-opus-5-6"                                       # the version that made links.tsv, formed.tsv and anchors.tsv
AUDIT_COLUMNS = "Entry Page Column Type Kind Native Outcome Rule Evidence".split()
LONGEST_COMPOUND = 4                                             # words; what is longer is a sentence or a proverb
LETTERS = {"p346:e2", "p346:e3", "p619:e28"}                     # the signs ೱ and ೲ, and "ಙ್. ಂ": no sound can be given
# "ಯಿ. for Kannaḍa words with this initial see ಇ": a remark on the spelling of other words
SYLLABLES = set(
    """p287:e19 p535:e3 p536:e27 p612:e15 p708:e15 p715:e15 p806:e11 p964:e11 p967:e21 p1399:e15 p1399:e22 p1502:e12 p1502:e16
    p1511:e37 p1512:e5 p1679:e2 p1780:e16""".split()
)

REGIONS = {                                                      # Kittel's label → (dialect tag, name in a note)
    "My": ("dialect:Kannada:keed_my:Mysore", "Mysore"),
    "S. Mhr": ("dialect:Kannada:keed_smhr:Southern%20Maratha%20country", "Southern Maratha country"),
    "Mg": ("dialect:Kannada:kittel_mg:Mangalore", "Mangalore"),
    "Bḍ": ("dialect:Kannada:kittel_bd:B%C4%93%E1%B8%8Das%20of%20Dharwar", "Bēḍas of Dharwar"),
}
WIDELY_USED = {"C", "book"}                                      # used by all Kannada people, or quoted from a book
GRAMMAR = {"v. t": "tr verb", "v.t": "tr verb", "v. i": "intr verb", "v.i": "intr verb", "adj": "adj", "fem": "f", "dual": "du"}
FORM_TAGS = (                                                    # words of a label such as "3rd person singular imperfect"
    ("1st person singular", "1sg"), ("2nd person singular", "2sg"), ("3rd person singular", "3sg"),
    ("1st person plural", "1pl"), ("2nd person plural", "2pl"), ("3rd person plural", "3pl"), ("3rd person", "3sg"),
    ("fem", "f"), ("masculine", "m"), ("neuter", "n"), ("dual", "du"), ("plural", "pl"), ("singular", "sg"),
    ("genitive", "gen"), ("gen.", "gen"), ("dative", "dat"), ("accusative", "acc"), ("locative", "loc"), ("ablative", "abl"),
    ("instrumental", "instr"), ("nominative", "nom"), ("infinitive", "inf"), ("imperative", "impv"), ("future", "fut"),
    ("imperfect", "pret"), ("negative", "neg"), ("relative", "relative"), ("past participle", "pp"), ("present", "pres"),
    ("participle", "participle"), ("honorific", "honorific"),
)  # fmt: skip
NAMES_A_LANGUAGE = re.compile("|".join(sorted(set(LANGUAGES.values()))))
DOUBTED = {                                                      # rule of a link → the relation that the parser marks
    "Tbh. of": "tadbhava of", "fr.": "from", "P. p. of": "participle of", '"="': "equals", '"=" a compound': "equals",
}  # fmt: skip
PARTICIPLES = {"relative": ("relative participle", "relative participle"), "": ("past participle", "pp")}
# Evidence of a link that leads to no Sanskrit word: Turner's reconstructions, and words of a language of today
NOT_SANSKRIT = re.compile(
    r"\*|(?:(?:Old )?Marathi|Hindi|Hindustani|Panjabi|Assamese|Prakrit|Persian|Arabic|Syriac|Turkish|Portuguese|English|Latin|Tamil"
    r"|Telugu)\b"
)

OWN_SET = re.compile(r"(?:id:)?j\d+")                             # a set of Jambu's own (data/cognate-sets)

# How the second member of a compound can differ from the word alone: ಗಲ್ಲು stands for ಕಲ್ಲು, ಯೆಣ್ಣೆ for ಎಣ್ಣೆ.
SANDHI = {"ಗ": "ಕ", "ಜ": "ಚಸ", "ಡ": "ಟ", "ದ": "ತ", "ಬ": "ಪ", "ವ": "ಪಬಮ"}
GLIDES = "ಯವ"
VOWELS = dict(zip("ಾಿೀುೂೃೆೇೈೊೋೌ", "ಆಇಈಉಊಋಎಏಐಒಓಔ"))
_EVENT = re.compile(                                             # "surprise to arise", "the eyes to turn round"
    r"(?:\([^)]*\)\s*)?(?:(?!(?:who|which|that|for|so|as|up|according)\b)[\w'’-]+,?\s+){0,5}?(?<!ed )(?<!ing )(?<!due )(?<!given )"
    r"(?<!near )(?<!close )(?<!equal )(?<!similar )(?<!respect )(?<!regard )to\s+"
    r"(?!(?:th\w+|an?|one|any|it|its|wh\w+|h\w\w?)\b)[a-z]"
)  # fmt: skip


def cited(target: str) -> str:
    """An entry of Turner (CDIAL), of the Dravidian dictionary (DEDR), of its appendix or of Emeneau and Burrow's list of loans
    (DBIA), as the tables cite it. Empty for the word of another dictionary."""
    named = re.fullmatch(r"(da|dbia|d|)(\d+)([A-Za-z]?(?:\([a-z]\))?(?:-\d+)?)", target)
    if not named:
        return ""
    work, number, rest = named.groups()
    form = {"": "CDIAL[{}]", "d": "dedr[entry {}]", "da": "dedr[appendix entry {}]", "dbia": "dbia[no. {}]"}[work]
    return form.format(number if work == "dbia" else number + rest)          # a letter after a number of DBIA is Jambu's


def before_sandhi(member: str) -> list[str]:
    """The words that the second member of a compound can stand for."""
    first, rest = member[0], member[1:]
    out = [letter + rest for letter in SANDHI.get(first, "")]
    if first in GLIDES:
        out.append(VOWELS[rest[0]] + rest[1:] if rest[:1] in VOWELS else "ಅ" + rest)
    return out


def form_tags(label: str) -> list[str]:
    """ "the present relative participle of" gives relative, pres, participle."""
    label, out = label.lower(), []
    for words, tag in FORM_TAGS:
        if words in label:
            out.append(tag)
            label = label.replace(words, " ")
    return out


def bare_label(label: str) -> str:
    """ "its plural is", "the plural form of -" → "plural"."""
    label = re.sub(r"^(?:the|its|a|an)\s+|\s*(?:\bof\b.*|\bis\b|\balso\b|\bonce\b|\bform\b|appears|as|-|\s)+$", "", label.strip())
    label = re.sub(r"^(\w+?)s$", r"\1", re.sub(r"\s+", " ", label.strip()))
    return {"gen.": "genitive", "fem.": "feminine"}.get(label, label).lower()


class Rows:
    def __init__(self, words: Dictionary, members: list[dict], formation: Formation, places: list[dict]):
        self.words = words
        self.formation = formation
        self.places = {row["Target"]: row["Source"] for row in places}   # {word of another dictionary: its page there}
        targets = {row["Target"] for row in words.links.values() if row["Target"]}
        elsewhere = {target for target in targets if not cited(target) and not OWN_SET.fullmatch(target)}
        if elsewhere != set(self.places):
            raise SystemExit(f"cited.tsv lacks words of links.tsv, or has others: {sorted(elsewhere ^ set(self.places))}")
        self.usual = {(row["Compound"], row["Member"], row["Class"]): row["Entry"] for row in members}
        self.rows: list[dict] = []
        self.audit: list[list[str]] = []
        self.spelled: dict[str, dict[str, str]] = defaultdict(dict)      # {root: {spelling: the entry that has it}}
        self.explained: dict[str, Word] = {}                     # {compound: the entry that says "see s." its headword}
        self.repeated: dict[str, Word] = {}                      # {entry: the compound without a row that it stands for}
        for word in words.words:
            self.spelled[words.root(word)].setdefault(spelling(word.native), word.key)
            if under := words.printed_under(word):
                self.explained[under.key] = word
        self.used = set()                                        # lines of members.tsv that decided something
        self.instead: dict[str, str] = {}                        # {compound without a row: the entry that stands for it}

    def build(self) -> None:
        for word in self.words.words:
            for compound in self.words.compounds[word.key]:
                self._link_repeated(compound)
        for word in self.words.words:
            if word.key not in LETTERS | SYLLABLES:
                self.formation.link(word)
        self.formation.check()
        for word in self.words.words:
            self._entry(word)
        unused = [key for key in self.usual if key not in self.used]
        if unused:
            raise SystemExit(f"members.tsv has lines that decide nothing: {unused}")

    def _link_repeated(self, compound: Word) -> None:
        """A compound that gives no row, because it is also an entry of its own or has no meaning: the entry hangs on the
        members of the compound."""
        why = self._no_row(compound, self.words.meaning(compound))
        entry = why and (self.words.by_id.get(why[1]) or self.explained.get(compound.key))
        if entry:
            self.repeated[entry.key] = compound
        if not entry or entry.link and entry.link[1] != [compound.key]:
            return
        members = [member for member in self._members(compound)[0] if member is not entry]
        alone = compound.repeated or members and all(member.is_affix for member in members)
        kind = "derived" if alone else "compound"
        entry.link = None
        keys = [compound.head.key, *(member.key for member in members)]
        self.words.hang(entry, kind, keys, "printed as a compound", compound.head.native)

    def citations(self) -> list[tuple[str, str, str]]:
        """The texts that the book cites for each row: [("kittel1968:p7:e8", "Bp.", "40, 48; 18, 94"), …].

        What it cites for a compound without a row counts for the entry that the compound has of its own, or for its headword.
        """
        places: dict[str, dict[str, list[str]]] = {row["Entry_Key"]: defaultdict(list) for row in self.rows}
        for word in self.words.words:
            compounds = enumerate(word.record.get("compounds", []), 1)
            for key, record in [(word.key, word.record), *((f"{word.key}:sub:{number}", each) for number, each in compounds)]:
                if f"{SOURCE}:{key}" not in places:
                    key = self.instead.get(key, word.key)
                for text, *place in record.get("cited", []) if word.key not in LETTERS | SYLLABLES else []:
                    places[f"{SOURCE}:{key}"][text] += place
        return [(key, text, "; ".join(dict.fromkeys(of))) for key, texts in places.items() for text, of in texts.items()]

    # ------------------------------------------------------------------ rows

    def _add(self, word: Word, key: str, form: str, native: str, gloss: str, tags: list[str], *, link=None, notes=(), etymology=(), made_by=""):
        row = dict.fromkeys(COLUMNS, "")
        row |= {
            "Language_ID": LANGUAGE, "Form": form, "Gloss": gloss, "Native": native, "Source": word.source,
            "Entry_Key": f"{SOURCE}:{key}", "Notes": "; ".join(notes), "Etymology": "; ".join(filter(None, etymology)),
            "Tags": " ".join(dict.fromkeys(" ".join(tags).split())), "Link_Source": made_by,
        }  # fmt: skip
        if link:
            kind, targets = link
            column = {"dedr": "Parameter_ID", "borrowed": "Borrowed_From_Key", "derived": "Derivation_Parent_Keys"}
            if kind == "borrowed":
                targets = [target if ":" in target else f"id:{target}" for target in targets]      # or a row of another source
            elif kind != "dedr":
                targets = [f"{SOURCE}:{target}" for target in targets]
            row[column.get(kind, "Derivation_Parent_Keys" if kind == "compound" else "Variant_Of_Key")] = "|".join(targets)
        self.rows.append(row)

    def _report(self, word: Word, kind: str, native: str, outcome: str, rule: str = "", evidence: str = "", key: str = "") -> None:
        page, column = word.place
        size = "loan" if word.is_loan else "native"
        self.audit.append([key or word.key, str(page), str(column), size, kind, native, outcome, rule, evidence])

    # ------------------------------------------------------------------ entries

    def _entry(self, word: Word) -> None:
        if word.key in LETTERS | SYLLABLES:
            why = "a letter of the alphabet" if word.key in LETTERS else "a remark on the spelling of other words"
            self._report(word, "entry", word.native, "no row", why)
            return
        gloss = definition(self.words.meaning_of_family(word))
        notes, tags = self._notes(word), self._tags(word)
        self._add(
            word, word.key, word.form, word.native, gloss, tags,
            link=word.link, notes=notes, etymology=self._etymology(word), made_by=self._made_by(word),
        )  # fmt: skip
        refused = self.words.links.get(word.key, {"Rule": "", "Evidence": ""})
        rule, evidence = word.reasons[-1] if word.link else (refused["Rule"], refused["Evidence"])
        outcome = f"{word.link[0]} {'|'.join(word.link[1])}" if word.link else "no link"
        self._report(word, "entry", word.native, outcome + ("" if gloss else ", no meaning"), rule, evidence)
        self._children(word, word.key, gloss, tags)
        for key, native, why in self.words.left_out:
            if key.startswith(word.key + ":"):
                self._report(word, "compound", native, "no row", "corrected by hand", why, key)
        for compound in self.words.compounds[word.key]:
            self._compound(compound)

    def _made_by(self, word: Word) -> str:
        """Who made a link that the book does not state: the entry or word of another work that it leads to, and Claude. Claude
        alone for a set of Jambu's own, and nothing for what the book says itself ("=", "Tbh. of", "fr.", the parts of a word)."""
        if not word.link:
            return ""
        kind, targets = word.link
        if kind in ("dedr", "borrowed") and not OWN_SET.fullmatch(targets[0]):
            return f"{cited(targets[0]) or self.places[targets[0]]};{CLAUDE}"
        return CLAUDE if kind in ("dedr", "borrowed") or word.reasons[-1][0] in ("formed from", "by hand") else ""

    def _tags(self, word: Word) -> list[str]:
        out = []
        kind = word.link[0] if word.link else ""
        if kind in ("derived", "compound"):
            out.append(kind)
        elif kind == "variant" and word.reasons[-1][0] != "Tbh. of":
            out.append("alternate")
        elif kind == "participle":
            out.append(PARTICIPLES.get(word.record.get("participle_kind", ""), PARTICIPLES[""])[1])
        for label, _ in forms_of(word):
            out += form_tags(label)
        out += self._common_tags(word)
        if word.repeated or (under := self.words.printed_under(word)) and under.repeated:
            out.append("reduplicated")
        if word.is_loan and not self._is_dravidian(word):
            out.append("loanword")
            if self._names_sanskrit(word):
                out.append("loan:Sanskrit")
        start, end = word.native.startswith("-"), word.native.endswith("-")
        if start or end:
            out.append("infix" if start and end else "suffix" if start else "prefix" if word.is_loan else "stem")
        if self._is_doubtful(word):
            out.append("uncertain")
        return out

    def _is_dravidian(self, word: Word) -> bool:
        """Whether the word, or the one that it is a spelling of, is linked to a set of the Dravidian dictionary. Kittel prints
        a few hundred of these as loans; what he says about them stays in Etymology."""
        link = self.words.by_id[self.words.root(word)].link
        return bool(link and link[0] == "dedr" and re.match(r"[dj]\d", link[1][0]))

    @staticmethod
    def _names_sanskrit(word: Word) -> bool:
        """A Tadbhava, or a loan from a word that Turner found in a text: his headwords with an asterisk are not Sanskrit, and
        a word whose evidence begins with a language of today came through that language."""
        linked = bool(word.link and word.link[0] in ("borrowed", "dedr"))
        return bool(word.tadbhava_of or word.is_tadbhava or linked and not NOT_SANSKRIT.match(word.reasons[-1][1]))

    def _is_doubtful(self, word: Word) -> bool:
        """Whether the book puts a question mark or "probably" to the relation that became the word's link, or links.tsv
        calls the link uncertain."""
        if not word.link:
            return False
        kind, targets = word.link
        rule = word.reasons[-1][0]
        if rule.endswith(", uncertain"):
            return True
        if DOUBTED.get("Tbh. of" if kind == "borrowed" else rule) in word.doubts:
            return True
        target = self.words.by_id.get(targets[0])                # "A (= B ?)", and B hangs on A
        return bool(rule == '"="' and target and "equals" in target.doubts) and any(
            self.words.resolve(target, *reference[:2]) is word for reference in target.equals
        )

    def _common_tags(self, word: Word) -> list[str]:
        """The tags of an entry or a compound that its other spellings share."""
        out = [tag for label in word.grammar for start, tag in GRAMMAR.items() if label.startswith(start)]
        regions, _ = self._regions(word)
        if any(label == "colloq" for label, _ in word.regions):
            out.append("colloquial")
        if any(re.match(r"a proper name\b", sense) for sense in word.senses) and len(word.senses) == 1:
            out.append("proper-noun")
        return out + regions

    def _regions(self, word: Word) -> tuple[list[str], list[str]]:
        """A word that only people of one region use gets the tag of that region; if this is said of some of its meanings,
        a note names them."""
        labels = defaultdict(set)
        for label, sense in word.regions:
            labels[sense].add(label)
        count = max(1, len(word.senses))
        only = [set() if labels[sense] & WIDELY_USED else labels[sense] & set(REGIONS) for sense in range(1, count + 1)]
        everywhere = all(only)
        tags = [REGIONS[name][0] for name in REGIONS if everywhere and any(name in names for names in only)]
        notes = []
        if any(only) and (not everywhere or any(names != only[0] for names in only)):
            for name in REGIONS:
                senses = [str(sense) for sense, names in enumerate(only, 1) if name in names]
                if senses:
                    notes.append(f"{REGIONS[name][1]} in {'sense' if len(senses) == 1 else 'senses'} {_listed(senses)}")
        return tags, notes

    def _notes(self, word: Word) -> list[str]:
        out = []
        for reference in word.participle_of[:1]:
            kind = PARTICIPLES.get(word.record.get("participle_kind", ""), PARTICIPLES[""])[0]
            out.append(f"{kind} of {_named(reference)}")
        for label, references in forms_of(word):
            out.append(f"{bare_label(label)} of {', '.join(map(_named, references))}")
        for relation in word.relations:
            label = re.sub(r"^(?:and )?(?:also )?(?:of which it is )?(?:an?|the)?\s*", "", relation[0].strip())
            label = label.replace("o. r.", "other reading").replace("mistake", "misspelling").removesuffix(" of")
            label = label.replace("Sk.", "Sanskrit").replace("MS.", "manuscript")
            if re.match("one of the", label):
                continue
            target = roman(relation[1]) if len(relation) > 1 else _named(word.equals[-1]) if word.equals else ""
            if target:
                out.append(f"{label} of {target}")
        out += [*word.note, *self._regions(word)[1]]
        if not any(self.words.meaning(word)) and not word.link:
            named = re.match(rf"{KANNADA}+(?:, {KANNADA}+)*", (word.explained_by.get("1") or [""])[0])
            if named:
                out.append(f"explained by {roman(named[0])}")
        if word.added:
            out.append("added in the revised edition")
        out += [f"revised edition: {remark}" for remark in word.remarks]
        for compound in self.words.compounds.get(word.key, []):
            out += [f"revised edition: {remark}" for remark in compound.remarks if compound.key.endswith(":sub:0")]
        return out

    # ------------------------------------------------------------------ what the book says about the origin

    def _etymology(self, word: Word) -> list[str]:
        out = []
        if word.division:
            out.append(" + ".join(re.sub(r"\s", "", part) for part, _ in word.division))
        doubts = word.doubts
        if word.tadbhava_of:
            perhaps = "perhaps a " if "tadbhava of" in doubts else ""
            out.append(f"{perhaps}Tadbhava of {_listed([_named(ref) for ref in word.tadbhava_of], 'or')}")
        elif word.is_tadbhava:
            out.append("Tadbhava")
        origins = word.record.get("from", [])
        if origins:
            out.append(("perhaps from " if "from" in doubts else "from ") + _listed([_named(ref) for ref in origins], "and"))
        if any(re.search("one of the tatsamas", relation[0], re.I) for relation in word.relations):
            out.append("one of the Tatsamas")
        out += self._equations(word)
        return [*out, *self._comparisons(word), *self._pointers(word)]

    def _comparisons(self, word: Word) -> list[str]:
        """The words of other languages. In "Te. ಅಲುಗು, to be angry; ಅಲಕೆ, anger" the second word is Telugu as well, but in
        "Mhr., H. ಜಾಜಮ; ಆಸನ Cb." it is the Kannada explanation of a source."""
        out = []
        for each in filter(None, (word, self.repeated.get(word.key))):
            follows = False
            for printed in each.cognates:
                text = comparison(printed)
                if NAMES_A_LANGUAGE.search(text):
                    follows = bool(re.search(KANNADA, printed))
                elif not follows or not re.match(KANNADA, printed) or REFERENCE.search(printed):
                    continue
                out.append(text)
        return ["cf. " + "; ".join(dict.fromkeys(out))] if out else []

    def _equations(self, word: Word) -> list[str]:
        """The words after "=" that are not linked, because they are other words of the same meaning or not found."""
        out, rest = [], []
        for reference in word.equals:
            other = self.words.resolve(word, *reference[:2])
            if other and (self._root(other) == self._root(word) or word.link and other.key in word.link[1]):
                self._report(word, "=", reference[0], "same word", "", other.key)
            elif not other and self._is_spelling(word, reference[0]):
                continue                                         # gets a row as another spelling
            else:
                rest.append(_named(reference))
                self._report(word, "=", reference[0], "named only", "", other.key if other else "no entry")
        if rest:
            out.append(("perhaps = " if "equals" in word.doubts else "= ") + ", ".join(dict.fromkeys(rest)))
        for sense, references in word.equals_in.items():
            out.append(f"sense {sense} = " + ", ".join(dict.fromkeys(_named(ref) for ref in references)))
        return out

    def _pointers(self, word: Word) -> list[str]:
        out = []
        for text in map(str.strip, word.see):
            if text.startswith("cf. ") and NAMES_A_LANGUAGE.search(comparison(text)):      # "cf. ಚಪ್ಪರಿಸು 1, T. ಚುವೈ"
                out.append(comparison(text))
                continue
            named = re.match(rf"(see|cf\.|=)\s+(?:also\s+)?((?:-?{KANNADA}+-?(?:\s*\d+)?(?:,\s*|\s*&\s*|\s*\?$|$))+)", text)
            if not named:
                continue
            names = re.sub(r"\s+\?", "?", roman(re.sub(r"\s+", " ", named[2])).strip(" ,&"))
            if named[1] == "cf.":
                out.append(f"cf. {names}")
            elif not any(self.words.meaning(word)) and not word.link:
                out.append(f"{named[1]} {names}")
        return list(dict.fromkeys(out))

    # ------------------------------------------------------------------ spellings and forms

    def _root(self, word: Word) -> str:
        return word.key if word.head else self.words.root(word)

    def _is_spelling(self, word: Word, native: str) -> bool:
        """Not if it is divided: "ಅಗಿಲಿಲಿ. = ಅಗಿಲ್-ಇಲಿ"."""
        if "-" in native.strip("-") or (word.key, native) in self.words.other_words:
            return False
        return is_same_word(word.form.strip("-"), roman(native).strip("- "), not word.is_loan)

    def _children(self, word: Word, key: str, gloss: str, tags: list[str]) -> None:
        shared = ["loanword"] * ("loanword" in tags) + ["loan:Sanskrit"] * ("loan:Sanskrit" in tags) + self._common_tags(word)
        self._spellings(word, key, gloss, shared)
        self._inflections(word, key, gloss, shared[:1] if "loanword" in tags else [])
        self._derived(word, key)

    def _no_spelling(self, word: Word, native: str) -> str:
        """Why what stands beside a word is not another spelling of it: "ಅಗಿಲಿಲಿ, ಅಗಿಲ್-ಇಲಿ", "ನುಣ್ಗದಿರ್, ಕದಿರ್"."""
        if "-" in native.strip("-"):
            return "parts of the word"
        if not word.head:
            return ""
        if tight(native) == tight(word.native):
            return "the same spelling"
        if spelling(native) == spelling(word.head.native):
            return "the headword"
        whole, end = sounds(re.sub(r"[\s-]", "", word.form)), sounds(roman(native))
        if len(whole) > len(end) + 1 and whole[len(whole) - len(end) + 1 :] == end[1:]:
            return "the last member"
        return "" if self._is_spelling(word, native) else "not the same word"

    def _spellings(self, word: Word, key: str, gloss: str, shared: list[str]) -> None:
        known = self.spelled[self._root(word)]
        found: list[tuple[str, str, str]] = []                   # (native, form, where it stands)
        if not word.head:
            if reading := second_reading(word.record.get("roman", "")):
                found.append((word.native, reading, "second reading of the headword"))
            if also := self.words.extra_spelling.get(word.key):
                found.append((also, roman(also), "beside the headword"))
        for native in word.spellings:
            why = self._no_spelling(word, native)
            if why:
                self._report(word, "spelling", native, "no row", why, key=key)
            else:
                found.append((native, roman(native), "after the headword"))
        for reference in word.equals:
            if not self.words.resolve(word, *reference[:2]) and self._is_spelling(word, reference[0]):
                found.append((reference[0], roman(reference[0]), '"=", without an entry'))
        number = 0
        link, tags, notes = ("variant", [key]), ["alternate", *shared], []
        verb = self.words.by_id[word.link[1][0]] if word.link and word.link[0] == "participle" else None
        if verb:                                                 # "ಕುನಿ 2. = ಕುನಿದು. P. p. of ಕುನಿ 1": the full form of the participle
            kind, tag = PARTICIPLES.get(word.record.get("participle_kind", ""), PARTICIPLES[""])
            link, tags, notes = word.link, [tag, *shared], [f"{kind} of {verb.form}"]
        for native, form, place in found:
            if verb and spelling(native) in map(spelling, verb.participles):
                self._report(word, "spelling", native, "no row", "has a row under the verb", key=key)
                continue
            entry = known.get(spelling(native)) or self._own_entry(word, native)
            if entry and form == roman(native):
                outcome = ("entry of its own", "", entry) if entry in self.words.by_id else ("no row", "has a row", entry)
                self._report(word, "spelling", native, *outcome, key=key)
                continue
            number += 1
            known[spelling(native)] = f"{key}:variant:{number}"
            self._add(word, f"{key}:variant:{number}", form.strip(" "), native, gloss, tags, link=link, notes=notes)
            self._report(word, "spelling", native, "row", place, key=f"{key}:variant:{number}")

    def _own_entry(self, word: Word, native: str) -> str:
        """The entry of this spelling that is the same word: it hangs on this one (ಏತ from ಏಱುತ) or names it (ಅಕ್ಷನ್ತೆ, "Tbh. of
        ಅಕ್ಷತ"), or both are loans of one origin (ಗೋದಿ beside ಗೋಧಿ)."""
        for other in self.words.spelled.get(spelling(native), []):
            if other.link and word.key in other.link[1]:
                return other.key
            if other.is_loan and word.is_loan and (self._names(other, word) or self._same_origin(other, word)):
                return other.key
        return ""

    def _names(self, word: Word, other: Word) -> bool:
        named = [*word.equals, *word.tadbhava_of, *word.participle_of]
        return any(self.words.resolve(word, *reference[:2]) is other for reference in named)

    def _same_origin(self, word: Word, other: Word) -> bool:
        if word.head or other.head:
            return False                                         # a compound comes from its members
        one, two = (self.words.by_id[self.words.root(each)].link for each in (word, other))
        return bool(one) and one == two and one[0] in ("borrowed", "dedr")

    def _inflections(self, word: Word, key: str, gloss: str, shared: list[str]) -> None:
        found: list[tuple[str, str]] = [("past participle", native) for native in word.participles] if not word.head else []
        for label, text in word.forms:
            name = bare_label(label)
            listed = re.match(rf"-?{KANNADA}+(?:, {KANNADA}+)*", text.strip())
            of = re.search(r"\bof\b", label) or not form_tags(name)
            if of or not listed or re.search(r"declension|conjugation|with$|base", label):
                if not forms_of(word):
                    self._report(word, "form", text[:40], "no row", f"label: {label}", key=key)
                continue
            found += [(name, native) for native in listed[0].split(", ")]
        above = {native for _, text in word.head.forms for native in re.findall(f"{KANNADA}+", text)} if word.head else set()
        number = 0
        for name, native in found:
            if native in above:
                self._report(word, "form", native, "no row", "has a row under the headword", key=key)
                continue
            if native == word.native:
                self._report(word, "form", native, "no row", f"the headword is also its {name}", key=key)
                continue
            number += 1
            own = self.spelled[self._root(word)].get(spelling(native)) or self._entry_of_form(word, native)
            if own in self.words.by_id:
                self._report(word, "form", native, "entry of its own", name, own, key=key)
                continue
            child = f"{key}:inflection:{number}"
            link, note = ("variant", [key]), f"{name} of {word.form}"
            self._add(word, child, roman(native), native, gloss, form_tags(name) + shared, link=link, notes=[note])
            self._report(word, "form", native, "row", name, key=child)

    def _entry_of_form(self, word: Word, native: str) -> str:
        """The entry of a form that has an origin of its own: ಉಟ್ಟು, "P. p. of ಉಡು 1"; ನಾವು, "the plural of ನಾನ್ 1"."""
        for other in self.words.spelled.get(spelling(native), []):
            named = [reference for _, references in forms_of(other) for reference in references]
            if any(self.words.resolve(other, *reference[:2]) is word for reference in named):
                return other.key
            if other.participle_of and self._names(other, word):
                return other.key
        return ""

    def _derived(self, word: Word, key: str) -> None:
        for number, (text, meaning, label) in enumerate(word.derived, 1):
            natives = [native.strip() for native in text.split(", ")]
            child = f"{key}:form:{number}"
            if len(natives[0].split()) > LONGEST_COMPOUND:
                self._report(word, "form", text, "no row", "a sentence", key=child)
                continue
            tags = [*form_tags(label), "compound" if " " in natives[0] else "derived"]
            self._add(word, child, roman(natives[0]), natives[0], definition([meaning]), tags, link=("derived", [key]))
            self._report(word, "form", natives[0], "row", "has its own meaning", key=child)
            for at, native in enumerate(natives[1:], 1):
                link = ("variant", [child])
                self._add(word, f"{child}:variant:{at}", roman(native), native, definition([meaning]), ["alternate"], link=link)
                self._report(word, "form", native, "row", "second form", key=f"{child}:variant:{at}")

    # ------------------------------------------------------------------ compounds

    def _compound(self, word: Word) -> None:
        senses = self.words.meaning(word)
        gloss = definition(senses)
        why = self._no_row(word, senses)
        if why:
            self._report(word, "compound", word.native, "no row", *why)
            self.instead[word.key] = why[1] or word.head.key
            return
        members, printed = self._members(word)
        kind = "derived" if members and all(member.is_affix for member in members) else "compound"
        keys = [word.head.key, *(member.key for member in members)]
        tags = [kind, *self._common_tags(word)] + ["reduplicated"] * bool(word.repeated)
        etymology = ["+ " + " + ".join(printed)] if printed else []
        if word.tadbhava_of:
            etymology.append("Tadbhava of " + _listed([_named(ref) for ref in word.tadbhava_of], "or"))
        etymology += self._compound_equations(word)
        etymology += [*self._comparisons(word), *self._pointers(word)]
        notes = [*word.note, *self._regions(word)[1], *(f"revised edition: {remark}" for remark in word.remarks)]
        self._add(word, word.key, word.form, word.native, gloss, tags, link=("compound", keys), notes=notes, etymology=etymology)
        self._report(word, "compound", word.native, "row", kind, "|".join(keys[1:]))
        self._children(word, word.key, gloss, [])

    def _no_row(self, word: Word, senses: list[str]) -> tuple[str, str] | None:
        if len(word.native.split()) > LONGEST_COMPOUND or re.search(r"[;!?]", word.native):
            return "a sentence", ""
        if not any(senses):
            return "no meaning", ""
        for other in self.words.spelled.get(spelling(word.native), []):
            if other.is_affix or self.words.is_kept_apart(word, other):
                continue
            if shares(words_of(" ".join(senses)), words_of(" ".join(self.words.meaning(other)))):
                return "an entry of its own", other.key
        return None

    def _compound_equations(self, word: Word) -> list[str]:
        rest = [ref for ref in word.equals if self.words.resolve(word, *ref[:2]) or not self._is_spelling(word, ref[0])]
        rest += word.synonyms
        out = ["= " + ", ".join(dict.fromkeys(_named(ref) for ref in rest))] if rest else []
        for sense, references in word.equals_in.items():
            out.append(f"sense {sense} = " + ", ".join(dict.fromkeys(_named(ref) for ref in references)))
        return out

    def _members(self, word: Word) -> tuple[list[Word], list[str]]:
        """The entries of the members after the headword, and their names if the book prints them."""
        pieces = [piece for part in word.parts for piece in re.split(r"\s*[-;]\s*|\s+(?!\d)", part.strip(" .,;-")) if piece]
        if len(pieces) > 3:
            pieces = []
        names = [name for piece in pieces if (name := roman(re.sub(r"\s*\d+$", "", piece)))]
        if pieces:
            named = [re.fullmatch(r"(\S+?)\s*(\d*)", piece) for piece in pieces]
            named = [each for each in named if each and re.search("[\u0c85-\u0cb9]", each[1])]      # not the nasal of ಮಂಗಲಂಬಾಡು
            found = [self._member(each[1], each[2], word, each is named[-1]) for each in named]
        else:
            rests = self._unprinted(word)
            found = [self._unprinted_member(rest, word, number == len(rests)) for number, rest in enumerate(rests, 1)]
        return list(dict.fromkeys(member for member in found if member and member is not word.head)), names

    def _share_a_meaning(self, word: Word, other: Word) -> bool:
        return shares(*(words_of(" ".join(self.words.meaning(each))) for each in (word, other)))

    @staticmethod
    def _unprinted(word: Word) -> list[str]:
        """The members of a compound whose parts are not printed: what follows a blank, or the headword."""
        parts = word.native.split()
        if len(parts) > 1:
            return parts[1:]
        start = word.head.native.strip("-")
        rest = word.native[len(start) :] if word.native.startswith(start) else ""
        return [rest] if re.match("[\u0c85-\u0cb9]", rest) and len(rest) > 1 else []

    def _unprinted_member(self, rest: str, word: Word, last: bool) -> Word | None:
        """The entry of a member that is not printed. If the word spelled like it does not fit the meaning, a word that differs
        from it by sandhi may."""
        member = self._member(rest, "", word, last)
        if member and self._share_a_meaning(word, member) or (word.key, rest, "") in self.usual:
            return member
        start = word.head.native.strip("-")
        repeats = rest.startswith(start)
        if not repeats and (" " not in word.native or spelling(rest) not in self.words.spelled):
            others = [other for each in before_sandhi(rest) if (other := self._member(each, "", word, last)) and not other.is_affix]
            others = [other for other in others if self._share_a_meaning(word, other)]
            if len(others) == 1:
                return others[0]
        return None if repeats or word.repeated else member      # the ನಾಲಿ of ಕೂಲಿನಾಲಿ is not the word for a tube

    def _member(self, native: str, number: str, word: Word, last: bool) -> Word | None:
        """The entry of a member of a compound: that with the number, the one that fits its meaning, the usual one or the only
        one."""
        if (word.key, native, "") in self.usual:
            return self._by_hand(word.key, native, "")
        if not number and spelling(native) == spelling(word.head.native):
            return None                                          # the headword a second time
        found = self.words.spelled.get(spelling(native), [])
        if number:
            found = [other for other in found if other.number == number] or found
        senses = self.words.meaning(word)
        first = senses[0] or " ".join(senses)
        fitting = [other for other in found if self._share_a_meaning(word, other)]
        verbs = [other for other in found if means_to_do(self.words.meaning(other))]
        is_verb = bool(last and _EVENT.match(first) and (verbs or ("", native, "verb") in self.usual))
        of_class = [other for other in found if (other in verbs) == is_verb] if last else []
        both = [other for other in fitting if other in of_class]
        if is_verb == means_to_do([first]):
            found = both or of_class or fitting or found
        else:                                                    # "surprise to arise" is a less certain sign of a verb
            found = both or fitting or of_class or found
        usual = ("", native, "verb" if is_verb else "noun")
        if usual in self.usual and (not number and not fitting or len(found) > 1 and self.usual[usual] in {other.key for other in found}):
            return self._by_hand(*usual)
        roots = {self.words.root(other) for other in found}
        if len(roots) == 1:                                      # one word, or several entries of one word
            return next((other for other in found if other.key in roots), found[0])
        return None

    def _by_hand(self, *line: str) -> Word | None:
        self.used.add(line)
        return self.words.by_id.get(self.usual[line])


def _named(reference: list) -> str:
    """ "ಆಡು 1" → "āḍu 1"."""
    word, number = reference[:2]
    return roman(word).strip(" .,") + (f" {number}" if number.isdigit() else "")


def _listed(names: list[str], last: str = "and") -> str:
    """ "2", "2 and 3", "2, 3 and 5"."""
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} {last} {names[-1]}"
