"""Headwords and compounds: their tags, short meanings and native spellings, and what references point to.

``Dictionary(records).build()`` makes the ``Entry`` objects from which ``rows.py`` makes the rows.
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import origins
import refer
import relate
import spelling
from articles import Record, Spelling, groups
from describe import Case, class_tags, class_words, finished, literal_meaning, read_senses, repeated, senses, short_gloss, short_meaning, tidy_literal, with_later_classes
from exceptions import SH_INDIC, SH_PERSO
from lookup import Index, alike, bare, complete, contained, fold, kin, likeness, loose, same_letters, script_key, skeletons
from match import converter, shares
from origins import NOT_ORIGIN, QUALITY
from parse import ITEM, Sub, plain
from scripts import arab_key, roman_arab_key, single
from spelling import INDIC, PERSO

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PROFILES = {INDIC: "platts-urdu", PERSO: "platts-urdu-persoarabic"}
KEY = "platts1884"
LIMIT, LIMIT_COMPOUND = 80, 70                 # length of a short meaning

# h is a sound of its own in these, though another word of the same roman spelling has an aspirate
OWN_H = {"अदहन", "चिलहवांस", "कटहर", "कनहाई"}


@dataclass(eq=False)
class Entry:
    key: str
    record: Record
    spellings: list[Spelling]
    tags: list[str] = field(default_factory=list)
    later: list[str] = field(default_factory=list)      # the word class of meanings further on: "adj. Clement; — s.m. A kind of food"
    gloss: str = ""
    etymology: str = ""
    notes: list[str] = field(default_factory=list)
    sub: Sub | None = None                       # for a compound or phrase
    number: int = 0                              # its place in the article
    lead: "Entry | None" = None                  # the member of a braced group that carries the article
    compounds: list["Entry"] = field(default_factory=list)
    merged_into: "Entry | None" = None           # printed twice: this one gets no row
    variant_of: "Entry | None" = None
    derived_from: list["Entry"] = field(default_factory=list)
    reference: str = ""                          # what became of "= X, q.v."
    candidates: list["Entry"] = field(default_factory=list)

    @property
    def form(self) -> str:
        return self.spellings[0].form

    @property
    def profile(self) -> str:
        return self.spellings[0].profile

    @property
    def pointer(self) -> bool:
        """No meaning of its own."""
        return not self.gloss

    @property
    def meaning(self) -> str:
        """The short meaning and the literal one, to compare two words by."""
        return "; ".join(filter(None, [self.gloss, *(note[5:] for note in self.notes if note.startswith("lit. '"))]))

    def __repr__(self) -> str:
        return f"<{self.key} {self.form}>"


_convert = None


def house(form: str, profile: str) -> str:
    """A cleaned roman form in Jambu's spelling."""
    global _convert
    if _convert is None:
        _convert = {name: _cached(converter(ROOT, file)) for name, file in PROFILES.items()}
    return _convert[profile](form)


def _cached(function):
    known: dict[str, str] = {}

    def call(form: str) -> str:
        if form not in known:
            known[form] = function(form)
        return known[form]
    return call


# ---------------------------------------------------------------------------------- one headword

def brackets(entry: Entry) -> list[str]:
    article = entry.record.article
    return article.own.brackets + article.shared.brackets


def profile_of(word: Spelling, letters: str, first: Spelling | None = None) -> str:
    if word.deva and word.deva[0] in OWN_H:
        return PERSO
    if word.form in SH_INDIC:
        return INDIC
    if first and not word.deva and "sh" in word.form and "ष" in "".join(first.deva):
        return INDIC
    return spelling.route(word.form, word.deva, letters)


def native(word: Spelling, profile: str) -> str:
    """Urdu and Devanagari spelling, in that order."""
    out = []
    for text in word.arab:
        out += spelling.arabic(text, word.form, lambda form: house(form, profile))
    return "; ".join(dict.fromkeys(out + word.deva))


def fits(arab: str, form: str) -> bool:
    """Whether an Arabic spelling can be read as ``form`` (short vowels aside)."""
    one, other = single(arab_key(arab)), single(roman_arab_key(form))
    return one == other or one[:-1] == other and one.endswith("h")


def with_literal(notes: list[str], text: str, case: Case) -> list[str]:
    """``notes`` and what the word means part by part: "lit. 'lord of the earth'" from "'Lord of the earth,' a king"."""
    notes = [f"lit. {case(tidy_literal(note[5:]))}" if note.startswith("lit. '") else note for note in notes]
    literal = literal_meaning(text, case) if text and not any(note.startswith("lit.") for note in notes) else ""
    return [f"lit. {literal}", *notes] if literal else notes


def head_entry(record: Record, case: Case) -> Entry:
    article = record.article
    words = [Spelling(w.form, list(w.deva), list(w.arab), w.remark) for w in record.spellings]
    first = words[0]
    for word in words[1:]:                       # a spelling printed in roman alone: is the Urdu one the same?
        if not word.deva and not word.arab:
            word.arab = [a for a in first.arab if fits(a, word.form)]
    for word in words:
        word.profile = profile_of(word, record.letters, first)
    entry = Entry(record.key, record, words)
    said = origins.read(brackets(entry), [w.form for w in words])
    entry.gloss, classes = short_meaning(article.text, case, LIMIT) if article.text else ("", [])
    entry.tags, entry.later = class_tags(article.word_class) + said.tags, class_words(classes)
    if entry.gloss.startswith("to ") and first.form.endswith("nā") and article.word_class in {"", "n."} and record.key != "platts1884:p1235:e043":
        entry.tags = ["verb", *(["intr"] if article.word_class else []), *(t for t in entry.tags if t != "noun")]
    entry.etymology = "; ".join(said.etymology)
    entry.notes = with_literal(said.notes, article.text, case)
    return entry


# ------------------------------------------------------------------------------------- compounds

SELF = re.compile(r"See s\.v\.?\W*")
IDEM = re.compile(r"\W*(?:Idem|\{i:[Ii]dem\.?\})(?=\W|$)")


# "{i:mahī-pāl}, or {i:mahi-pāl};": the class and the meaning follow with the next compound
FORMS_ONLY = re.compile(r"\{i:[^{}]*\}(?:,?\s(?:or\s)?\{i:[^{}]*\})*(?:,\s(?:s\.\s?[mf]|adj|adv)\.)?;")


def joint(form: str, origin: str, heads: list[Entry]) -> str:
    """The tag of a form that has more in it than its headword: "compound", "multiword-expression", or "".

    Platts also repeats the headword for another word class ("ćiknā, adj. … — ćiknā, s.m. Oil") and lists inflected forms.
    """
    if " " in form:
        return "multiword-expression"
    known = {fold(word.form) for head in heads for word in head.spellings}
    form, own = fold(form), form
    again = form in known or re.sub("iyān$", "ī", form) in known               # qufliyāṅ, plural of quflī
    return "compound" if not again and ("-" in own or "+" in origin or len(form) >= min(map(len, known)) + 3) else ""


def share_verb(forms: list[Spelling], word_class: str) -> None:
    """Give the verb that is printed once to each form: "paćhāṛ, or paćhāṛeṅ, khānā, v.n.", "qasamī or qasamīya honā, v.n."."""
    last = re.split("[ -]", forms[-1].form)[-1]
    if len(forms) < 2 or not word_class.startswith("v.") or not last.endswith("nā") or any(w.form.endswith("nā") for w in forms[:-1]):
        return
    if forms[-1].form == last:
        forms.pop()
    for word in forms:
        word.form = word.form if word.form.endswith("nā") else f"{word.form} {last}"


def compound_entries(entry: Entry, heads: list[Entry], case: Case) -> list[Entry]:
    """The compounds and phrases of an article; those without a word class get no row (``word_class`` is empty)."""
    out: list[Entry] = []
    record, last = entry.record, None
    for number, sub in enumerate(record.article.subs, 1):
        text = sub.text
        gloss, classes = short_meaning(text, case, LIMIT_COMPOUND) if text else ("", [])
        if IDEM.match(text) and last:
            gloss = last
        if gloss:
            last = gloss
        forms: list[Spelling] = []
        for form, remark, word_class in zip(sub.forms, sub.remarks, sub.classes):
            tail = "-" if form.startswith("-") else ""
            form = spelling.roman(form)
            if len(form) < 2 or re.search(r"[+˚]", form):
                continue
            if forms:
                whole = complete(forms[0].form, tail + form)
                before = forms[-1].form                     # "multānī, or multānī maṭṭī or miṭṭī"
                form = complete(before, tail + form) if whole == form and re.match(rf"{re.escape(forms[0].form)}[ -]", before) else whole
            if all(w.form != form for w in forms):
                forms.append(Spelling(form, remark=remark, word_class=word_class))
        if not forms:
            continue
        share_verb(forms, sub.word_class)
        new = Entry(f"{entry.key}:compound:{number}", record, forms, sub=sub, number=number)
        new.gloss = gloss
        said = origins.read(sub.marks, [w.form for w in forms], entry.form, compound=True)
        new.etymology = "; ".join(said.etymology)
        new.notes = with_literal(said.notes, text, case)
        for word in forms:
            word.origin = said.others.get(word.form, "") if word is not forms[0] else ""
            word.joint = joint(word.form, word.origin or new.etymology, heads)
        new.tags, new.later = [t for t in (*class_tags(sub.word_class), forms[0].joint, *said.tags) if t], class_words(classes)
        new.derived_from = [entry]
        out.append(new)
    for new, following in reversed(list(zip(out, out[1:]))):       # "mahī-pāl; mahī-pati, s.m. A king"
        if not new.gloss and FORMS_ONLY.fullmatch(new.sub.raw.strip()):
            new.gloss = following.gloss
            if not new.sub.word_class:
                new.sub.word_class = following.sub.word_class
                new.tags += [t for t in class_tags(following.sub.word_class) if t not in new.tags]
    return out


# ------------------------------------------------------------------------------------ references

KINDS_OF_WORD = {"noun", "verb", "adj", "adv", "pron", "num", "conj", "interj", "postp", "prep", "suffix", "prefix", "affix"}

# articles whose reference the rules do not read: kind, words, under which headword
BY_HAND = {
    "platts1884:p0033:e036": ("same", [refer.NEXT], []),
    "platts1884:p0126:e002": ("same", ["bāṅb"], []),
    "platts1884:p0315:e003": ("same", ["platts1884:p0335:e036"], []),
    "platts1884:p0336:e036": ("same", ["platts1884:p0338:e031"], []),
    "platts1884:p0336:e037": ("same", ["platts1884:p0338:e032"], []),
    "platts1884:p0454:e009": ("same", ["ćauṅdhī"], []),
    "platts1884:p0549:e019": ("same", ["dhūṅwar"], []),
    "platts1884:p0815:e046": ("compound", ["kaṭh"], []),
    "platts1884:p0822:e007": ("same", ["kā"], []),
    "platts1884:p0826:e061": ("compound", ["karnā"], []),
    "platts1884:p0851:e005": ("same", ["kambal"], []),
    "platts1884:p0909:e039": ("same", ["guẕār"], []),
    "platts1884:p0930:e031": ("same", ["ghāṭ"], []),
    "platts1884:p0949:e025": ("same", ["labāṛ"], []),
    "platts1884:p0949:e026": ("same", ["labāṛ"], []),
    "platts1884:p1083:e021": ("same", ["māno"], []),
    "platts1884:p1111:e022": ("same", ["nātā"], []),
    "platts1884:p1155:e036": ("corruption", ["nindā", "nidrā"], []),
    "platts1884:p1245:e033": ("same", ["hilānā", "hilnā"], []),
    "platts1884:p0482:e005": ("same", ["ḥamāʼil"], []),
    "platts1884:p0964:e041": ("contraction", ["līn"], []),
    "platts1884:p1150:e004": ("same", ["nikhārnā"], []),
    "platts1884:p0976:e002": ("same", ["līn"], []),
    "platts1884:p0332:e035": ("same", ["tak"], []),
    "platts1884:p0656:e020": ("corruption", ["śr̤iṅkhal", "śr̤iṅgār", "śr̤igāl"], []),
    "platts1884:p0678:e055": ("same", ["saṅg", "se"], []),
    "platts1884:p0708:e007": ("feminine", ["sā"], []),
    "platts1884:p0781:e012": ("same", ["afzūd"], []),
    "platts1884:p0991:e015": ("corruption", ["mat̤lab"], []),
    "platts1884:p1104:e005": ("form", ["meṭnā"], []),
    "platts1884:p0258:e023": ("compound", [], []),          # "See s.v. para": the article has no para-hit
    "platts1884:p0686:e031": ("compound", [], []),          # nor that of saṅg a word like saṅg-ḵẖẉāra
    "platts1884:p0977:e021:compound:1": ("same", ["māṭ-kī bhājī"], []),
    "platts1884:p0944:e002": ("contraction", ["lākshā"], []),
    "platts1884:p0697:e025": ("same", ["suratī"], []),
    "platts1884:p0019:e033": ("same", [refer.NEXT], []),
    "platts1884:p0558:e039": ("same", ["diyā"], []),
    "platts1884:p0625:e027": ("same", ["śāsan"], []),
    "platts1884:p0625:e028": ("same", ["śāsnā"], []),
    "platts1884:p0851:e008": ("same", ["kampānā"], []),
    "platts1884:p0887:e024": ("form", ["kā"], []),
    "platts1884:p0887:e025": ("form", ["kā"], []),
    "platts1884:p0002:e001:compound:22": ("same", ["āb-i-ḥayāt"], []),
    "platts1884:p0169:e018:compound:29": ("same", ["band-o-bast-i ćand-roza"], []),
    "platts1884:p0185:e041:compound:4": ("same", ["bhārat-varsha"], []),
    "platts1884:p0197:e024:compound:3": ("same", ["bhūm-ćampak"], []),
    "platts1884:p0237:e001:compound:1": ("same", ["prāṇa-sthān"], []),
    "platts1884:p0304:e015:compound:3": ("plural", ["tās̤īr"], []),
    "platts1884:p0385:e003:compound:40": ("same", ["jala-ja"], []),
    "platts1884:p0415:e045:compound:2": ("same", ["jethāṅśā"], []),
    "platts1884:p0455:e034:compound:29": ("same", ["ćhātī pīṭnā"], []),
    "platts1884:p0531:e019:compound:1": ("same", ["ʻalaʼd-dawām"], []),
    "platts1884:p0542:e002:compound:85": ("same", ["dharm-jnān"], []),
    "platts1884:p0578:e007:compound:8": ("same", ["ẕī-qaʻd"], []),
    "platts1884:p0593:e017:compound:1": ("same", ["rasoʼiyā"], []),
    "platts1884:p0640:e041:compound:2": ("same", ["sad-bhāv"], []),
    "platts1884:p0650:e001:compound:3": ("same", ["sur-varćā"], []),
    "platts1884:p0650:e001:compound:4": ("same", ["sur-vrātā"], []),
    "platts1884:p0671:e011:compound:1": ("same", ["śalyoddhāra"], []),
    "platts1884:p0737:e006:compound:1": ("same", ["vārāh-kshetr"], []),
    "platts1884:p0763:e027:compound:7": ("same", ["ʻalāqa-dār"], []),
    "platts1884:p0870:e020:compound:6": ("same", ["shaṭ-śāstr"], []),
    "platts1884:p0887:e031:compound:3": ("same", ["kitnā"], []),
    "platts1884:p0894:e005:compound:2": ("same", ["gāṅʼo-wāsī"], []),
    "platts1884:p0901:e029:compound:8": ("same", ["grām-bāsī"], []),
    "platts1884:p0935:e018:compound:1": ("same", ["ghuṅgarālā"], []),
    "platts1884:p1211:e046:compound:1": ("same", ["benī-mādhab"], []),
    "platts1884:p1217:e001:compound:6": ("same", ["hāni-kar"], []),
    "platts1884:p1250:e029:compound:2": ("same", ["yaś-kām"], []),
    "platts1884:p1252:e015:compound:5": ("same", ["jam-dwitīyā"], []),
    "platts1884:p0143:e011:compound:16": ("same", ["burā waqt"], []),
    "platts1884:p1096:e023": ("same", ["mo-hi", "mujh"], ["mo"]),
    "platts1884:p1120:e009": ("same", ["nāʼū"], []),         # "See nāʼī", but no such article follows
    "platts1884:p0412:e009": ("same", ["platts1884:p0394:e017"], []),
    "platts1884:p0077:e009": ("compound", [], []),           # "= alag karnā" is no spelling of it
    "platts1884:p0107:e012": ("same", ["oṭal"], []),         # "per met. for oṭal"
    "platts1884:p0822:e003": ("same", ["platts1884:p0797:e028"], []),
    # "= se": the postposition, not the oblique case of sā
    "platts1884:p0350:e015": ("same", ["platts1884:p0708:e010"], []),
    "platts1884:p0353:e008": ("same", ["te", "platts1884:p0708:e010"], []),
    "platts1884:p0690:e030": ("same", ["platts1884:p0708:e010", "platts1884:p0701:e011"], []),
    "platts1884:p0701:e011": ("same", ["platts1884:p0708:e010"], []),
    "platts1884:p0709:e036": ("same", ["platts1884:p0708:e010"], []),
    "platts1884:p0713:e007": ("same", ["platts1884:p0708:e010"], []),
    "platts1884:p1236:e026": ("same", ["platts1884:p0708:e010"], []),
    "platts1884:p0708:e012": ("form", ["platts1884:p0621:e003"], []),
    "platts1884:p0153:e050": ("form", ["platts1884:p0152:e001"], []),        # baṛoṅ, under baṛā
    "platts1884:p0353:e019": ("same", ["platts1884:p0350:e014"], []),
    "platts1884:p0370:e007": ("compound", [], []),           # "For this … see jāt": but it is not there
    "platts1884:p0446:e001": ("same", ["platts1884:p0472:e006"], []),
    "platts1884:p0865:e063": ("same", ["koʼī"], []),
    "platts1884:p1163:e038": ("same", ["platts1884:p1109:e037"], []),
    "platts1884:p1167:e019": ("contraction", ["platts1884:p1167:e023"], []),       # nīk: of nīkā, not of Persian nek
    "platts1884:p1179:e020": ("same", ["vi-pat"], []),
    "platts1884:p0177:e030": ("same", ["platts1884:p0192:e032"], []),      # "bhanṭā": the word stands as bhaṇṭā
    "platts1884:p1236:e006": ("same", ["platts1884:p1213:e002"], []),
    "platts1884:p1239:e030": ("same", ["platts1884:p1242:e028"], []),
    **dict.fromkeys(["platts1884:p0146:e019", "platts1884:p0146:e020", "platts1884:p0146:e021"],
                    ("compound", ["platts1884:p0143:e002"], [])),            # "see s.v. bar"
    "platts1884:p0121:e027": ("same", ["platts1884:p0121:e021", "platts1884:p0121:e022"], []),
    "platts1884:p0131:e024": ("same", [], []),               # "= batāʼī", which is no headword
    "platts1884:p0813:e038": ("form", ["kūṭnā"], []),
    "platts1884:p0889:e017": ("same", ["keś"], []),
    "platts1884:p1072:e005": ("same", ["platts1884:p1072:e008"], []),        # the worm in the eye, not the bedstead
    "platts1884:p1072:e038": ("same", ["platts1884:p1072:e002", "platts1884:p1072:e008"], []),
    "platts1884:p1128:e011": ("same", ["platts1884:p1128:e007"], []),
    "platts1884:p1176:e017": ("form", ["bāgā"], []),
    "platts1884:p1176:e026": ("same", ["platts1884:p0124:e011"], []),
    "platts1884:p1248:e024": ("same", ["platts1884:p0372:e029"], []),
    "platts1884:p1252:e039": ("same", [], []),               # "= yā-nā, or yā-nahīṅ": two words
    **dict.fromkeys(["platts1884:p0055:e042", "platts1884:p0055:e043"], ("same", ["platts1884:p0046:e029"], [])),
    # "see asan or āsan (the tree so called)": not āsan 'sitting'
    "platts1884:p0057:e062": ("same", ["platts1884:p0053:e031"], []),
    "platts1884:p0057:e063": ("form", ["platts1884:p0057:e062"], []),
    "platts1884:p0080:e043": ("same", ["platts1884:p0085:e054"], []),      # "See انبرچا", in Urdu script alone
    "platts1884:p0314:e031": ("same", ["platts1884:p0308:e019:compound:8"], []),
    "platts1884:p0972:e009": ("same", ["platts1884:p0969:e036"], []),
    "platts1884:p1107:e022": ("same", ["platts1884:p1103:e024"], []),
    "platts1884:p1158:e010": ("same", ["platts1884:p1158:e006"], []),
    "platts1884:p0119:e027": ("same", ["platts1884:p0119:e023"], []),      # "Poet. for bādshāh"
    "platts1884:p0121:e011": ("same", ["platts1884:p0125:e052"], []),      # bālī, the ear-ring
    "platts1884:p0121:e017": ("compound", [], []),           # bār-yāb is no spelling of bār-yābī
    "platts1884:p0334:e002": ("corruption", ["platts1884:p0315:e039"], []),
    "platts1884:p0592:e009": ("same", ["platts1884:p0593:e006"], []),
    "platts1884:p0735:e003": ("contraction", ["platts1884:p0735:e004"], []),
    "platts1884:p0964:e043": ("same", ["platts1884:p0963:e038"], []),
    "platts1884:p0964:e044": ("same", ["platts1884:p0963:e040"], []),
    "platts1884:p0966:e024": ("form", ["platts1884:p0976:e003"], []),      # lo, take ye: under lenā
    "platts1884:p1109:e035": ("form", ["platts1884:p1161:e045"], []),      # na as it is written before a word
    "platts1884:p1243:e029": ("same", ["platts1884:p1217:e025"], []),
    # "per met. for X": the same word with two sounds in the other order
    "platts1884:p0040:e027": ("form", ["platts1884:p0045:e023"], []),      # arzaq for azraq
    "platts1884:p0040:e049": ("form", ["platts1884:p0593:e033"], []),      # arsīlā for rasīlā
    "platts1884:p0104:e031": ("form", ["platts1884:p0116:e028"], []),      # āwardā = āyurdī, which stands as āyur-dā
    "platts1884:p0123:e032": ("form", ["platts1884:p0122:e023"], []),      # bākas for bāsak
    "platts1884:p0152:e035": ("form", ["platts1884:p0160:e007"], []),      # buṛkā for bukṭā
    "platts1884:p0170:e003": ("form", ["platts1884:p0170:e032"], []),      # bandan for bandhan
    "platts1884:p0794:e009": ("form", ["platts1884:p0793:e020"], []),      # qulfī for quflī
    "platts1884:p0901:e013": ("form", ["platts1884:p0070:e021"], []),      # gar, "poet. contrac. of agar"
    "platts1884:p1224:e039": ("form", ["platts1884:p0609:e037"], []),      # haraṭ for rahaṭ
    "platts1884:p1091:e011": ("same", ["platts1884:p1091:e017", "platts1884:p1091:e008"], []),      # mūshā, under mūshikā
    # "the arabicized form of the next", "an uncommon form of X"
    "platts1884:p0503:e028": ("form", ["platts1884:p0503:e029"], []),
    "platts1884:p0657:e009": ("form", ["platts1884:p0732:e044"], []),
    "platts1884:p0778:e041": ("form", ["platts1884:p0778:e042"], []),
    "platts1884:p0786:e032": ("form", ["platts1884:p0803:e014"], []),
    "platts1884:p0877:e048": ("form", ["platts1884:p0873:e034"], []),
    "platts1884:p0877:e049": ("form", ["platts1884:p0873:e034"], []),
    "platts1884:p0923:e026": ("form", ["platts1884:p0923:e022"], []),
    "platts1884:p1175:e043": ("form", ["platts1884:p1176:e005"], []),
    "platts1884:p1204:e049": ("form", ["platts1884:p1204:e047"], []),
    "platts1884:p1209:e038": ("form", ["platts1884:p1209:e039"], []),
}
# "next" in the remark on the first headword of a brace that means its companion there: śanai "(contrac. of next)", = śanais
NEXT_IN_BRACE = {"platts1884:p0155:e030", "platts1884:p0735:e003", "platts1884:p1157:e013"}
# articles that only refer to other words, though the rules read a meaning in them
NO_MEANING = {
    "platts1884:p0039:e033", "platts1884:p0051:e040", "platts1884:p0135:e049", "platts1884:p0292:e038",
    "platts1884:p0323:e042", "platts1884:p0348:e027", "platts1884:p0411:e028", "platts1884:p0482:e005",
    "platts1884:p0556:e023", "platts1884:p0609:e012", "platts1884:p0621:e025", "platts1884:p0655:e024",
    "platts1884:p0678:e055", "platts1884:p0708:e007", "platts1884:p0713:e011", "platts1884:p0881:e043",
    "platts1884:p0898:e039", "platts1884:p0920:e005", "platts1884:p0964:e041", "platts1884:p0976:e002",
    "platts1884:p0991:e015", "platts1884:p1083:e021", "platts1884:p1104:e005", "platts1884:p1129:e015",
    "platts1884:p1236:e008", "platts1884:p1245:e033", "platts1884:p1248:e027", "platts1884:p0092:e009",
    "platts1884:p0103:e024", "platts1884:p0142:e004", "platts1884:p0212:e010", "platts1884:p0212:e035",
    "platts1884:p0216:e047", "platts1884:p0252:e030", "platts1884:p0252:e032", "platts1884:p0920:e028",
    "platts1884:p1158:e010", "platts1884:p1229:e008", "platts1884:p0272:e029:compound:1", "platts1884:p0168:e024:compound:1",
    "platts1884:p0572:e026:compound:1", "platts1884:p0872:e042:compound:1", "platts1884:p0960:e028:compound:1",
    "platts1884:p1114:e015:compound:1", "platts1884:p0019:e033", "platts1884:p0558:e039", "platts1884:p0851:e008", "platts1884:p0107:e012",
    "platts1884:p0822:e003", "platts1884:p0353:e019", "platts1884:p0865:e063", "platts1884:p1111:e022", "platts1884:p1163:e038",
    "platts1884:p1179:e020", "platts1884:p0120:e003", "platts1884:p0146:e019", "platts1884:p0146:e020", "platts1884:p0146:e021",
    "platts1884:p0221:e005", "platts1884:p0222:e017", "platts1884:p0352:e008", "platts1884:p0353:e010", "platts1884:p0889:e017",
    "platts1884:p0370:e007", "platts1884:p1111:e025", "platts1884:p1128:e011", "platts1884:p1153:e004", "platts1884:p0944:e014",
    "platts1884:p0119:e027", "platts1884:p0503:e028", "platts1884:p0592:e009", "platts1884:p0657:e009", "platts1884:p0778:e041",
    "platts1884:p0786:e032", "platts1884:p0877:e048", "platts1884:p0877:e049", "platts1884:p0923:e026", "platts1884:p1109:e035",
    "platts1884:p1175:e043", "platts1884:p1204:e049", "platts1884:p1209:e038", "platts1884:p1243:e029",
}


def decisions(name: str, entries: dict[str, Entry]) -> list[tuple[Entry, dict[str, str]]]:
    """The rows of a table of decisions made by reading, each with the article that it is about.

    ``meanings_by_hand.csv``: short meanings, and tags of word classes that are not printed, for words that the rules
    read badly (pronouns, affixes …); ``homonyms_by_hand.csv``: which of several words of one spelling an article means;
    ``same_word_by_hand.csv``: whether the word that an article is equated with is another form of it, or a synonym;
    ``sources_by_hand.csv``: the word that a headword is formed from, or is a form of, where its bracket names one that
    has homonyms or is no headword, or says only "(see X)";
    ``sources_by_form.csv``: the word that a headword without a bracket is formed from by an ending or a prefix.
    """
    out, seen = [], set()
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            entry = entries[f"{KEY}:{row['Entry']}"]
            if entry.form != row["Headword"]:
                raise ValueError(f"{name}: {row['Entry']} is {entry.form}, not {row['Headword']}")
            if (entry, "Meant" in row and row["Word"]) in seen:
                raise ValueError(f"{name}: {row['Entry']} stands there twice")
            seen.add((entry, "Meant" in row and row["Word"]))
            out.append((entry, row))
    return out


def first_senses(gloss: str, limit: int) -> str:
    """As many whole senses of a meaning as fit."""
    kept = ""
    for part in re.split(r"(?<=[;,])\s(?![^()]*\))", gloss):
        if finished(kept) and kept and len(kept) + 1 + len(part) > limit:
            break
        kept = f"{kept} {part}".strip()
    return kept.rstrip(" ;,")


# "the next", "the preceding", "the same verb": words that point to a neighbour on the page
NEAR = re.compile(r"(?<!['‘])\b(?:(?:the )?(next)\b|the (?:preceding|foregoing|above)\b(?! word| verb)|the same (verb|conj\.))")

# what kind of word a derived word comes from, to tell homonyms apart
SOURCE_CLASS = {"adjective": "s.m.", "abstract noun": "adj.", "verbal noun": "v.n.", "root": "v.n.", "participle": "v.n.", "causative": "v.n.",
                "imperative": "v.n.", "diminutive": "s.m.", "feminine": "s.m.", "plural": "s.m.", "dual": "s.m.", "comparison": "adj."}


def kinds_of_word(tags: list[str]) -> set[str]:
    return KINDS_OF_WORD & set(tags)


# what Platts says of two words that he equates, unlike "plur. of X" and a decision by hand
EQUATED = {"same", "see", "equal", "contraction", "corruption"}


class Dictionary:
    def __init__(self, records: list[Record]):
        self.records = records
        self.case = Case([plain(r.article.text) for r in records]
                         + [plain(s.text) for r in records for s in r.article.subs])
        self.entries = [head_entry(r, self.case) for r in records]
        self.place = {e: i for i, e in enumerate(self.entries)}
        self.members: dict[Entry, list[Entry]] = {}
        for group in groups(records):
            joined = [self.entries[r.index] for r in group]
            for entry in joined:
                self.members[entry] = joined
                entry.lead = joined[0]
        for entry in self.entries:
            if entry.lead in (None, entry):
                entry.compounds = compound_entries(entry, self.group(entry), self.case)
        self.keyed = {e.key: e for e in self.everything()}
        for key in NO_MEANING:
            self.keyed[key].gloss = ""
        self.by_hand = set()
        for entry, row in decisions("meanings_by_hand.csv", self.keyed):
            self.by_hand.add(entry.key)
            entry.gloss = row["Gloss"] or entry.gloss
            entry.notes = [note for note in entry.notes if not (note.startswith("lit. '") and note[6:-1] in entry.gloss)]
            if row["Tags"]:
                entry.tags, entry.later = row["Tags"].split(), []
        self.meant = {(entry, spelling.roman(row["Word"])): [self.keyed[f"{KEY}:{key}"] for key in row["Meant"].split("|")]
                      for entry, row in decisions("homonyms_by_hand.csv", self.keyed)}
        self.same = {entry: row["Same"] == "yes" for entry, row in decisions("same_word_by_hand.csv", self.keyed)}
        self.used: set = set()                          # the rows of these two tables that a reference came to
        self.sources = {entry: self.sources_of(row) for entry, row in decisions("sources_by_hand.csv", self.keyed)}
        self.formed = {entry: self.named("sources_by_form.csv", row) for entry, row in decisions("sources_by_form.csv", self.keyed)}
        self.heads, self.subs = Index(), Index()
        for entry in self.entries:
            for word in entry.spellings:
                self.heads.add(entry, word.form, word.deva + word.arab)
            for new in entry.compounds:
                for word in new.spellings:
                    self.subs.add(new, word.form)
        self.log = Counter()
        self.known: dict[Entry, str] = {}               # entry without a meaning of its own → that of the word it refers to
        self.italics: dict[int, set[str]] = {}
        self.route_compounds()

    def part_profile(self, part: str, letters: set[str]) -> str:
        """The profile that a word inside a compound needs; "" if both read it the same way."""
        if house(part, INDIC) == house(part, PERSO):
            return ""
        for form in (part, re.sub("e$", "ā", part), re.sub("e$", "a", part), re.sub("oṅ$", "ā", part), re.sub("oṅ$", "", part)):
            known = {w.profile for e in self.heads.exactly(form) for w in e.spellings if loose(w.form) == loose(form)}
            if known:
                break
        if len(known) == 1:
            return known.pop()
        if letters and letters <= {"P", "A", "T"} or "sh" in part:
            return spelling.route(part, [], " ".join(letters))
        return INDIC

    def route_compounds(self) -> None:
        """Choose the profile of every compound by the words in it."""
        self.mixed: list[tuple[Entry, Spelling, dict[str, str]]] = []
        for entry in self.entries:
            letters = set(entry.record.letters.split()) - {"?"}
            for new in entry.compounds:
                for word in new.spellings:
                    parts = {part: self.part_profile(part, letters) for part in re.split(r"[- ]", word.form)}
                    wanted = {p for p in parts.values() if p}
                    foreign = bool(letters) and letters <= {"P", "A", "T"}
                    word.profile = PERSO if PERSO in wanted or foreign and (not wanted or "sh" in word.form) else INDIC
                    if word.form in SH_INDIC or word.form in SH_PERSO:
                        word.profile = INDIC if word.form in SH_INDIC else PERSO
                    if len(wanted) > 1:
                        self.mixed.append((new, word, parts))

    def group(self, entry: Entry) -> list[Entry]:
        return self.members.get(entry, [entry])

    def compounds_of(self, entry: Entry) -> list[Entry]:
        return (entry.lead or entry).compounds

    # ---------------------------------------------------------------- finding what is meant

    def neighbour(self, entry: Entry, step: int) -> list[Entry]:
        """The headword, or within an article the compound, before or after this one."""
        if entry.sub:
            head = entry.derived_from[0]
            row = [head, *head.compounds]
            i = row.index(entry) + step
            return row[i:i + 1]
        i, own = self.place[entry], self.group(entry)
        if entry.key in NEXT_IN_BRACE:
            return own[1:2]
        while 0 <= i < len(self.entries) and self.entries[i] in own:
            i += step
        return [self.entries[i]] if 0 <= i < len(self.entries) else []

    def words_in(self, entry: Entry) -> set[str]:
        """Every word that stands in italics in an article."""
        if entry.record.index not in self.italics:
            self.italics[entry.record.index] = {fold(spelling.roman(w)) for w in re.findall(r"\{i:([^{}]*)\}", entry.record.article.marked)}
        return self.italics[entry.record.index]

    def sense(self, entry: Entry) -> str:
        """The meaning of an entry, also while the references are being read."""
        return entry.meaning or self.known.get(entry, "")

    def main_words(self, found: list[Entry]) -> list[Entry]:
        """Homonyms without those that are only another form of one of them: lambā "see s.v. lamb" hangs on lambā 'long'."""
        def hangs(e: Entry) -> bool:
            above = e.variant_of
            while above and above not in found:
                above = above.variant_of
            return bool(above)
        return [e for e in found if not hangs(e)] or found

    def narrow(self, entry: Entry, found: list[Entry], reference: refer.Reference | None = None, roman: str = "", also: str = "", surely: bool = False) -> list[Entry]:
        """Homonyms: keep those that agree in meaning, language and word class, or that name this word themselves.

        ``roman`` is the word as the reference prints it, ``also`` the meaning of another word that it names beside this one.
        ``surely`` stops after the tests that hardly ever mislead.
        """
        tags = class_tags(reference.word_class) if reference and reference.word_class else entry.tags
        wanted = kinds_of_word(tags)
        kind = reference.kind if reference else "same"
        alone = kind in {"same", "see", "corruption", "contraction"}
        gender = {"m", "f"} & set(tags) if alone and wanted == {"noun"} else set()
        voice = {"tr", "intr"} & set(tags) if alone and wanted == {"verb"} else set()
        quoted = reference.quoted if reference else ""
        letter = reference.labels.get(roman, "") if reference else ""        # "corr. of S. śailī"
        letters = set(entry.record.letters.split())
        names = {fold(w.form) for w in entry.spellings}

        def named(e: Entry) -> bool:
            return not e.sub and bool(names & self.words_in(e))

        found = self.main_words(found)
        tests = [
            lambda e: quoted and shares(quoted, self.sense(e)),
            lambda e: letter and letter in e.record.letters.split(),
            lambda e: wanted & kinds_of_word(e.tags),
        ]
        if not surely:
            tests += [
                lambda e: also and shares(also, self.sense(e)),
                lambda e: kind == "see" and named(e),
                lambda e: "H" not in letters and letters & set(e.record.letters.split()),
                lambda e: len(gender) == 1 and (gender | {"mf"}) & set(e.tags),
                lambda e: len(voice) == 1 and voice & set(e.tags),
                lambda e: len(wanted) > 1 and wanted == kinds_of_word(e.tags),      # "adj. & s.m."
                lambda e: entry.later and kinds_of_word(entry.tags + entry.later) == kinds_of_word(e.tags + e.later),
                named,
                lambda e: bool(e.gloss),
                lambda e: letters & set(e.record.letters.split()),
                lambda e: wanted == kinds_of_word(e.tags),
                lambda e: next((t for t in tags if t in KINDS_OF_WORD), "") in e.tags,
                lambda e: {"m", "f"} & set(tags) == {"m", "f"} & set(e.tags),
            ]
        for test in tests:
            if len(found) > 1:
                found = [e for e in found if test(e)] or found
        if len(found) > 1 and len({id(e.lead) if e.lead else id(e) for e in found}) == 1:
            found = found[:1]
        if len(found) > 1 and all(e.sub for e in found) and len({id(e.record) for e in found}) == 1:
            own = fold(reference.targets[0][0]) if reference and reference.kind != "compound" and reference.targets else fold(entry.form)
            found = [e for e in found if fold(e.form) == own] or found
            if len({fold(e.form) for e in found}) == 1:             # printed twice in one article
                found = found[:1]
        return found

    def within(self, entry: Entry, roman: str) -> list[Entry]:
        """What a reference in a compound names word for word in the same article: another compound, or the headword."""
        def shape(form):
            return re.sub(r"[\s-]+", " ", form)
        head, wanted = entry.derived_from[0], shape(spelling.roman(roman))
        return [c for c in (*self.compounds_of(head), head) if c is not entry and wanted in {shape(w.form) for w in c.spellings}]

    def candidates(self, entry: Entry, target: tuple[str, str, str], reference: refer.Reference) -> list[Entry]:
        """The headwords, or failing that the compounds, that a reference can mean."""
        roman, deva, arab = target
        if roman in self.keyed:                              # named by its key in BY_HAND
            return [self.keyed[roman]]
        if roman in (refer.NEXT, refer.PREVIOUS):
            return self.neighbour(entry, 1 if roman == refer.NEXT else -1)
        found = []
        for head in (h for r, d, a in reference.under for h in self.heads.find(r, (d, a))):         # "= X, q.v. s.v. Y"
            found += [c for c in self.compounds_of(head) if c is not entry and c not in found
                      and fold(spelling.roman(roman)) in {fold(w.form) for w in c.spellings}]
        if not found and entry.sub:
            found = self.within(entry, roman)
        own = self.group(entry)
        return found or self.heads.find(roman, (deva, arab), own) or self.subs.find(roman, (), own) or self.heads.nearest(roman, own) or self.subs.nearest(roman, own)

    def told(self, entry: Entry, targets: list[tuple[str, str, str]]) -> list[list[Entry]]:
        """What homonyms_by_hand.csv says that each of these words means; [] where it says nothing."""
        names = [(entry, spelling.roman(roman)) for roman, _deva, _arab in targets]
        self.used.update(names)
        return [self.meant.get(name, []) for name in names]

    def settle(self, entry: Entry, reference: refer.Reference, targets: list[tuple[str, str, str]]) -> list[list[Entry]]:
        """For each word that a reference names the entries that it can mean; one entry when that is settled."""
        told = self.told(entry, targets)
        out = [given or self.narrow(entry, self.candidates(entry, t, reference), reference, t[0], surely=True) for given, t in zip(told, targets)]
        for _twice in range(2):                             # "= X or Y, qq.v.": Y has two homonyms, X tells which
            also = " ".join(self.sense(found[0]) for found in out if len(found) == 1)
            out = [given or self.narrow(entry, found, reference, target[0], also) for given, target, found in zip(told, targets, out)]
        return out

    def under(self, entry: Entry, reference: refer.Reference) -> list[Entry]:
        """ "See s.v. X": the compound of X that has the same spelling as this headword, or nearly the same."""
        out: list[Entry] = []
        for given in self.told(entry, reference.targets):
            if given:
                return given
        forms = {fold(w.form) for w in entry.spellings}
        named = []
        for roman, deva, arab in reference.targets:
            for head in [self.keyed[roman]] if roman in self.keyed else self.heads.find(roman, (deva, arab), self.group(entry)):
                named += [c for c in self.compounds_of(head) if c not in named and c is not entry]
        out = [c for c in named if forms & {fold(w.form) for w in c.spellings}]
        if not out:
            own = house(entry.form, entry.profile)
            near = [(likeness(bare(entry.form), bare(w.form)), c) for c in named for w in c.spellings
                    if alike(own, house(w.form, w.profile))]
            best = max((score for score, _c in near), default=0)
            out = [c for score, c in near if score == best >= 0.85]
        if not out:
            for word in entry.spellings:
                out += [c for c in self.subs.find(word.form, (), (entry,)) or self.subs.nearest(word.form, (entry,)) if c not in out]
        return out if len(out) < 2 else self.narrow(entry, out, reference)

    # ------------------------------------------------------------- articles without a meaning

    def references(self, entry: Entry) -> list[refer.Reference]:
        """What an entry refers to: all of its text if it has no meaning of its own, else its beginning."""
        if entry.key in BY_HAND:
            kind, words, under = BY_HAND[entry.key]
            return [refer.Reference(kind, [(w, "", "") for w in words], [(w, "", "") for w in under])]
        text = entry.sub.text if entry.sub else entry.record.article.text
        if entry.sub and IDEM.match(text):
            return [refer.Reference("same", [(refer.PREVIOUS, "", "")])]
        found = refer.read_references(text)[0] if text else []
        if not found and text:
            found = refer.read_loosely(text) if entry.pointer else refer.leading(text)
        return found

    def plan(self, entry: Entry) -> list[tuple[refer.Reference, list[Entry]]]:
        """Each reference with the entries it can mean; one entry when that is settled."""
        out = []
        for reference in self.references(entry):
            if reference.kind == "compound":
                found = self.under(entry, reference)
                if entry.sub and not found:          # "See s.v. mr̤ig-loćan", itself a compound
                    found = [c for c in self.settle(entry, reference, reference.targets[:1])[0] if c.sub]
                out.append((reference, found))
            else:
                out += [(reference, found) for found in self.settle(entry, reference, reference.targets)]
        return out

    def read_pointers(self) -> None:
        self.plans: dict[Entry, list[tuple[refer.Reference, list[Entry]]]] = {}
        self.make_plans()
        self.known = {e: self.meaning(e)[0] for e in self.plans if not e.gloss}
        self.log.clear()                                    # once more, now that the words referred to have a meaning
        self.make_plans()

    def make_plans(self) -> None:
        everything = [e for e in self.entries if e.lead in (None, e) or e.key in BY_HAND]
        everything += [c for e in self.entries for c in e.compounds]
        plans = {}
        for entry in everything:
            if entry.sub and not entry.pointer:
                if not self.known:
                    entry.notes += [tidy_reference(r.raw) for r in refer.leading(entry.sub.text)]
                continue
            if entry.sub and SELF.fullmatch(plain(entry.sub.text)):      # it has an article of its own
                found = self.narrow(entry, self.heads.find(entry.form))
                plans[entry] = [(refer.Reference("own article"), found)]
                continue
            plan = self.plan(entry)
            if plan:
                plans[entry] = plan
        self.plans = plans
        for entry in self.entries:                          # sad-gati and sad-guṇ, joined by a brace: "See s.v. sat"
            if entry.lead in (None, entry) or not any(r.kind == "compound" for r, _found in self.plans.get(entry.lead, ())):
                continue
            names = {fold(w.form) for w in entry.spellings}
            own = [(r, found) for r, found in self.plan(entry)
                   if r.kind == "compound" and len(found) == 1 and names & {fold(w.form) for w in found[0].spellings}]
            if own:
                self.plans[entry] = own
        self.share_out()

    def share_out(self) -> None:
        """Braced words that refer to several others: "khāsnā, khāsī = khāṅsnā, khāṅsī, qq.v." gives each its own."""
        for lead, members in self.members.items():
            plan = [(r, found) for r, found in self.plans.get(lead, ()) if len(found) == 1 and r.kind != "compound"]
            if members[0] is not lead or len({found[0] for _r, found in plan}) < 2:
                continue
            nearest = {}
            for entry in members:
                if entry.key not in BY_HAND:
                    scores = [max(likeness(fold(w.form), fold(v.form)) for w in entry.spellings for v in found[0].spellings) for _r, found in plan]
                    nearest[entry] = scores.index(max(scores))
            if len(set(nearest.values())) > 1:              # a word that is nearest to none of them goes to all
                for entry, i in nearest.items():
                    self.plans[entry] = [p for j, p in enumerate(plan) if j == i or j not in nearest.values()]
                    self.plans[entry].sort(key=lambda p: p is not plan[i])

    def meaning(self, entry: Entry, seen: tuple = (), kinds: set[str] | None = None) -> tuple[str, list[str]]:
        """(short meaning, tags of its word class), found by following references.  ``kinds`` are the kinds of word that
        the entry is asked for as: the noun sib "= śiva, q.v." is the god's name and not the adjective 'auspicious'."""
        if entry.gloss or entry in seen or len(seen) > 6:
            return self.meaning_as(entry, kinds), with_later_classes(entry.tags, entry.later)
        kinds = kinds or kinds_of_word(entry.tags)
        entry = entry if entry in self.plans else entry.lead or entry
        glosses, tags = [], []
        plan = self.plans.get(entry, ())
        for reference, found in plan:
            if len(found) != 1:
                continue
            gloss, more = self.meaning(found[0], (*seen, entry), kinds)
            if reference is plan[0][0]:
                gloss = self.quoted_part(reference, gloss)
            fuller = next((i for i, g in enumerate(glosses) if re.match(re.escape(g) + r"(?!\w)", gloss)), None)
            if fuller is not None:                           # "mad", then "mad, crazy, deranged"
                glosses[fuller] = gloss
            elif gloss and not any(re.match(re.escape(gloss) + r"(?!\w)", g) for g in glosses) and (not glosses or len("; ".join([*glosses, gloss])) <= LIMIT * 1.25):
                glosses.append(gloss)
                tags = tags or more
        if not glosses:                                      # homonyms that nothing tells apart: the meanings of each
            for reference, found in plan:
                if reference.kind in {"same", "corruption", "contraction", "see"} and 2 <= len(found) <= 3 and not glosses:
                    each = [self.meaning(e, (*seen, entry), kinds) for e in found]
                    glosses = [first_senses(g, (LIMIT - 4) // len(found)) for g, _tags in each if g]
                    kinds = [kinds_of_word(more) for _g, more in each]
                    tags = each[0][1] if all(k == kinds[0] for k in kinds) else []
        if not glosses:                                      # "incor. for zallat, 'error'", which is no headword
            glosses = [short_gloss(r.quoted, self.case, LIMIT) for r, found in plan if r.quoted and not found][:1]
        parts = [part for gloss in glosses for part in re.split(r"; (?![^()]*\))", gloss)]
        again = repeated(parts) if len(glosses) > 1 else ()                            # "= X, Y, and Z": what Y says like X
        return "; ".join(part for i, part in enumerate(parts) if i not in again), tags

    def meaning_as(self, entry: Entry, kinds: set[str] | None) -> str:
        """The meaning of an entry, or that of the later word class in it that is asked for."""
        own = kinds_of_word(entry.tags)
        if not entry.gloss or not kinds or not own or kinds & own or entry.key in self.by_hand or entry in self.plans:
            return entry.gloss
        text = (entry.sub or entry.record.article).text
        return short_meaning(text, self.case, LIMIT, lambda label: bool(kinds & kinds_of_word(class_tags(label))))[0] or entry.gloss

    def quoted_part(self, reference: refer.Reference, gloss: str) -> str:
        """ "corr. of ḵẖam 'upper arm'": the word means only this, not the 'curve' and 'crook' that ḵẖam means too."""
        quoted = reference.quoted
        first = re.split("[;,]", gloss)[0]
        if not quoted or reference.more or reference.kind == "compound" or reference.under or shares(quoted, first) or quoted.lower() in first.lower():
            return gloss
        return "; ".join(part for part in gloss.split("; ") if shares(quoted, part)) or short_gloss(quoted, self.case, LIMIT)

    def give_meanings(self) -> None:
        waiting = [e for e in (*self.entries, *(c for e in self.entries for c in e.compounds)) if e.pointer]
        answers = {e: self.meaning(e) for e in waiting}
        for entry, (gloss, tags) in answers.items():
            entry.gloss = gloss
            if not kinds_of_word(entry.tags):
                entry.tags += [t for t in tags if t in WORD_TAGS and t not in entry.tags]
        for entry, plan in self.plans.items():               # "= paṅgu, q.v.; — s.m. A horse of a silvery colour"
            if entry in answers or entry.sub or not entry.gloss or entry.key in self.by_hand or len(plan[0][1]) != 1:
                continue
            first = next(iter(read_senses(entry.record.article.text)), None)
            if first and not first.words:
                gloss = first_senses(self.quoted_part(plan[0][0], self.meaning(plan[0][1][0], (entry,), kinds_of_word(entry.tags))[0]), LIMIT // 2)
                parts = [part for text in (gloss, entry.gloss) for part in re.split(r"; (?![^()]*\))", text) if part]
                parts = [part for i, part in enumerate(parts) if i not in repeated(parts)]
                own = next((part for part in parts if part not in gloss), "")
                if gloss and own:
                    entry.gloss = first_senses("; ".join(parts), max(LIMIT, len("; ".join(parts[:parts.index(own) + 1])) + 1))
                    self.log["first meaning taken from the word referred to"] += 1

    # -------------------------------------------------------------------------- relations

    def same_shape(self, one: Entry, other: Entry) -> bool:
        a = house(one.form, one.profile)
        return any(alike(a, house(w.form, w.profile)) for w in other.spellings)

    def sounds_like(self, one: Entry, other: Entry) -> bool:
        a = house(one.form, one.profile)
        return self.same_shape(one, other) or any(kin(a, house(w.form, w.profile), headword=True) for w in other.spellings)

    def one_word(self, entry: Entry, target: Entry) -> bool:
        """Whether two words that an article equates are forms of one word: the same consonants in the same places."""
        kinds, others = kinds_of_word(entry.tags + entry.later), kinds_of_word(target.tags + target.later)
        letters, theirs = set(entry.record.letters.split()), set(target.record.letters.split())
        if kinds and others and not kinds & others or not letters & theirs and "?" not in letters | theirs:
            return False
        if letters == theirs and letters in ({"S"}, {"A"}):             # two loans, each with a history of its own
            return False
        if "H" not in letters | theirs and max(likeness(entry.form, w.form) for w in target.spellings) < 0.5:
            return False
        if not shares(entry.meaning, f"{target.gloss}; {plain(target.record.article.text)}"):
            return False
        mine = {bones for w in entry.spellings for bones in skeletons(house(w.form, w.profile))}
        return any(mine & set(skeletons(house(w.form, w.profile))) for w in target.spellings)

    def above(self, entry: Entry) -> set[Entry]:
        """Everything that an entry hangs on."""
        out, todo = set(), [entry]
        while todo:
            e = todo.pop()
            for up in ([e.variant_of] if e.variant_of else []) + e.derived_from:
                if up not in out:
                    out.add(up)
                    todo.append(up)
        return out

    @staticmethod
    def formed_from_verb(entry: Entry, target: Entry) -> bool:
        """ "rokan, s.f. Hindrance (i.q. roknā)": a noun that the book equates with a verb is no second form of it."""
        kinds, others = (kinds_of_word(with_later_classes(e.tags, e.later)) for e in (entry, target))
        return others == {"verb"} and bool(kinds) and "verb" not in kinds

    def attach(self, entry: Entry, kind: str, target: Entry, how: str) -> bool:
        """Hang ``entry`` on ``target`` as a variant or a derived word, unless that makes a circle."""
        target = target.merged_into or target
        if target is entry or entry in self.above(target) or entry.variant_of or (kind == "variant" and entry.derived_from):
            return False
        if kind == "variant" and how in EQUATED and self.formed_from_verb(entry, target):
            kind = "derived"
        if kind == "variant":
            entry.variant_of = target
        elif target not in entry.derived_from:
            entry.derived_from.append(target)
        entry.reference = entry.reference or how
        return True

    def follow_references(self) -> None:
        words = {"corruption": "corruption of", "contraction": "contraction of"}
        for entry, plan in self.plans.items():
            for reference, found in plan:
                kind = reference.kind
                if len(found) != 1:
                    self.log[f"{'compound' if entry.sub else 'headword'}, {kind}: {'several' if found else 'none'}"] += 1
                    if found and not entry.candidates:
                        entry.candidates = found
                        entry.reference = "several words fit"
                    continue
                target = found[0]
                self.log[f"{'compound' if entry.sub else 'headword'}, {kind}: found"] += 1
                if entry.sub:
                    if kind == "own article":
                        self.merge(entry, target)
                    continue
                if entry.variant_of or entry.derived_from:
                    continue
                if target.sub and kind == "compound":
                    self.merge(target, entry)
                elif kind in {"same", "see", "corruption", "contraction"}:
                    self.used.add(entry)                    # not where a word named before this one can be two words
                    if self.same.get(entry, self.same_shape(entry, target)) and not entry.candidates:
                        self.attach(entry, "variant", target, kind)
                elif kind in {"plural", "form"}:
                    self.attach(entry, "variant", target, kind)
                    if kind == "plural" and "pl" not in entry.tags:
                        entry.tags.append("pl")
                elif kind in {"feminine", "diminutive", "intensive", "causative"}:
                    self.attach(entry, "derived", target, kind)
                    entry.tags += [t for t in [{"feminine": "f", "causative": "caus"}.get(kind, kind)] if t not in entry.tags]
            if not entry.variant_of and not entry.sub:
                said = [r for r, _f in plan if r.kind in {"same", "corruption", "contraction"}]
                if said:
                    entry.notes.append("; ".join(dict.fromkeys(tidy_reference(r.raw) if r.raw else self.named_by_hand(r) for r in said)))

    def named_by_hand(self, reference: refer.Reference) -> str:
        return "= " + " or ".join(self.keyed[w].form if w in self.keyed else w for w, _d, _a in reference.targets)

    def named(self, table: str, row: dict[str, str]) -> list[Entry]:
        """The words that a row of a table of sources names."""
        found = [self.keyed[f"{KEY}:{key}"] for key in row["Source"].split("|") if key]
        if "|".join(e.form for e in found) != row["Word"]:
            raise ValueError(f"{table}: {row['Entry']} names {[e.form for e in found]}, not {row['Word']}")
        return found

    def sources_of(self, row: dict[str, str]) -> tuple[str, list[Entry]]:
        """A row of ``sources_by_hand.csv``: "derived", "variant" or "none", and the words that it names."""
        found = self.named("sources_by_hand.csv", row)
        if bool(found) != (row["Relation"] in {"derived", "variant"}):
            raise ValueError(f"sources_by_hand.csv: {row['Entry']} is {row['Relation']} of {row['Word'] or 'nothing'}")
        return row["Relation"], found

    def source(self, entry: Entry, word: relate.Word, relation: relate.Relation, first: bool = True) -> list[Entry]:
        """The headwords that a bracket can mean by one word."""
        if word.roman in (refer.NEXT, refer.PREVIOUS):
            return self.neighbour(entry, 1 if word.roman == refer.NEXT else -1)
        # "inf. n. of مثل 'to compare'" and "برية barīyat" are Arabic, not headwords
        if not word.roman and not word.deva or "ة" in word.arab:
            return []
        letters, own = set(entry.record.letters.split()), self.group(entry)
        roman = spelling.roman(word.roman)
        quoted = re.sub(r"[^\w\s-]", "", word.quoted).strip().lower()
        meaning = f"{entry.meaning}; {relation.quoted}"
        wanted = kinds_of_word(class_tags("v.n." if word.verb else SOURCE_CLASS.get(relation.kind, "")))
        names = {fold(w.form) for w in entry.spellings}

        def says(e: Entry) -> bool:
            return bool(shares(quoted, plain(e.record.article.text)))

        def possible(e: Entry) -> bool:
            other = set(e.record.letters.split())
            if re.search(r"\bletter of the\b", e.gloss):
                return False
            if not word.seen and other and word.letter not in other and (letters == {"S"} and not other & {"S", "H"} or letters and letters <= {"P", "A", "T"} and not other & {"P", "A", "T"}):
                return False
            scripts = [script_key(a) for w in e.spellings for a in w.arab]
            if word.arab and scripts and max(likeness(script_key(word.arab), s) for s in scripts) < 0.7:
                return False
            if roman.endswith("nā") and wanted == {"verb"} and "verb" not in e.tags:
                return False
            if quoted and not word.seen and not says(e) and quoted not in e.meaning.lower():
                return False
            # a short word without "q.v." is often no headword but a root or an ending
            return word.seen or len(roman) > 3 or any(w.form in (roman, roman[:-1] if roman.endswith("a") else roman) for w in e.spellings)

        found = [e for e in self.heads.find(roman, (word.deva, word.arab), own) if possible(e)]
        if not found and "S" in letters | ({"S"} if word.deva else set()) and re.search(r"[^aāeiouīūĕǒ]a$", roman):
            found = [e for e in self.heads.find(roman[:-1], (word.deva, word.arab), own) if "S" in e.record.letters and possible(e)]
        # another letter of the same sound (faṣd, fasād): right only if the meaning agrees, or with "q.v."
        def exact(e: Entry) -> bool:
            own_script = {script_key(a) for w in entry.spellings for a in w.arab}
            return any(same_letters(w.form, x) for w in e.spellings for x in ([roman, roman[:-1]] if roman.endswith("a") else [roman])) or any(
                script_key(a) == script_key(word.arab) or any(o.startswith(script_key(a)) for o in own_script) for w in e.spellings for a in w.arab)

        found = self.main_words(found)
        near = not found or not word.seen and not any(map(exact, found))
        if not found:
            found = [e for e in self.heads.nearest(roman, own) if possible(e)]
        tests = [
            lambda e: bool(e.gloss),
            lambda e: quoted and re.search(rf"\b{re.escape(quoted)}\b", e.meaning.lower()),
            lambda e: quoted and shares(quoted, e.meaning),
            lambda e: word.letter and word.letter in e.record.letters,
            lambda e: relation.kind == "sum" and first and len(roman) <= 3 and "prefix" in e.tags,
            lambda e: shares(meaning, e.meaning),
            lambda e: wanted & kinds_of_word(e.tags),
            lambda e: names & self.words_in(e),
            lambda e: not letters or letters & set(e.record.letters.split()),
        ]
        for test in tests:
            if len(found) > 1:
                found = [e for e in found if test(e)] or found
        if len(found) > 1 and len({id(e.lead) if e.lead else id(e) for e in found}) == 1:
            found = found[:1]
        if near and not (len(found) == 1 and shares(meaning, found[0].meaning)):
            return []
        return found

    def read_origins(self) -> None:
        """Words that their bracket derives from another headword: "(caus. of X)", "[X, q.v.+āʼī = Prk. …]"."""
        related = [entry.key for entry in self.sources if entry.variant_of or entry.derived_from]
        if related:
            raise ValueError(f"sources_by_hand.csv: these are already related to another word: {related}")
        for entry, (relation, found) in self.sources.items():
            for source in found:
                self.attach(entry, relation, source, "sum")
            said = next(filter(None, (relate.relations(b, entry.record.article.word_class, entry.form) for b in brackets(entry))), None)
            if said and relation == "derived":
                entry.tags += [tag for tag in said.tags if tag not in entry.tags]
        for entry in self.entries:
            if entry.variant_of or entry.derived_from or entry.lead not in (None, entry) or entry in self.sources:
                continue
            for bracket in brackets(entry):
                if NOT_ORIGIN.match(plain(bracket)) or QUALITY.fullmatch(plain(bracket)):
                    continue
                relation = relate.relations(bracket, entry.record.article.word_class, entry.form)
                if not relation:
                    continue
                found = [next(filter(None, (self.source(entry, w, relation, i == 0) for w in word.spelled())), []) for i, word in enumerate(relation.words)]
                known = [e[0] for e in found if len(e) == 1]
                self.log[f"bracket, {relation.kind}: {'found' if known else 'several' if any(found) else 'none'}"] += 1
                if known and relation.kind in {"same", "contraction", "corruption"}:
                    self.used.add(entry)
                    if self.same.get(entry, self.same_shape(entry, known[0])):
                        self.attach(entry, "variant", known[0], relation.kind)
                elif known and found[0] and len(found[0]) == 1:
                    for one in known:
                        self.attach(entry, "derived", one, relation.kind)
                    entry.tags += [t for t in relation.tags if t not in entry.tags]
                break

    def read_forms(self) -> None:
        """Words formed from another headword by an ending or a prefix, though Platts does not say so: abtarī from abtar."""
        for entry, bases in self.formed.items():
            if entry.variant_of or entry.derived_from:
                raise ValueError(f"sources_by_form.csv: {entry.key} {entry.form} is already related to another word")
            for base in bases:
                if not self.attach(entry, "derived", base, "form"):
                    raise ValueError(f"sources_by_form.csv: {entry.key} {entry.form} and {base.key} {base.form} make a circle")

    def merge(self, compound: Entry, head: Entry) -> None:
        """A compound that is also a headword: one row, that of the headword, derived from the compound's article."""
        if compound.merged_into or head.sub and head.merged_into:
            return
        compound.merged_into = head
        if not head.gloss:
            head.gloss = compound.gloss
        head.notes += [note for note in compound.notes if note not in head.notes]
        for word in compound.spellings:
            if all(fold(word.form) != fold(w.form) for w in head.spellings):
                head.spellings.append(word)
        for base in compound.derived_from:
            self.attach(head, "derived", base, "compound")

    def merge_compounds(self) -> None:
        """One row for a compound that is printed under several headwords, or that is a headword too."""
        seen: dict[str, list[Entry]] = defaultdict(list)
        for entry in self.entries:
            for new in entry.compounds:
                if new.merged_into or not new.sub.word_class:
                    continue
                heads = [h for h in self.heads.find(new.form, without=(entry,))
                         if loose(h.form) == loose(new.form) and h not in self.group(entry)
                         and kinds_of_word(h.tags) & kinds_of_word(new.tags) and shares(h.gloss, new.gloss)]
                if len(heads) == 1 and not heads[0].sub:
                    self.merge(new, heads[0])
                    self.log["compound that is a headword too"] += 1
                    continue
                twin = next((o for o in seen[loose(new.form)] if o.record is not new.record
                             and kinds_of_word(o.tags) & kinds_of_word(new.tags) and shares(o.gloss, new.gloss)), None)
                if twin:
                    self.merge(new, twin)
                    self.log["compound printed under two headwords"] += 1
                    continue
                seen[loose(new.form)].append(new)

    def hang_compounds(self) -> None:
        """A compound in the article of braced headwords hangs on the one it contains: ćiknā ghaṛā on ćiknā, not on ćikkaṇ."""
        def holds(head: Entry, new: Entry) -> float:
            return max(contained(new.form, word.form) for word in head.spellings)

        for lead, members in self.members.items():
            for new in lead.compounds if members[0] is lead else ():
                head = max(members, key=lambda m: (holds(m, new), m is lead))
                for entry in (new, new.merged_into) if new.merged_into else (new,):
                    if head is not lead and lead in entry.derived_from and entry is not head and entry not in self.above(head):
                        entry.derived_from = list(dict.fromkeys(head if e is lead else e for e in entry.derived_from))
                        self.log["compound under another braced headword"] += 1

    def order_parts(self) -> None:
        """The parts of a compound in the order in which they stand in it."""
        for entry in self.everything():
            if len(entry.derived_from) > 1 and entry.reference != "sum":
                whole = fold(entry.form)
                entry.derived_from.sort(key=lambda e: min((whole.find(fold(w.form)[:4]) % 99 for w in e.spellings), default=99))

    def everything(self) -> list[Entry]:
        return [e for entry in self.entries for e in (entry, *entry.compounds)]

    def name_neighbours(self) -> None:
        """ "caus. of next" and "of the same verb" say nothing away from the page: put the word there."""
        for entry in self.everything():
            if not NEAR.search("; ".join([entry.etymology, *entry.notes])):
                continue

            def name(match: re.Match) -> str:
                step = 1 if match.group(1) == "next" else -1
                found = self.neighbour(entry, step)
                if not found:
                    return match.group()
                return f"the same {match.group(2)} as {found[0].form}" if match.group(2) else found[0].form
            entry.etymology = NEAR.sub(name, entry.etymology)
            entry.notes = [NEAR.sub(name, note) for note in entry.notes]

    def hang_groups(self) -> None:
        """Braced headwords: the others are variants of the first, if they are forms of one word."""
        for lead, members in self.members.items():
            if members[0] is not lead:
                continue
            relation, found = self.sources.get(lead, ("", []))
            for entry in members[1:]:
                # decided by hand: the first is a form of this one, as zīj of zīć
                if entry.variant_of or entry.derived_from or relation == "variant" and entry in found:
                    continue
                self.used.add(entry)
                if self.same.get(entry, self.same_shape(entry, lead)):
                    self.attach(entry, "variant", lead, "braced")
                else:
                    entry.notes.append(f"= {lead.form}")

    def follow_equals(self) -> None:
        """ "Fire, &c. = āg, q.v.", "A bite ( = kāṭ)": the two words mean the same.  Are they also forms of one word?

        All 1,677 pairs that sound alike have been read.  They are, if their consonants agree in place, except those that
        ``same_word_by_hand.csv`` calls synonyms; pairs with other consonants are only the ones that it lists.
        """
        for entry in self.entries:
            if entry.lead not in (None, entry) or entry in self.plans or entry.variant_of or entry.derived_from or entry in self.sources:
                continue
            reference = refer.equals(entry.record.article.text)
            if not reference or not entry.gloss:
                continue
            forms = [house(w.form, w.profile) for w in entry.spellings]
            for found in self.settle(entry, reference, reference.targets):
                target = found[0] if len(found) == 1 else entry
                if target is entry or target.sub or not self.sounds_like(entry, target):
                    continue
                self.used.add(entry)
                if self.same.get(entry, self.one_word(entry, target)) and self.attach(entry, "variant", target, "equal"):
                    self.log["equal in meaning: a form of the same word"] += 1
                elif not entry.variant_of:
                    entry.notes.append(f"= {target.form}")
                    self.log["equal in meaning: another word"] += 1
                break

    def build(self) -> list[Entry]:
        self.read_pointers()
        self.give_meanings()
        self.follow_references()
        self.merge_compounds()
        self.hang_groups()
        self.read_origins()
        self.follow_equals()
        self.read_forms()
        self.hang_compounds()
        self.order_parts()
        self.name_neighbours()
        for entry in self.everything():
            entry.tags = with_later_classes(entry.tags, entry.later)
        unused = [name for name in (*self.meant, *self.same) if name not in self.used]
        if unused:
            raise ValueError(f"decisions by hand that no reference asked for: {unused[:9]}")
        return self.entries


WORD_TAGS = KINDS_OF_WORD | {"m", "f", "mf", "n", "tr", "intr", "caus", "pl", "sg", "participle", "conjunctive-participle", "proper-noun",
                             "collective", "part", "ord", "inf", "ger", "impv"}


def tidy_reference(raw: str) -> str:
    """The printed reference without "q.v." and the like, and in roman letters alone where it has them."""
    text = plain(re.sub(r"\{[pd]:[^{}]*\}[,;]?\s*(?=\{i:)", "", raw))
    text = re.sub(r",?\s*q\.\s?v\.\s?s\.\s?v\..*$|\.\s\(.*$", "", text)
    text = re.sub(r",?\s*\(?q\.?\s?(?:q\.?\s?)?v\.?\)?(?:\s?s\.v\.)?", "", text)
    text = re.sub(r",' &c$", "'", re.sub(r"\s+", " ", text).strip(" ,.;:—()"))
    text = re.sub(r"^[A-Z][a-z]+ (?== )", "", text)         # "Camel = ūṅt"
    return re.sub(r"^A (?=dialec)", "a ", text)
