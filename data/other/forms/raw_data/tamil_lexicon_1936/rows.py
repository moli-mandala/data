"""Build the installed rows from the articles, their meanings and their links."""

from __future__ import annotations

import re
from collections import defaultdict
from urllib.parse import quote

import tamil
import wording
from book import Article, Book, table
from link import Link
from origin import read
from senses import Sense, Senses, class_label, label

KEY, LANGUAGE = "madras-tamil-lexicon", "Tamil"
FORM_FIELDS = ("Language_ID Parameter_ID Form Gloss Native Phonemic Notes Source Cognateset Etymology Entry_Key "
               "Variant_Of_Key Borrowed_From_Key Derivation_Parent_Keys Tags").split()
TEXT_FIELDS = "Form_ID Entry_Key Position Kind Format Content Source".split()
LITERAL = 10  # positions below 10 belong to the Etymology field

# ---------------------------------------------------------------- tags

WORD_CLASSES = {
    "n": "noun", "v": "verb", "tr": "tr", "intr": "intr", "adj": "adj", "adv": "adv", "aav": "adv", "part": "part", "pron": "pron",
    "conj": "conj", "prep": "prep", "int": "interj", "interrog": "interr", "inter": "interr", "demonst": "demonstrative",
    "demonstr": "demonstrative", "impers": "impersonal", "ind": "indecl", "indecl": "indecl", "pple": "participle", "imp": "impv",
    "opt": "opt", "rel": "relative", "pref": "prefix", "suff": "suffix", "aux": "auxiliary", "neg": "neg", "caus": "caus",
}
CONJUGATIONS = {  # number of a verb in the Lexicon → the classes of DEDR and of Jambu's other Tamil sources
    1: ("Tamil-class-1", "weak"), 2: ("weak",), 3: ("weak",), 4: ("Tamil-class-2", "weak"), 5: ("Tamil-class-3", "weak"),
    6: ("Tamil-class-4", "weak"), 7: ("Tamil-class-5", "middle"), 8: ("Tamil-class-5", "middle"), 9: ("Tamil-class-5", "middle"),
    10: ("Tamil-class-5", "middle"), 11: ("Tamil-class-6", "strong"), 12: ("Tamil-class-7", "strong"), 13: (),
}
STYLES = {"Loc": "dialectal", "Colloq": "colloquial", "Slang": "colloquial", "Mod": "modern", "Vul": "vulgar", "Obs": "archaic", "Cant": "argot"}
DIALECTS = {  # label → ID and name of the lect in cldf/dialects.csv
    "Tinn": ("tinn", "Tirunelveli"), "Nāñ": ("nancil", "Nāñcil-nāṭu"), "Tj": ("thanjavur", "Tañjāvur"), "Sm": ("salem", "Salem"),
    "Coim": ("coimbatore", "Coimbatore"), "S. A": ("southarcot", "South Arcot"), "Rd": ("ramnad", "Ramnad"),
    "J": ("tamil-jaffna", "Jaffna"), "Madr": ("tamil-madras", "Madras"), "Madu": ("tamil-madura", "Madura"),
    "Tp": ("tamil-trichinopoly", "Trichinopoly"), "Pudu": ("tamil-pudukkottai", "Pudukkottai"), "N. A": ("tamil-north-arcot", "North Arcot"),
    "Cg": ("tamil-chingleput", "Chingleput"), "Kodai": ("tamil-kodaikanal", "Kodaikanal"), "Āṉaimalai": ("tamil-anaimalai", "Āṉaimalai Hills"),
    "Tranquebar": ("tamil-tranquebar", "Tranquebar"), "Pond": ("tamil-pondicherry", "Pondicherry"), "Fr. In": ("tamil-pondicherry", "Pondicherry"),
    "C. N": ("tamil-chettinad", "Cheṭṭi Nāṭu"), "Nāṭ. Cheṭṭi": ("tamil-chettinad", "Cheṭṭi Nāṭu"), "Brāh": ("tamil-brahmin", "Brahmin Tamil"),
    "Muham": ("tamil-muslim", "Muslim Tamil"), "Parav": ("tamil-paravar", "Paravar Tamil"), "Kāṭar": ("tamil-katar", "Kāṭar Tamil"),
}


def dialect(usage: str) -> str:
    ident, name = DIALECTS[usage]
    return f"dialect:{LANGUAGE}:{ident}:{quote(name, safe='')}"


def said(a: Article) -> list[str]:
    """The word classes that the article prints, those of later sections included."""
    return [name for i, s in enumerate(a.sections) for name in ([s.label] if i else []) + s.head.classes]


def class_tags(a: Article) -> list[str]:
    printed = said(a)
    out = [WORD_CLASSES[word] for name in printed for word in re.findall("[a-z]+", name) if word in WORD_CLASSES]
    out += ["proper-noun"] if any(re.search(r"\bpr?\. ?n\b", name) for name in printed) else []
    if a.verb:
        out.insert(0, "verb")
        out = [tag for tag in out if tag != "noun"]
        numbers = [int(n) for name in printed for n in re.findall(r"\d+", name)]
        if not numbers:
            out.append("strong" if a.head.ending == "த்தல்" else "middle" if _MIDDLE.search(a.head.roman) else "weak")
        out += [tag for n in numbers for tag in CONJUGATIONS[n]]
    return out


# compounds of the verbs of classes 7 to 10, which end in ட்டல் or ற்றல் or drop their consonant
_MIDDLE = re.compile("(?:^|-)(?:īṉ|uṇ|eṉ|ēl|kal|kaḷ|kil|kēḷ|taḷ|tiṉ|teḷ|toḷ|tōl|tōḷ|nūl|nil|nōl|nōṉ|pūṇ|peḷ|māṇ|mīḷ|vil|vēḷ)$")

# ---------------------------------------------------------------- letters

_SYLLABLE = re.compile("(?:kṣ|[kcñṅṭṇtnpmyrlvḻḷṟṉjšṣshḵ])?(?:[aāiīuūeēoō]|ai|au)?")
_LETTER = re.compile(
    r"(?:the )?compound of |(?:the )?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d+th) (?:labial )?(?:letter|vowel|consonant)\b|"
    r"(?:the )?symbol of the close front |the guttural nasal$|a soft palatal$|(?:palatal|the lingual|a dental) sibilant$|aspirate$|a conjunct consonant |"
    r"letter representing \w+(?: \w+)?,? in pañca-paṭci$")
_NUMERAL = re.compile(r"symbol (?:for the (?:number|fraction)|of the fraction) |symbol for a marakkāl ")


def left_out(a: Article, senses: list[Sense]) -> str:
    """Letters of the alphabet and signs for numbers are no words."""
    if _SYLLABLE.fullmatch(a.head.roman) and senses:
        if all(_LETTER.match(s.text) for s in senses):
            return "a letter of the alphabet or a syllable"
        if all(_NUMERAL.match(s.text) for s in senses):
            return "a sign for a number"
    return ""


# ---------------------------------------------------------------- rows

_HOW = {"see": "see", "also": "also", "cf": "compare", "=": "="}


def key(a: Article) -> str:
    return f"tamil-lexicon:p{a.page}:e{a.entry}"


def source(a: Article) -> str:
    named = f", s.v. {a.head.roman}{raised(a.head.number)}" if a.head.number else ""
    return f"{KEY}[{'Supplement ' if a.supplement else ''}p. {a.printed_page}{named}]"


def raised(number: int) -> str:
    return str(number).translate(str.maketrans("0123456789", wording._DIGITS)) if number else ""


def cited(a: Article) -> str:
    return f"<i>{a.head.roman}{'-' if a.verb else ''}</i>{raised(a.head.number)}"


def verbal_noun(a: Article) -> str:
    """kēḷ- (ட்) → kēṭṭal, koḷ- (ளு) → koḷḷutal, araḷ- (ளு) → araḷutal, kai-vā- (வரு) → kai-varutal"""
    root = a.head.roman
    glide, full = tamil.roman(a.head.glide), re.sub(r"[\s-]", "", tamil.roman(a.head.full))
    made = {"ṭ": root[:-1] + "ṭṭal", "ṭa": root[:-1] + "ṭṭal", "ṟ": root[:-1] + "ṟṟal", "varu": root[:-2] + "varutal", "taru": root[:-2] + "tarutal"}
    if glide in made:
        return made[glide]
    if glide:  # after a short monosyllable the consonant is doubled
        return root + ("" if re.search("[āīūēō].$|[aiueo][^aiueoāīūēō-]+[aiueo]", root.split("-")[-1]) else root[-1]) + "utal"
    return next((x for x in [*made.values(), root + "tal", root + "utal", root[:-1] + "ṟal", root[:-1] + "ṭal"] if x.replace("-", "") == full), full)


class Rows:
    """The rows of forms.csv and of the literal meanings, in the order of the book."""

    def __init__(self, book: Book, senses: Senses, links: dict[tuple[int, int], Link]):
        self.book, self.senses, self.links = book, senses, links
        self.editorial: dict[tuple[int, int], dict[str, str]] = defaultdict(dict)  # place → field → what it says instead
        for r in table("editorial.csv"):
            self.editorial[int(r["page"]), int(r["entry"])][r["field"]] = r["value"]
        self.forms: list[dict[str, str]] = []
        self.texts: list[dict[str, str]] = []
        self.status: dict[tuple[int, int], str] = {}  # articles that are left out, and why
        self.build()

    def decision(self, a: Article, name: str) -> str | None:
        return self.editorial.get(a.place, {}).get(name)

    def build(self) -> None:
        for a in self.book.articles:
            if reason := left_out(a, self.senses.full(a)):
                self.status[a.place] = reason
        for a in self.book.articles:
            if a.place not in self.status:
                self.forms.append(self.row(a, self.kept(self.links[a.place])))

    def kept(self, link: Link) -> Link:
        """The link without the words that have no row: ka-kāram 'the letter ka' does not hang on the letter."""
        if link.variant and link.variant.place in self.status:
            link.variant = None
        if link.parents and link.parents[0].place in self.status:
            link.parents = []
        link.parents = [x for x in link.parents if x.place not in self.status]
        return link

    def row(self, a: Article, link: Link) -> dict[str, str]:
        senses = self.senses.full(a)
        where = source(a)
        if link.number:
            where += f";dedr[{link.number[1:].replace('a', 'App. ')}]"
        for i, s in enumerate(senses, 1):
            if s.literal and not s.source:
                self.texts.append(dict.fromkeys(TEXT_FIELDS, "") | {
                    "Entry_Key": key(a), "Position": LITERAL, "Kind": "literal-gloss", "Format": "text",
                    "Content": (f"({i}) " if len(senses) > 1 else "") + s.literal, "Source": where})
        return {
            "Language_ID": LANGUAGE, "Parameter_ID": link.number, "Form": a.head.roman,
            "Gloss": self.gloss(a, senses), "Native": a.head.tamil, "Phonemic": "", "Notes": self.notes(a, senses, link),
            "Source": where, "Cognateset": "", "Etymology": self.etymology(a, senses, link), "Entry_Key": key(a),
            "Variant_Of_Key": key(link.variant) if link.variant else "",
            "Borrowed_From_Key": f"id:{link.borrowed}" if link.borrowed and not link.number else "",
            "Derivation_Parent_Keys": "|".join(key(x) for x in link.parents), "Tags": " ".join(self.tags(a, link)),
        }

    # ------------------------------------------------------------ meanings

    def gloss(self, a: Article, senses: list[Sense]) -> str:
        fixed = self.decision(a, "gloss")
        own = self.senses.own[a.place].senses
        if fixed is None and len(own) == 1 and own[0].target and not own[0].text and not own[0].wanted:  # only "See X"
            fixed = self.decision(own[0].target, "gloss")
        if fixed is not None:
            return fixed
        everywhere = self.senses.everywhere(a)
        tagged = [u for u in everywhere if u in DIALECTS or u in STYLES and u != "Slang"]
        if len(senses) == 1:
            return senses[0].say(tuple(tagged))
        before = "; ".join(label(u) for u in everywhere if u not in tagged)
        return (f"({before}) " if before else "") + "; ".join(f"({i}) {s.say(tuple(everywhere))}" for i, s in enumerate(senses, 1))

    # ------------------------------------------------------------ tags

    def tags(self, a: Article, link: Link) -> list[str]:
        out = class_tags(a) + [t for t in link.tags if not t.startswith("loan")]
        everywhere = self.senses.everywhere(a)
        lects = [dialect(u) for u in everywhere if u in DIALECTS]
        out += [STYLES[u] for u in everywhere if u in STYLES and not (u == "Loc" and lects)]
        out += {"dial. var": ["dialectal"], "vul": ["vulgar"], "colloq": ["colloquial"]}.get(link.rule, [])
        out += ["alternate"] if link.variant else []
        out += [t for t in link.tags if t.startswith("loan")]
        if link.number.startswith("da") and (donor := self.donor(a)):  # DEDR's supplement to DBIA lists loans
            out += ["loanword", f"loan:{donor}"]
        elif a.star and not link.rule:  # the asterisk of the first volume: not a Tamil word
            out.append("loanword")
        return list(dict.fromkeys(out + lects))

    @staticmethod
    def donor(a: Article) -> str:
        """The language that the Lexicon derives the word from."""
        term = next((c.terms[0] for c in a.claims if c.sign == "<" and c.terms), None)
        if term and term.kind == "foreign" and not term.doubtful:
            return (term.language.split(", ")[0] or "Sanskrit").replace(" ", "")
        return ""

    # ------------------------------------------------------------ origin

    def etymology(self, a: Article, senses: list[Sense], link: Link) -> str:
        fixed = self.decision(a, "etymology")
        if fixed is not None:
            return f"<p>{fixed}</p>" if fixed else ""
        head, out = a.sections[0].head, []
        whole = wording.origin(a.claims)
        if whole and not self.told(a, link):
            before = "(1) " if len(senses) > 1 and not head.origin else ""  # it stands with the first meaning
            out.append(before + whole)
        if head.cognates:
            out.append(f"cognates: {wording.cognates(head.cognates)}")
        for i, s in enumerate(senses, 1):
            claims = wording.origin(s.claims)
            out += [f"({i}) {claims}"] if claims else []
            out += [f"({i}) cognates: {wording.cognates(s.cognates)}"] if s.cognates else []
        for section in a.sections[1:]:
            as_ = f"as {class_label(section.label)} "
            claims = wording.origin(read(section.head.origin))
            out += [as_ + claims] if claims else []
            out += [f"{as_}cognates: {wording.cognates(section.head.cognates)}"] if section.head.cognates else []
        return f"<p>{' '.join(map(wording.sentence, out))}</p>" if out else ""

    @staticmethod
    def told(a: Article, link: Link) -> bool:
        """Whether the links already say all that the book says about the origin."""
        if len(a.claims) != 1:
            return False
        claim, = a.claims
        plain = all(t.kind == "tamil" and not t.doubtful and not re.sub(r"^id\.(?: = [a-z ]+)?$", "", t.note) for t in claim.terms)
        return bool(link.parents) and len(link.parents) >= len(claim.terms) and plain and not claim.rivals and link.rule == claim.sign

    # ------------------------------------------------------------ notes

    def notes(self, a: Article, senses: list[Sense], link: Link) -> str:
        fixed = self.decision(a, "notes")
        if fixed is not None:
            return fixed
        own = self.senses.own[a.place]
        where: dict[tuple[str, str], list[int]] = defaultdict(list)  # (how, word) → numbers of the meanings
        supplied = set()
        for i, s in enumerate(senses, 1):
            for how, word, found in s.references:
                if how in _HOW:
                    where[how, self.named(word, found)].append(i)
                    if s.supplied:
                        supplied.add(self.named(word, found))
        told = [r for s in senses for r in s.references]
        for how, word, found in own.references:
            if how in _HOW and (how, word, found) not in told:
                where.setdefault((how, self.named(word, found)), [])
        if link.variant and not (own.senses and own.senses[0].text):
            where.pop(("see", cited(link.variant)), None)
        groups: dict[tuple[str, tuple[int, ...]], list[str]] = defaultdict(list)
        for (how, word), numbers in where.items():
            numbers = tuple(dict.fromkeys(numbers))
            groups[_HOW[how], () if len(numbers) == len(senses) else numbers].append(
                word + (" (not an entry of the book; its meaning is supplied)" if word in supplied else ""))
        out = [(f"({_ranges(numbers)}) " if numbers else "") + f"{how} {', '.join(words)}" for (how, numbers), words in groups.items()]
        out += [wording.marked(remark) for remark in own.remarks]
        if a.head.glide or a.head.full:
            out.append(f"verbal noun <i>{verbal_noun(a)}</i>" if a.verb else f"also <i>{tamil.roman(a.head.full)}</i>")
        return "; ".join(out)

    @staticmethod
    def named(word: str, found: list[Article]) -> str:
        if len(found) == 1:
            return cited(found[0])
        return wording.native(re.sub(r",.*$", "", word))


def _ranges(numbers: tuple[int, ...]) -> str:
    """1, 2, 3, 7 → 1-3, 7"""
    out: list[list[int]] = []
    for n in numbers:
        if out and n == out[-1][-1] + 1:
            out[-1].append(n)
        else:
            out.append([n])
    return ", ".join(f"{x[0]}-{x[-1]}" if len(x) > 2 else ", ".join(map(str, x)) for x in out)
