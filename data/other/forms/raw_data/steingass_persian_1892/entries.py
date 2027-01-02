"""The dictionary as a list of words with their spellings, meanings and relations to each other."""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field

from describe import EMPTY_ARTICLE, Case
from extract import corrected
from parse import ITEM, LANGUAGE, Article, Word, plain, read_article
from script import fits, letters, plain_script

KEY = "steingass1892"

# the language letters as they should stand: DSAL mistypes some, and the book prints B for A once (p. 975)
LETTERS = {"ā": "a", "o": "a", "Aa": "A", "B": "A", "AT": "A T", "AP": "A P", "AG": "A G", "T?": "T", "PORT": "PORT",
           "at": "a t", "ta": "t a", "ga": "g a", "ah": "a h", "apt": "a p t", "U": "U"}
LANGUAGES = {"A": "Arabic", "T": "Turkish", "G": "Greek", "H": "Hindi", "M": "Mongolian", "SY": "Syriac", "S": "Sanskrit", "L": "Latin",
             "E": "English", "R": "Russian", "PORT": "Portuguese", "HE": "Hebrew", "SP": "Spanish"}


# --------------------------------------------------------------------------------------- spellings

STRAY = str.maketrans("ōēîûâàíṛ", "oeīūāāir")                  # the signs that the book or DSAL now and then has in place of its own: āfirīn-gōy, matrîz


def clean_roman(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace("?", "").translate(STRAY)
    text = re.sub(r"(?<=[a-z])\.(?=[a-z])", "-", re.sub(r"\s*-\s*", "-", re.sub(r"\s+", " ", text)))
    text = text.strip(" .,;=")
    return text[:1].lower() + text[1:] if re.match("[A-Z]", text) else text


# feminine words that Persian writers also spell with ة although the book gives the Persian ending -a
KEEPS_TA = {(504, 22), (766, 54), (1304, 17)}


def clean_persian(text: str, roman: str, arabic: bool = False, keep: bool = False) -> str:
    """A Persian spelling as it is usually written: one shape for each letter, and the book's loose ends joined."""
    text = re.sub("\u200d\\s+(?=\\w)", "", text)                                            # مسلو‍ ع
    text = plain_script(text)
    if len(letters(text)) > 1:                                                              # vowel signs: تیزاَب, and یسیراُ for یسیراً
        text = re.sub("[\u064b-\u0650]$", "\u064b" if roman.endswith("-an") else "\\g<0>", re.sub("[\u064c\u064f]$", "\u064b", text) if roman.endswith("-an") else text)
        text = re.sub("[\u064e-\u0650]|(?<=ه)\u0651", "", text)
    words, sounds = text.split(" "), re.split(r"[\s-]+", roman)
    if len(words) > len(sounds) == 1:                                                       # با بلی bābilī: the typist took the gap after such a letter for a space
        words = re.sub("(?<=[اآأإدذرزژوؤةىء]) (?=.)", "", text).split(" ")
    if len(words) == len(sounds):
        for i, (word, sound) in enumerate(zip(words, sounds)):
            word = re.sub("^ا(?=.)", "آ", word) if re.match("ʼ?ā", sound) and not re.match("اء", word) else word
            word = re.sub("^آ", "ا", word) if re.match("[aiu]", sound) else word
            if word.endswith("ة") and not arabic and not keep and re.search(r"[ai]h?$", sound):
                word = word[:-1] + "ه"
            if sound.endswith("āʼ"):
                word = re.sub("أ$", "اء", word)
            word = re.sub("ؤ$", "وء", word) if sound.endswith("ʼ") and re.search("ūʼ$|wʼ$", sound) else word
            words[i] = word
    return " ".join(words)


@dataclass
class Spelling:
    form: str                                               # roman
    native: str = ""
    label: str = ""                                         # printed before it: "fem.", "in P.", "or" …


@dataclass(eq=False)
class Entry:
    """One word with a meaning: a headword, or another word inside its article."""

    index: int
    article: Article
    word: Word
    letter: str                                             # "A", "a t", "" …
    spellings: list[Spelling]
    others: list[Spelling] = field(default_factory=list)    # other words that the article names: "fem. X", "pl. X"
    alternates: list[Spelling] = field(default_factory=list)        # compounds with another last member: "qīr-dār (zada)"
    further: list[Spelling] = field(default_factory=list)   # other pronunciations: "in P. falān", "vulg. safrī"
    text: str = ""                                          # the meanings, marked
    sense: str = ""                                         # the same without a remark on the word at their beginning
    gloss: str = ""
    tags: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    origin: list[str] = field(default_factory=list)         # what the book says on the origin, in its words
    relations: list["Relation"] = field(default_factory=list)
    variant_of: "Entry | None" = None
    derived_from: list["Entry"] = field(default_factory=list)
    worked_out: bool = False                                # its parts were found by this import; the book does not name them
    borrowed_from: "Entry | None" = None
    meaning_of: "Entry | None" = None                       # the word whose meaning it has, if the article gives none

    @property
    def key(self) -> str:
        part = {"head": "", "homonym": f":homonym:{self.word.part}"}.get(self.word.kind, f":word:{self.word.part}")
        return f"{KEY}:p{self.article.page:04d}:e{self.article.number:03d}{part}"

    @property
    def place(self) -> str:
        """Page, article and part: "470.16:4b"."""
        return f"{self.article.page}.{self.article.number}{':' if self.word.part else ''}{self.word.part}"

    @property
    def at(self) -> tuple[int, int]:
        """Page and number of its article."""
        return self.article.page, self.article.number

    @property
    def form(self) -> str:
        return self.spellings[0].form

    @property
    def arabic(self) -> bool:
        return "A" in self.letter.split()

    def __repr__(self) -> str:
        return f"{self.place} {self.form}"


# ---------------------------------------------------------------------------------- remarks on a word

@dataclass
class Relation:
    kind: str                                               # "pl", "f", "for", "from", "same", "see" …
    targets: list[tuple[str, str, str]]                     # (language letter, Persian, roman); ("", "", "preceding")
    joined: str = ""                                        # "and" | "or"


TARGET = rf"(?:(?:(?:the )?{LANGUAGE}\.|[Aa]n?|[Tt]he(?: simple| verb| noun| preposition)?) )?(?:\{{p:[^{{}}]*\}}(?: ?\{{i:[^{{}}]*\}})?|\{{i:[^{{}}]*\}}|(?:preceding|following|previous|next|last)\b)"
OPERATORS = [
    ("pl f", r"(?:pl\. fem\.|fem\. pl\.)"), ("pl", r"(?:obl\. |irreg\. |irr\. )?pl(?:ur(?:als?)?)?\.?"), ("du", r"(?:obl\. )?(?:du\.|dual)"), ("f", r"(?:fem|f)\.?"),
    ("diminutive", r"dim(?:in)?\.?"), ("neg impv", r"(?:prohib(?:itive)?\.?|imp\. negat\.)"), ("impv", r"imp(?:er(?:at(?:ive)?)?)?\.?(?: (?:and|or) (?:participle|part\.|root))?"),
    ("caus", r"(?:caus(?:al|ative)?\.?|transitive)"), ("pass", r"pass(?:ive)?\.?"), ("participle", r"(?:(?:pres|contracted|past)\.? )?part(?:iciple)?\.?"), ("neg", r"neg\."),
    ("pret", r"pret(?:erite)?\.?"), ("comp", r"(?:comp|superl|elative)\.?"), ("agent", r"(?:ag\.?|agent)"), ("inf", r"inf(?:in)?\.?"),
    ("obl", r"(?:obl(?:ique)?\.?(?: case)?|inflection)"), ("voc", r"voc(?:ative)?\.?"), ("aor", r"(?:\w+ person )?(?:sing\. |pl\. )?(?:aor|pres)\.?(?: ind\.)?|\w+ person(?: sing\.| pl\.)?"),
    ("tr", r"v\. ?a\.?"),
]
OPERATOR = "|".join(f"(?P<k{i}>{pattern})" for i, (_, pattern) in enumerate(OPERATORS))
RELATION = re.compile(
    rf"(?:(?:{LANGUAGE}\. )?(?:{OPERATOR}) (?:of|from) |(?P<short>(?:(?:an? )?(?:abbreviat|contract|short|corrupt)\w*\.?|abbrev\.|contr\.|corr\.|corrupted form|vulg\. form)(?: (?:form|inf\.))? (?:of|for|from|to) |shortened (?=\{{)|originally (?=\{{)"
    rf"|(?:(?:probably |perhaps )?(?:poet\.|vulg\.|m\.c\.|probably|perhaps|used|commonly)? ?for|by Imālah (?:for|of)|misreading for|(?:probably |perhaps )?mis\w+ (?:for|of)) )"
    rf"|(?P<from>(?:(?:probably|perhaps|derived) )?from )|(?P<same>(?:equivalent to|equiv\. to|=) ?)|(?P<see>(?:see|q\. ?v\. under|see under|cf\.) ))"
    rf"(?P<targets>{TARGET}(?:,? (?:q\. ?v\. )?(?:and|or) {TARGET}| ?\+ ?{TARGET})*)"
)


def operator(found: re.Match) -> str:
    return next((name for i, (name, _) in enumerate(OPERATORS) if found[f"k{i}"]), "")


DANGLING = re.compile(rf"(?:(?:{OPERATOR}) of(?:,? and =)?|(?P<short>for)(?: {LANGUAGE}\.)?)")     # "(pl. of) —": the word of the next article


def read_relations(remark: str) -> list[Relation]:
    out = []
    for found in RELATION.finditer(remark):
        kind = operator(found) or next(k for k in ("short", "from", "same", "see") if found[k])
        targets = []
        for target in re.finditer(TARGET, found["targets"]):
            text = target.group()
            persian, roman = re.search(r"\{p:([^{}]*)\}", text), re.search(r"\{i:([^{}]*)\}", text)
            language = re.match(rf"(?:the )?({LANGUAGE})\.", text)
            word = re.search(r"preceding|following|previous|next|last", text) if not persian and not roman else None
            targets.append((language.group(1) if language else "", persian.group(1) if persian else "",
                            word.group() if word else clean_roman(roman.group(1)) if roman else ""))
        joined = re.search(r" (and|or) | (\+) ", found["targets"])
        out.append(Relation(kind, targets, (joined.group(1) or "and") if joined else ""))
    return out


# other pronunciations and spellings: "in P. {i:falān}", "vulg. {i:safrī}", "often pronounced {i:shafqat}"
FURTHER = re.compile(
    r"((?:(?:more|most|mostly|often|generally|commonly|usually|rarely|sometimes|better|pop\.|now|also|in poetry|in P\.|in Pers\.|in Persian|pronounced|spelt|written|vulg\.?|vulgarly|poet\.|prop\.|properly|correctly|by some|by others"
    r"|according to others|P\.|and|or),? )+)((?:\{p:[^{}]*\} ?)?\{i:[^{}]*\}(?:,? (?:(?:or|and|also) )?(?:\{p:[^{}]*\} ?)?\{i:[^{}]*\})*)"
)

# remarks that are no origin but say how the word is used
USE = [
    (r"^in (?:comp(?:os)?\.?|composition)$|used in comp", "in compounds", ""), (r"in Zand and P[āa]z", "in Zand and Pāzand", ""), (r"^in Zand$", "in Zand", ""),
    (r"^v\. ?n\.?$", "verbal noun", ""), (r"^m\. ?c\.?$", "", "colloquial"), (r"^poet\.?$", "", "poetic"), (r"^(?:pl|plur)\.?$", "", "pl"),
    (r"^(?:du\.?|dual)$", "", "du"), (r"^fem\.?$|^f\.$", "", "f"), (r"^pl\. fem\.$", "", "pl f"), (r"^\?$", "", "uncertain"), (r"^masc\.$", "", "m"), (r"^dim\.$", "", "diminutive"),
    (r"^obl\. pl\. used as nom\.$", "oblique case used as nominative", "pl"), (r"^obl\. du\. used as nom\.$", "oblique case used as nominative", "du"),
    (r"^imp\.$", "", "impv"), (r"^in P\.$|^P\.$|^A\.$", "", ""), (r"^s\.$", "", "noun"), (r"^an affix|^as an affix$|^before nouns$", "in compounds", ""),
]
DIALECT = re.compile(r"^\(?(in (?:the (?:dialect|language|idiom)s? of [^()]+|(?:Gīlān|Ḵẖ?w[āa]r[ai]zm|Khwārazm|Tūrān|Samarkand|ancient Persian|Pehlevi|Tartar|Hindī|Morocco|India|Mecca|Yaman|Persia|the Malay language|the Panjāb)))\)?$")


# what the word means part by part: "(elephant-foot)", "(wind in the fist)"; not "(Plinius)" or "(little used)"
NOT_LITERAL = re.compile(r"^(?:for|of|see|as|used|so|ut|with|little|name|pl|fem|dim|or|also|not|this|preterite|obl|sing|abbreviat|contract|v\.|v |adv|unsupp|doubt|prob|vulg|Zand|A\.|P\.|T\.|now|dual|last|extended|alpha|added|written)"
                         r"|\b(?:word|words|particle|preposition|interjection|seems|pye|idiom|dialect|comp|imperative|participle|pronoun|noun|verb|Arabic|Persian|adv|case|prefixed|inflection|suffix|singular|plural)\b|^[A-Z]\w+$|[;:=]")
LITERAL = re.compile(r"[A-Za-z][\w',\- ]{2,60}")
PAIRS = re.compile(r"(?:or )?(?:(?:\{p:[^{}]*\} ?)?\{i:[^{}]*\}(?:,? (?:or )?)?)+")


def exchanged(head: Spelling, persian: str, roman: str) -> Spelling:
    """A compound with another last member: "qīr-dār ({p:زده} {i:zada})" gives qīr-zada, "kār-gāh ({i:gah})" kār-gah."""
    parts, new = re.split(r"([\s-]+)", head.form), re.split(r"[\s-]+", roman)
    words = head.native.split(" ")
    if len(new) >= (len(parts) + 1) // 2 and len(parts) > 1:                            # a whole word of its own
        return Spelling(roman, persian)
    if len(parts) == 1 and len(roman) >= .7 * len(head.form):                           # jūjū (jūchū)
        return Spelling(roman, persian)
    if len(parts) == 1:                                                                 # kawargiyā (giyāh)
        cut = next((i for i in range(len(head.form) - 2, 1, -1) if head.form[i:i + 2] == roman[:2]), 0)
        if not cut:
            return Spelling(roman, persian)
        place = next((i for i in range(1, len(head.native)) if fits(head.native[i:], head.form[cut:])), 0)
        return Spelling(head.form[:cut] + roman, head.native[:place] + persian if place and persian else "")
    first, last = "".join(parts[:-2 * len(new) + 1]), "".join(parts[-2 * len(new) + 1:])
    if len(words) > len(new):
        native = " ".join(words[:-len(new)] + [persian])
    else:                                                                               # سازکاری (گاری)
        place = next((i for i in range(1, len(head.native)) if fits(head.native[i:], last) and fits(head.native[:i], first)), 0)
        native = head.native[:place] + persian if place else ""
    return Spelling(first + roman, native if persian else "")


# a remark that stands at the beginning of the meanings without brackets: "Imp. and participle of {i:toḵẖtan}, q.v.; spoil"
OPENING = re.compile(
    rf"^((?:imp(?:er(?:ative)?)?|caus|part(?:iciple)?|infin(?:itive)?|pret(?:erite)?|pass|pl|plural|contraction|contracted|abbreviation)\.?(?: and (?:verbal noun|participle|part\.|noun|root))?"
    rf" (?:of|for|from) {TARGET})(?:,? q\. ?v\.)?(?: (?:above|below))?(?:[,;.]\s*|$)", re.I)


# ------------------------------------------------------------------------------------------ the dictionary

IRREGULAR = {"men": "man", "women": "woman", "feet": "foot", "teeth": "tooth", "children": "child", "mice": "mouse", "lice": "louse", "wolves": "wolf", "leaves": "leaf",
             "knives": "knife", "thieves": "thief", "lives": "life", "oxen": "ox", "calves": "calf", "halves": "half", "geese": "goose", "wives": "wife", "loaves": "loaf"}


def stem(word: str) -> str:
    """An English word without its endings: "calamities" and "calamity", "doves" and "dove" are the same."""
    word = re.sub(r"(?:ies|y)$", "i", IRREGULAR.get(word, word)) if len(word) > 3 else IRREGULAR.get(word, word)
    before = ""
    while word != before:
        before, word = word, re.sub(r"(?<=\w\w\w)(?:ness|ings?|edly|ed|er|es|s|li|iti|abl|ful|ous|ion|ment|e|i)$", "", word)
    return re.sub(r"([^aeiou])\1$", r"\1", word)


def words_of(text: str) -> frozenset[str]:
    """The words of a meaning without their endings; "-if" and the like for those that carry little meaning."""
    return frozenset("-" + w if w in EMPTY else stem(w) for w in re.findall(r"[a-zæœ]{2,}", ITEM.sub(" ", text).casefold()))


EMPTY = frozenset("""the and for with from any one who which that what name kind sort being having made make called also are his its her into upon
    not but very such certain anything something person thing out all other another used their they him whose where when over under same
    see below above article word form of to in on at by as is it be he or an no if so we do up us me my go ye am oh re vs st thy thou art was were
    had has hath may can shall will would should more most much many also some each both &c etc viz ie eg qv mc pl sing fem masc adj adv subst inf imp part person persons thing things""".split())


class Dictionary:
    def __init__(self, articles=None):
        self.raw: dict[tuple[int, int], str] = {}               # the articles as DSAL has them
        self.fixes: dict[tuple[int, int], list[dict]] = {}      # the corrections of each
        self.articles: list[Article] = list(articles or ())
        for page, number, raw, html, fixes in corrected() if articles is None else ():
            self.articles.append(read_article(page, number, html))
            self.raw[page, number], self.fixes[page, number] = raw, fixes
        self.entries: list[Entry] = []
        self.of_article: dict[tuple[int, int], list[Entry]] = {}
        for article in self.articles:
            self._read(article)
        self.case = Case(plain(entry.text) for entry in self.entries)
        self.by_roman: dict[str, list[Entry]] = defaultdict(list)
        self.by_letters: dict[str, list[Entry]] = defaultdict(list)
        for entry in self.entries:
            for spelling in entry.spellings:
                if entry not in self.by_roman[spelling.form]:
                    self.by_roman[spelling.form].append(entry)
                if spelling.native and entry not in self.by_letters[letters(spelling.native)]:
                    self.by_letters[letters(spelling.native)].append(entry)

    def in_article(self, position: int) -> list[Entry]:
        """The words of the article at this position of the book."""
        article = self.articles[position]
        return self.of_article[article.page, article.number]

    # ---------------------------------------------------------------------- one article

    def _read(self, article: Article) -> None:
        letter = LETTERS.get(article.letter, article.letter)
        made = []
        for word in article.words:
            entry = Entry(len(self.entries), article, word, letter, [], text=re.sub(r"^&c\.,?\s*", "", "; ".join(word.meanings)))
            if word.kind == "homonym" and (own := re.match(rf"({LANGUAGE})\.(?:$| [^{{]*\{{)", "".join(word.forms[0].remarks))):
                entry.letter = {"Ar": "A", "Gr": "G", "Heb": "HE", "Syr": "SY"}.get(own.group(1), own.group(1))
                if own.group(1) in ("S", "Z") and "{" in own.group():               # "(S. {i:matsya}) a fish": a word related to it
                    entry.letter = ""
            self._spell(entry, letter)
            self._remarks(entry)
            entry.sense = entry.text
            if EMPTY_ARTICLE.search(entry.text) and "—" in entry.text:
                entry.relations += [Relation(operator(found) or "short", [("", "", "next article")]) for remark in entry.origin if (found := DANGLING.fullmatch(remark))]
            if opening := OPENING.match(entry.text):
                remark = re.sub(r" and (?:verbal noun|participle|part\.|noun|root)(?= )", "", opening.group(1))
                entry.relations += read_relations(re.sub("^(?:imperative|Imperative)", "imp.", remark[0].lower() + remark[1:]).replace("participle of", "part. of"))
                entry.sense = entry.text[opening.end():]
            self.entries.append(entry)
            made.append(entry)
        self.of_article[article.page, article.number] = made
        for n, entry in enumerate(made):
            if entry.word.kind != "homonym" and entry.word.phrases:
                there = [e for e in made[n + 1:] if e.word.forms[0].roman == entry.word.forms[0].roman]
                self._share_out(entry.word.phrases, [entry, *(e for i, e in enumerate(there) if all(x.word.kind == "homonym" for x in there[:i + 1]))])

    @staticmethod
    def _share_out(phrases: list[str], same: list[Entry]) -> None:
        """Give each phrase to the word whose meanings it shares: of tīr 'name of a month' and tīr 'arrow', tīr andāḵẖtan "To shoot
        with bow and arrow" to the second.  The rest go to the word that has got most of them."""
        if len(same) == 1:
            return
        meanings = [{w for w in words_of(e.text) if w[0] != "-"} for e in same]
        fits_best: list[int | None] = []
        for phrase in phrases:
            score = [len(words_of(phrase) & words) for words in meanings]
            fits_best.append(score.index(max(score)) if score.count(max(score)) == 1 else None)
        most = max(range(len(same)), key=lambda k: (fits_best.count(k), -k))
        shares = [[phrase for phrase, k in zip(phrases, fits_best) if (most if k is None else k) == i] for i in range(len(same))]
        for e, share in zip(same, shares):
            e.word.phrases = share

    def _spell(self, entry: Entry, letter: str) -> None:
        place = (entry.article.page, entry.article.number)
        for form in entry.word.forms:
            roman = clean_roman(form.roman)
            native = clean_persian(form.persian, roman, "A" in letter, place in KEEPS_TA) if form.persian and (form.own_persian or fits(form.persian, roman)) else ""
            spelling = Spelling(roman, native, form.label)
            if not roman:                                                   # "P. also {p:قاطبتا}": only another Persian spelling
                if entry.spellings and native:
                    entry.notes.append(f"also written {native}") if entry.spellings[-1].native else setattr(entry.spellings[-1], "native", native)
                continue
            if re.match(r"(?:for|from)\b", form.label):                     # ", for {i:firo-mayā}, Do not come down"
                entry.word.forms[0].remarks.append(f"{form.label} {{i:{form.roman}}}")
            elif re.match(r"(?:fem|f|pl|du|dual|imp|imper|caus|pass|sing)\b", form.label):
                entry.others.append(spelling)
            else:
                entry.spellings.append(spelling)
        if not entry.spellings and entry.others:
            entry.spellings.append(entry.others.pop(0))

    def _remarks(self, entry: Entry) -> None:
        """Sort the brackets after the headword: spellings, use, origin, relations to other words."""
        for form in entry.word.forms:
            for remark in form.remarks:
                remark = remark.strip(" ,;")
                if other := re.match(r"(pl|fem|f|du|dual|imp|sing)\.,? (?:or )?((?:\{p:[^{}]*\} ?)?\{i:[^{}]*\}(?:,? (?:or )?(?:\{p:[^{}]*\} ?)?\{i:[^{}]*\})*)$", remark):
                    for p, r in re.findall(r"(?:\{p:([^{}]*)\} ?)?\{i:([^{}]*)\}", other.group(2)):
                        for single in re.split(r",\s*|\s+or\s+", r):
                            entry.others.append(Spelling(clean_roman(single), clean_persian(p, clean_roman(single), entry.arabic) if p else "", other.group(1) + "."))
                    continue
                if remark == "{i:a.}":                                       # the letter for an Arabic element, misplaced (p. 210)
                    entry.letter = "a"
                    continue
                if PAIRS.fullmatch(remark) and "+" not in remark:
                    if entry.spellings[0].form.endswith("-"):                # bi- (به bi): the separate prefix has an article of its own
                        continue
                    for p, r in re.findall(r"(?:\{p:([^{}]*)\} ?)?\{i:([^{}]*)\}", remark):
                        for single in re.split(r",\s*|\s+or\s+", r):
                            roman = clean_roman(single)
                            entry.alternates.append(exchanged(entry.spellings[0], clean_persian(p, roman, entry.arabic) if p else "", roman))
                    continue
                if further := FURTHER.fullmatch(remark):
                    for p, r in re.findall(r"(?:\{p:([^{}]*)\} ?)?\{i:([^{}]*)\}", further.group(2)):
                        for single in re.split(r",\s*|\s+or\s+", r):
                            roman = clean_roman(single)
                            entry.further.append(Spelling(roman, clean_persian(p, roman, entry.arabic) if p else "", further.group(1).strip(" ,")))
                    continue
                if persian := re.fullmatch(r"or \{p:([^{}]*)\}", remark):
                    entry.notes.append(f"also written {plain_script(persian.group(1))}")
                    continue
                if "{" not in remark and not read_relations(remark) and LITERAL.fullmatch(remark) and not NOT_LITERAL.search(remark) and not any(re.search(pattern, remark) for pattern, _, _ in USE):
                    entry.notes.append(f"lit. '{remark}'")
                    continue
                use = next(((note, tag) for pattern, note, tag in USE if re.search(pattern, remark)), None)
                if use is None and (dialect := DIALECT.match(remark)):
                    use = (dialect.group(1), "")
                if use is not None and "{" not in remark:
                    entry.notes += [use[0]] if use[0] else []
                    entry.tags += use[1].split()
                    continue
                entry.origin.append(re.sub(r"\s*,?\s*qq?\. ?v\.(?: (?:above|below|p\. ?\d+))?", "", plain(re.sub(r"\{p:([^{}]*)\}", lambda m: plain_script(m.group(1)), remark))).strip(" ,;"))
                entry.relations += [r for r in read_relations(remark) if form is entry.word.forms[0] or r.targets[0][2] != "preceding"]
