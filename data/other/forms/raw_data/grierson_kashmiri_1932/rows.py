"""Source rows for Jambu from the articles that ``parse.py`` read, and what became of every lemma.

A lemma becomes a row when the dictionary explains it.  Its other spellings and its inflected
forms are variants of that row; the compounds and phrases of an article are derived from the
article's headword.  A lemma that only sends the reader elsewhere stays in the audit, unless it
is another spelling of the word it names.
"""
from __future__ import annotations

import collections
import re
import unicodedata as ud
from dataclasses import dataclass, field

from abbreviations import in_full
from definitions import ORIGIN, sentences
from grammar import REGISTER, grammar, relation_tags
from lemmas import Form
from parse import ELSEWHERE, Article, Node
from references import Place, References, Sense, Target, reference_key, skeleton, targets
from twins import join_twins

SOURCE = "grierson1932kashmiri"
LANGUAGE = "K"

# Articles on a letter of the alphabet or a vowel sign, not on a word
LETTERS = {
    (1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4), (2, 5), (3, 3), (3, 4), (3, 5), (3, 6), (3, 7), *((4, n) for n in range(1, 10)),
    (5, 1), *((5, n) for n in range(3, 11)), (76, 2), (156, 2), (180, 2), (180, 3), (274, 2), (274, 3), (320, 2),
    (370, 1), (381, 2), (504, 2), (546, 2), (617, 2), (677, 2), (678, 2), (823, 1), (861, 1), (960, 2), (961, 1), (1053, 2),
    (1092, 2), (1182, 2), (1214, 2),
}


@dataclass
class Row:
    """One line of the installed file."""
    key: str
    form: str
    gloss: str = ""
    native: str = ""
    notes: str = ""
    etymology: str = ""
    variant_of: str = ""
    parents: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    place: str = ""
    parameter: str = ""
    cognateset: str = ""

    def values(self) -> list[str]:
        return [LANGUAGE, self.parameter, self.form, self.gloss, self.native, "", self.notes, f"{SOURCE}[{self.place}]",
                self.cognateset, self.etymology, self.key, self.variant_of, "", "|".join(self.parents), " ".join(self.tags)]


@dataclass
class Decision:
    """What was done with one lemma, and why."""
    status: str = "installed"                          # installed, joined (to the rows of another article), audit-only
    reason: str = ""
    sense: Sense | None = None
    gloss: str = ""
    notes: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    alike: Place | None = None                         # the word this one is a spelling or form of
    parent: Place | None = None                        # the word this one is derived from
    review: list[str] = field(default_factory=list)


def key_of(article: Article, form: Form) -> str:
    first = article.nodes[0].forms[0] if article.nodes[0].forms else None
    return article.key if form is first else f"{article.key}:b{form.tag}"


def usable(form: Form) -> str:
    """Why a printed form cannot stand as a word of its own, or an empty string."""
    if not re.search(r"[^\W\d_]", form.roman):
        return "a number, not a word"
    if re.search(r"[˚ᵒ](?![^\s-])", form.roman) or form.roman.endswith("˚"):
        return "the printed ring could not be written out"
    if re.search(r"[^\w\s'’\-\u0300-\u036f]|[\u0600-\u06ff]", form.roman):
        return "a mark that is no letter"
    return ""


def clean(value: str) -> str:
    return re.sub(r"\s+", " ", ud.normalize("NFC", value)).strip(" .,;:?")


def clean_native(value: str) -> str:
    """The Nāgarī of one word, without the marks printed around it."""
    value = re.sub(r"\s+(?=[\u0901-\u0903\u093c\u093e-\u094d\u0951\u0952])", "", ud.normalize("NFC", value))      # {आल ॑छ़ू॒}
    value = re.sub(r"\s*-[\s-]*", "-", value)
    value = re.sub(r"\s+", " ", value).strip(" .,;:।?-")
    return value if re.fullmatch(r"[\u0900-\u097f\u200c\u200d\s'’\-]*", value) else ""


ADDENDA = 1243                                       # the page on which the ADDENDA begin
REGISTER_BRACKET = re.compile(r"\s*\((?P<bracket>poet|vill|village|obs|vulg|obsc|obsc\. abuse|m\.\s?c)\.?\)\s*|^(?P<bare>poet|vill|obs|vulg|obsc)\. (?=[a-z])")


def take_register(gloss: str) -> tuple[str, list[str]]:
    """``(vill.) a cat``: a label on the whole definition is a tag; on one sense of several it stays."""
    gloss = re.sub(r"(\((?:poet|vill|obs|vulg)\.\))(?: \1)+", r"\1", gloss)      # ``(poet.)`` of the word and of its definition
    found = [m for m in REGISTER_BRACKET.finditer(gloss)]
    if len(found) != 1:
        return gloss, []
    one = found[0]
    whole = one.start() == 0 or (one.end() == len(gloss) and ";" not in gloss)
    if not whole:
        return gloss, []
    word = (one["bracket"] or one["bare"]).split(".")[0]
    return (gloss[:one.start()] + " " + gloss[one.end():]).strip(" ,;"), [REGISTER.get(word, "poetic" if word == "m" else "")]


def form_labels(form: Form, node: Node) -> list[str]:
    """``‹x› m. or ‹y› f.``: a form with labels of its own does not take its neighbour's."""
    own = [f for f in node.entry.forms if f.labels]
    kinds = {tuple(f.labels) for f in own}
    if form.labels and len(kinds) > 1:
        rest = [x for x in node.entry.labels if not any(x in f.labels for f in own)]
        return form.labels + rest
    return node.entry.labels + [x for x in form.labels if x not in node.entry.labels]


# ‹ȧsⁱ› we, ‹tŏhⁱ› you, ‹suh› that: printed under ‹bŏh›, ‹ʦᵃh› and ‹tih›, but words with an origin of their own;
# so is ‹ʦāv›, he entered, which serves as a past participle of ‹aʦun›.  The others are words that the dictionary calls
# the same as another, its causative or its feminine, while Turner derives the two from different words
OWN_ORIGIN = {f"grierson-kashmiri:{x}" for x in (
    "p95:e1:b52", "p1056:e1:b39", "p969:e1:b76", "p1090:e6",
    "p109:e7",       # bimasyunᵘ, an earthworm: ‹buma-sin› stands under ‹bum›, land
    "p236:e16",      # dīār, a cedar: ‹diva-dār› stands under ‹div›, a god
    "p415:e1",       # khārun, to raise: ‹khasun›, to ascend
    "p618:e13",      # nō, not: ‹na›
    "p785:e1",       # paṭa, a slab: ‹paṭh›, a long strip of cloth
    "p793:e2",
    "p835:e2",       # ramun, to be pleased, to stay: ‹rambun›, to be adorned
    "p912:e7",       # sọ̆mbᵃrun, to collect: ‹samun›, to be collected
    "p999:e6",       # tōl, weight: ‹tul 3›
    "p1061:e5",      # ʦhapun, to be hidden: ‹chapun 1›
    "p1163:e7",      # watharāwun, to spread: ‹watharun›
    "p1229:e18",     # züñᵘ̈, a woman: ‹zonᵘ 1›, a man
)}
RELATIONS = {"2 p.p.": "Second past participle", "caus.": "Causative", "f.": "Feminine"}

# Articles that the ADDENDA print again, and paragraphs on how the headword is used, which are in its meaning
REPLACED = {(85, 12): 1245}
REMARKS = {(13, 1, 22), (961, 2, 1)}

# Persian letters beside a word that is Kashmiri, or Kashmiri in its first part -> the Persian part
PARTLY = {"کیه": "", "بڐشاه": "شاه", "یوگ پادشاه": "پادشاه", "کل چماق": "چماق", "کل کوره اهانت": "اهانت", "پوشه زار": "زار",
          "روت عرفه": "عرفه", "ڇنه آشنا": "آشنا"}

# Entries with several senses where ``i.q. ‹x›`` after the last one is said of the whole word: ‹hawus›, i.q. ‹hawas›
ONE_WORD = {(81, 15), (103, 8), (223, 4), (290, 5), (303, 21), (362, 15), (368, 1), (380, 2), (398, 5), (398, 18), (413, 14), (462, 1), (478, 21),
            (507, 7), (758, 4), (773, 20), (806, 8), (1223, 18)}

CASES = {"nom", "acc", "dat", "erg", "abl", "gen", "voc", "loc", "instr", "obl"}


def case_form(node: Node) -> bool:
    """A lemma that is only a case of the headword."""
    tags = set(grammar(node.entry.labels)[0])
    return bool(tags & CASES) and "adv" not in tags and not any(re.search(r"[\s-]", f.roman) for f in node.forms)


def conjugated(node: Node) -> bool:
    """A word with past participles is a verb, also where the class is missing or misprinted: ‹sạgᵃrun› m. (1 p.p. ‹sạgᵒrᵘ›), to sprinkle."""
    return node.meaning.gloss.startswith("to ") and any(re.match(r"[12]\s?p\.\s?p", x) for f in node.inflections for x in f.labels)


# The infinitive agrees with its object: ‹karun›, f. ‹karüñᵘ̈›, pl. ‹karȧnⁱ›, ‹karañĕ›; ‹dyunᵘ›, ‹diñᵘ̈›; ‹pyonᵘ›, ‹pë̆ñᵘ̈›
AGREEING = {"üñᵘ̈": "un", "ᵘ̈ñᵘ̈": "un", "ȧnⁱ": "un", "añĕ": "un", "ñĕ": "un", "iñᵘ̈": "yunᵘ", "inⁱ": "yunᵘ", "iñĕ": "yunᵘ",
            "ë̆ñᵘ̈": "yonᵘ", "ĕnⁱ": "yonᵘ", "ĕñĕ": "yonᵘ", "yiñᵘ̈": "yunᵘ", "yinⁱ": "yunᵘ", "yiñĕ": "yunᵘ"}
TO_DO = re.compile(r"\bto (?!(?:an?|the|this|that|these|those|its?|his|her|their|him|them|one|someone|some|any|each|every|another|others?|which|whom|"
                   r"what|whose|beyond|within|below|on)\b)[a-z]+\b")


def infinitive(text: str, gloss: str, verbs: set[str]) -> list[str]:
    """The tags of an infinitive whose label leaves that out: ‹māra karun› m., to knock down; ‹oshᵘ yunᵘ›, tears to come."""
    last = text.split(" ")[-1]
    ending = next((x for x in sorted(AGREEING, key=len, reverse=True) if last.endswith(x) and last[:-len(x)] + AGREEING[x] in verbs), "")
    first = re.split(r";|\bi\.e\.", re.sub(r"\([^()]*(?:\([^()]*\)[^()]*)*\)", "", gloss))[0].strip()
    if " " in text:
        found = (ending or last in verbs) and TO_DO.search(first) and not re.match("one who|that which", first)
    else:
        found = (ending or last in verbs or last.endswith("un")) and TO_DO.match(first)
    return (["verb", "pl"] if ending.endswith(("nⁱ", "ñĕ")) else ["verb"]) if found else []


CLASSES = {"noun", "verb", "adj", "adv", "pron", "num", "ord", "postp", "prep", "conj", "interj", "suffix", "prefix", "clitic", "pp",
           "participle"}


# ``Borrowed from Hindī``, ``A corruption of the English word``, ``A Sanskrit borrowed word``
BORROWED = re.compile(r"(?<!compounds )\bborrowed\b|\b(?:corruption of|cor\. from|corrupted from) (?:the )?(?=Sanskrit|English|Hind|Persian|Arabic)", re.I)
LENDERS = {"Sanskrit": "Sanskrit", "English": "English", "Hindī": "Hindi", "Hindōstānī": "Hindustani", "Persian": "Persian", "Arabic": "Arabic"}


def borrowed(remark: str) -> list[str]:
    """The tags of a word that the dictionary calls borrowed, or the corruption of a word of another language."""
    if not BORROWED.search(remark):
        return []
    named = re.search(r"\b(?:" + "|".join(LENDERS) + r")\b(?! (?:mantra|tradition))", remark)
    return ["loanword", f"loan:{LENDERS[named[0]]}"] if named else ["loanword"]


def etymology(node: Node, form: Form) -> tuple[str, list[str]]:
    """Where the dictionary says the word comes from: Persian letters beside it, or a remark."""
    parts: list[str] = []
    tags: list[str] = []
    persian = node.entry.persian
    if len(persian) > 1 and {f.run for f in node.entry.forms} == {run for run, _ in persian}:      # ‹gaib› ⟨غیب⟩ or ‹gaibī› ⟨غیبي⟩
        persian = [(run, word) for run, word in persian if run == form.run]
    for _, word in persian:
        doubt = word.startswith("?")
        compared = "cf. " in word
        script = re.sub(r"\s*[,،]\s*", "، ", clean(re.sub(r"^\??\s*(?:cf\.\s*)?", "", word)).strip("()="))
        if not re.search(r"[\u0600-\u06ff]", script):
            continue
        if script in PARTLY:
            parts += [f"The second part is Persian: {PARTLY[script]}"] if PARTLY[script] else []
            continue
        if doubt:
            parts.append(f"Perhaps Persian: {script}")
        elif compared:
            parts.append(f"Cf. Persian: {script}")
        else:
            parts.append(f"Origin: Persian: {script}")
            tags = ["loanword", "loan:Persian"]
    for bracket in node.entry.brackets:                       # (? = ⟨جزا فزا⟩), (? cf. Pers. ⟨کوزه⟩), (? = Turkī ⟨قاشق⟩)
        guess = re.match(r"\?\s*(?:spelling )?(?:(?:=|cf\.)\s*)?(?:Pers\. |(Turkī) )?(⟨[^⟩]*⟩(?: or ⟨[^⟩]*⟩)?)", bracket)
        if guess:
            parts.append(f"Perhaps {'Turkish' if guess[1] else 'Persian'}: {re.sub('[⟨⟩]', '', guess[2])}")
    parts += [re.sub(r"^\?\s*cf\. (?:the )?", "Perhaps compare ", text) for text in node.meaning.compared]
    for remark in node.meaning.remarks:
        for text in sentences(remark):
            if ORIGIN.search(text):
                text = re.sub(r"^cor\.(?= from)", "corrupted", re.sub(r"[⟨⟩]|\s*\{[^}]*\}", "", text), flags=re.I)
                parts.append(re.sub(r"^of which it is (?=the\b)|, q\.\s?v\.", "", text))
    parts = [in_full(part).rstrip(" .,") for part in parts]
    parts = [part[0].upper() + part[1:] for part in parts]
    for part in parts:
        tags = tags or borrowed(part)
    return "; ".join(dict.fromkeys(parts)), tags


# (?), (? spelling, L. 341, _chirma_), (? ‹tatūr› {ततूर्}): what Elmslie or Lawrence heard, and the word that it may be
DOUBTED = re.compile(r"\?\s*(?:$|spelling\b|incorr\.|[‹_])")
GUESSED = re.compile(r"\?\s*(?:spelling, \?\s*|incorr\. for )?((?:(?: or )?(?:‹[^›]*›|_[^_]*_)(?: \{[^}]*\})?)+)")
DERIVED = [(r"\bcaus", "Causative"), (r"\bdim", "Diminutive"), (r"\babs\. n", "Abstract noun")]
GOVERNS = re.compile(r"\bgoverning (?:the )?((?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\.?(?:(?:,| or| and| the)* ?(?:nom|acc|dat|ag|abl|gen|voc|loc|instr|obl)\.?)*)", re.I)
AFFIX = re.compile(r"^(?:(?:an?|the|two|Three forms of an?|m\.|masculine|feminine|primary|secondary|adjectival|adverbial|pleon(?:\.|astic)|interjectional|"
                   r"interrogative|negative|honorific|pronominal|exclamatory|Persian|common|intensive),? )*(suffix|suff\.|prefix)(?!\w)(?!ed)")
ITS = re.compile(r"^its ([^,;(]+?)(?=\s*(?:[,;(]|$))")
PARTICIPLE = {"2": "Second past participle", "3": "Third past participle"}
PAST = {"2": "Second past", "3": "Third past", "4": "Fourth past"}


class Builder:
    """Decides on every lemma and writes the rows."""

    def __init__(self, articles: list[Article]):
        self.articles = articles
        self.references = References(articles)
        self.decisions: dict[tuple[str, int], Decision] = {}
        self.rows: list[Row] = []
        self.by_key: dict[str, Row] = {}
        self.refused: dict[tuple[str, str], str] = {}               # (article, bold tag) -> why it is no row
        self.unknown = collections.Counter()
        self.enlarged: dict[str, Place] = {}                        # entry of the ADDENDA -> the word it adds to
        self.verbs = {clean(f.roman) for article in articles for node in article.nodes if "verb" in grammar(node.entry.labels)[0] for f in node.forms}
        self.joined: dict[str, str] = {}                            # key that no row has -> the row of another article that stands for it

    # -------------------------------------------------------------------------- what to install

    def decide(self, article: Article, number: int) -> Decision:
        node = article.nodes[number]
        out = Decision()
        if (article.page, article.ordinal) in LETTERS:
            return Decision("audit-only", "about a letter of the alphabet")
        if (article.page, article.ordinal) in REPLACED:
            return Decision("audit-only", f"printed again on p. {REPLACED[article.page, article.ordinal]}")
        if (article.page, article.ordinal, number) in REMARKS:
            return Decision("audit-only", "a remark on how the headword is used")
        if not any(not usable(f) for f in node.forms):
            return Decision("audit-only", usable(node.forms[0]) if node.forms else "no Kashmiri word printed in bold")
        if not number and article.page >= ADDENDA:
            earlier = self.added_to(article)
            if earlier and (node.entry.definition.startswith(".") or not node.meaning.gloss and not node.meaning.crosses):
                self.enlarged[article.key] = earlier
                if not node.entry.definition.startswith(". An additional meaning"):
                    return Decision("audit-only", f"adds to the word on p. {earlier.article.page}", self.references.sense(article, number))
                out.notes.append(f"Additional meaning of the word on p. {earlier.article.page}")
        sense = out.sense = self.references.sense(article, number)
        out.gloss, register = take_register(sense.gloss)
        if number and article.nodes[0].forms:                 # ‹babᵃri-byôlᵘ›, its seed, …
            out.gloss = ITS.sub(lambda m: f"the {m[1]} of {clean(article.nodes[0].forms[0].roman)}", out.gloss)
        out.tags += register + [kind.replace("suff.", "suffix") for kind in AFFIX.findall(out.gloss)]
        how, place = sense.how, sense.place
        if ELSEWHERE in node.entry.flags and how in ("page", "none") and self.decisions[article.key, 0].gloss:
            return out                                               # ``explained_elsewhere`` finds its row in the other article
        if how in ("own", "id."):
            self.related(article, number, out)
            self.equated(article, number, out)
        elif how in ("i.q.", "the same as", "="):
            if place and (self.same_word(node.forms[0], place) or self.printed_with(node, place)) and (number or article.key not in OWN_ORIGIN):
                out.alike = place
            else:
                out.notes.append(f"Same as {self.spelled(sense)}")
            self.equated(article, number, out)
        elif how in ("see", "s.v."):
            if place and self.printed_there(node, place, article, number):
                return Decision("audit-only", "cross-reference; the form stands in the article named", sense)
            if place and place.article is not article and self.same_word(node.forms[0], place):
                out.alike = place
            else:
                return Decision("audit-only", "cross-reference to another word" if place else "cross-reference; no such word was found", sense)
        elif how == "page":
            return Decision("audit-only", "cross-reference to a page where the word is explained", sense)
        elif how in ("none", "circular"):
            head = self.decisions.get((article.key, 0))
            if number and head and head.status == "installed" and head.gloss and case_form(node):      # ‹athan› pl. dat. under ‹atha›, the hand
                out.gloss, out.alike = head.gloss, Place(article, 0, article.nodes[0].forms[0])
            elif not number:
                out.review.append("no definition printed")
            elif node.entry.labels or node.entry.sanskrit:
                out.review.append("no definition printed")
            else:
                return Decision("audit-only", "no definition printed", sense)
        else:                                                        # f. of, sg. dat. of, poet. for …
            if place and self.printed_there(node, place, article, number):
                return Decision("audit-only", "form of another word; it stands in the article named", sense)
            self.related(article, number, out)
            kind = next((name for sign, name in DERIVED if re.search(sign, how)), "")
            if kind:                                                 # the causal of ‹to be cut› is not ‹to be cut›
                out.gloss = ""
                out.notes.append(f"{kind} of {self.spelled(sense)}")
            self.equated(article, number, out)
            if not place:
                out.review.append(f"{how} ‹{sense.printed}›: no such word was found")
        return out

    def added_to(self, article: Article) -> Place | None:
        """The word in the body of the dictionary that an entry of the ADDENDA enlarges."""
        form = article.nodes[0].forms[0]
        place = self.references.find(Target(form.roman, form.number), article, 0)
        first = place and place.article.page < ADDENDA and not place.number and not place.inflected
        return place if first and place.form.roman == form.roman else None

    def spelled(self, sense: Sense) -> str:
        """The word that a reference names, with its number: ‹kas 2›."""
        named = next(iter(targets(sense.printed)), None)
        return self.called(sense.place, named) if named else clean(sense.place.form.roman)

    @staticmethod
    def called(place: Place | None, target: Target) -> str:
        numbers = re.search(r"\s\d+(?:\s*(?:,|and|or|&)\s*\d+)*$", target.printed)
        return clean((place.form.roman if place else target.roman) + (numbers[0] if numbers else ""))

    def same_word(self, form: Form, place: Place) -> bool:
        """The two are spellings of one word; ‹ȧṭⁱ› is not one of ‹ȧṭⁱ-ȧṭⁱ›, of which it is a part, nor ‹khōri-wôlᵘ› of ‹khōrĕl›."""
        pair = form.roman, place.form.roman
        if any(x.endswith("wôlᵘ") and "w" not in y for x, y in (pair, pair[::-1])):
            return False
        parts = re.split("[ -]", place.form.roman)
        return bool(skeleton(form.roman)) and skeleton(form.roman) == skeleton(place.form.roman) and (len(parts) == 1 or form.roman not in parts)

    @staticmethod
    def printed_with(node: Node, place: Place) -> bool:
        """The word named has this one beside it as another spelling: ‹ombur-būth›, i.q. ‹amar-būth›, or ‹ombur-būth›."""
        return clean(node.forms[0].roman) in {clean(f.roman) for f in place.article.nodes[place.number].forms}

    def printed_there(self, node: Node, place: Place, article: Article, number: int) -> bool:
        """Does the article named already print this very form?"""
        if place.article is article:
            return False
        wanted = {reference_key(f.roman) for f in node.forms if not usable(f)}
        there = {reference_key(f.roman) for other in place.article.nodes for f in other.forms + other.inflections}
        return bool(wanted) and wanted <= there

    def equated(self, article: Article, number: int, out: Decision) -> None:
        """``a potato, i.q. ‹x›``: a link where the two are one word in two spellings, otherwise a note."""
        node, apart = article.nodes[number], not number and article.key in OWN_ORIGIN
        used = {id(x.form) for x in (out.sense and out.sense.place, out.alike, out.parent) if x}
        for said, printed, within in node.meaning.same:
            whole = said == "The same as" or said == "In one sense the same as" and (article.page, article.ordinal) in ONE_WORD
            for target in targets(printed):
                place = self.references.found_in(target, within, article, number)
                if place and (id(place.form) in used or (place.article is article and place.number == number)) or f"the same as {target.roman}" in out.gloss:
                    continue
                if whole and not out.gloss and place:              # caus. of ‹x›, i.q. ‹y›
                    out.gloss = self.references.sense(place.article, place.number).gloss
                if (whole and place and not (out.alike or out.parent or apart) and self.same_class(node, place)
                        and (self.same_word(node.forms[0], place) or self.printed_with(node, place))):
                    out.alike = place
                elif (note := f"{'Same as' if whole else said} {self.called(place, target)}") not in out.notes:
                    out.notes.append(note)

    def same_class(self, node: Node, place: Place) -> bool:
        """An adjective and a noun that are ``the same`` stay two words."""
        mine, other = (CLASSES & set(grammar(x.entry.labels)[0]) for x in (node, place.article.nodes[place.number]))
        return not mine or not other or bool(mine & other)

    def related(self, article: Article, number: int, out: Decision) -> None:
        """``caus. of ‹x›``, ``f. of ‹x›``, ``poet. for ‹x›`` beside or instead of a definition."""
        relation = article.nodes[number].meaning.relation
        if not relation:
            return
        what, target = relation
        tags, kind = relation_tags(what)
        out.tags += tags
        place = out.sense.place if out.sense and out.sense.how not in ("own", "id.") else None
        if place is None:
            _, place, _ = self.references.named(article, number)
        if place is None or (place.article is article and place.number == number):
            return
        words = [re.search(r"[\s-]", clean(form.roman).strip("-")) for form in (article.nodes[number].forms[0], place.form)]
        if number and words[0] and not words[1]:                      # ‹bāgi āmotᵘ›: ‹āmotᵘ› is the participle of ‹yunᵘ›, not the phrase
            return
        if article.key in OWN_ORIGIN and not number:
            label = next(x for x in RELATIONS if what.startswith(x))
            out.notes.append(f"{RELATIONS[label]} of {self.called(place, next(iter(targets(target))))}")
        elif kind == "derived":
            out.parent = place
        else:
            out.alike = place

    # ----------------------------------------------------------------------------- writing rows

    def build(self) -> list[Row]:
        for article in self.articles:
            for number in range(len(article.nodes)):
                self.decisions[article.key, number] = self.decide(article, number)
            self.keep_heads(article)
        for article in self.articles:
            for number in range(len(article.nodes)):
                if self.decisions[article.key, number].status == "installed":
                    self.write(article, number)
        self.settle_links()
        self.drop_empty()
        self.join()
        for row in self.rows:
            if row.variant_of:                                        # it has its base through its main word
                row.parents = ()                                      # the build would take a second link for a rival origin
        return self.rows

    def keep_heads(self, article: Article) -> None:
        """A headword known only from its phrases is installed with them, without a definition."""
        if not article.nodes:
            return
        head = self.decisions[article.key, 0]
        children = [n for n in range(1, len(article.nodes)) if self.decisions[article.key, n].status == "installed"]
        if head.status == "installed" and not head.gloss and not children and head.sense and head.sense.how in ("none", "circular"):
            self.decisions[article.key, 0] = Decision("audit-only", "no definition printed", head.sense)
        elif head.status == "installed" and not (head.gloss or children or head.alike or head.notes):         # incorr. for ‹candan-›, q.v.
            self.decisions[article.key, 0] = Decision("audit-only", "cross-reference; no such word was found", head.sense)
        elif article.key in self.enlarged:
            return
        elif head.status == "audit-only" and children and not usable(article.nodes[0].forms[0] if article.nodes[0].forms else Form("")):
            kept = Decision(sense=head.sense, review=[f"headword of explained phrases ({head.reason})"])
            self.decisions[article.key, 0] = kept

    def write(self, article: Article, number: int) -> None:
        node, choice = article.nodes[number], self.decisions[article.key, number]
        place = f"p. {article.page}, entry {article.ordinal}"
        head = article.nodes[0]
        home = key_of(self.enlarged[article.key].article, self.enlarged[article.key].form) if article.key in self.enlarged else article.key
        notes = list(choice.notes)
        if node.entry.scripts:
            notes.append("Also written " + ", ".join(filter(None, map(clean_native, node.entry.scripts))))
        for text in node.meaning.remarks + node.entry.brackets:
            governs = GOVERNS.search(text)
            if governs:
                cases = re.findall(r"nom|acc|dat|ag|abl|gen|voc|loc|instr|obl", governs[1])
                notes.append("Governs the " + " or ".join(dict.fromkeys(NAMES[c] for c in cases)))
            joined = re.fullmatch(r"connected with ([^,;()]+)", re.sub("[‹›]", "", text))
            if joined:
                notes.append("Connected with " + joined[1])
        impersonal = any(re.search(r"\b[Tt]his verb is (?:also )?(?:used |conjugated )?impersonal", x) for x in node.meaning.remarks + node.entry.brackets)
        doubted = [x for x in node.entry.labels if re.match(r"\?\s?(?:spelling|gend)", x)] + [x for x in node.entry.brackets if DOUBTED.match(x)]
        guessed = [re.sub(r"\s*\{[^}]*\}", "", m[1]) for x in node.entry.brackets for m in [GUESSED.match(x)] if m]
        notes += [f"Perhaps the same as {re.sub('[‹›_]', '', x)}" for x in guessed if "ᵒ" not in x and not any("the same as" in n for n in notes)]
        register = [REGISTER[m[1]] for x in node.entry.brackets for m in [re.match(r"(poet|vill|obs|vulg|obsc)\b", x)] if m]
        pronoun = bool(number and head.forms and {"pron", "demonstrative"} & set(grammar(head.entry.labels)[0]))
        main: Row | None = None
        gloss = in_full(choice.gloss)
        written: dict[tuple[str, tuple[str, ...]], str] = {}
        for form in node.forms:
            why = usable(form)
            if why:
                self.refused[article.key, form.tag] = why
                continue
            tags, left = grammar(form_labels(form, node))
            self.unknown.update(left)
            origin, loan = etymology(node, form)
            tags += choice.tags + register + (["impersonal"] if impersonal else []) + loan
            if not (CLASSES - {"noun"}) & set(tags):
                verbal = ["verb"] if conjugated(node) else infinitive(clean(form.roman), gloss, self.verbs)
                tags = verbal + [t for t in tags if t not in ("noun", "m", "f", "mf", "pl")] if verbal else tags
            if any("spelling" in x or DOUBTED.match(x) for x in doubted):
                tags.append("uncertain")
            if number and not {"participle", "pp"} & set(tags):
                if " " in form.roman:
                    tags.append("multiword-expression")
                elif "-" in form.roman.strip("-"):
                    tags.append("compound")
            if any(x in REGISTER for x in [y.strip(". ") for y in form.labels]) or any(re.match(r"m\.\s?c", y) for y in form.labels):
                tags += [REGISTER.get(y.strip(". "), "poetic") for y in form.labels if y.strip(". ") in REGISTER or re.match(r"m\.\s?c", y)]
            text = clean(form.roman)
            if "noun" in tags and pronoun and (CASES & set(tags) or not re.search(r"[\s-]", text)):      # m. and f. of a pronoun make no noun
                tags = ["pron" if t == "noun" else t for t in tags]
            elif "noun" in tags and main and "noun" not in main.tags:
                tags.remove("noun")
            if {"suffix", "prefix"} & set(tags):
                tags = [t for t in tags if t != "noun"]
            tags = list(dict.fromkeys(filter(None, tags)))
            if main is None:
                parents = [home] if number and head.forms and key_of(article, form) not in OWN_ORIGIN else []
                main = Row(key_of(article, form), text, gloss, clean_native(form.native), ". ".join(notes), origin,
                           parents=tuple(parents), tags=tuple(tags), place=place)
                self.add(main)
                written[text, ()] = main.key
            elif (text, ()) in written:
                self.refused[article.key, form.tag] = "printed twice"
            else:
                row = Row(key_of(article, form), text, gloss, clean_native(form.native), "", origin, main.key,
                          main.parents, tuple(dict.fromkeys(tags + ["alternate"])), place)
                self.add(row)
                written[text, ()] = row.key
        if main is None:
            return
        perfect = {"perfect"} & set(main.tags) if "participle" in main.tags else set()         # so is the feminine ‹trupurᵘ̈-müʦᵘ̈›
        words, origin = [t for t in main.tags if t in CLASSES | perfect], main.etymology
        for form in node.inflections:
            why = usable(form)
            text = clean(form.roman)
            tags, left = grammar(form.labels)
            self.unknown.update(left)
            if not why and not tags:
                why = "no grammatical label belongs to it"
            if not why and any(t == text for t, _ in written if not _):
                why = "the same as the headword"
            if not why and (text, tuple(sorted(tags))) in written:
                why = "printed twice"
            if why:
                self.refused[article.key, form.tag] = why
                continue
            own = [t for t in tags if t in CLASSES]
            noun = "subst." in form.labels and "adj" in words          # adj. (as subst., f. ‹waṭaladiñ›)
            tags = ([w for w in words if not (noun and w == "adj" or own and set(own) - {"noun"})] if "pp" not in tags and "participle" not in tags else
                    [w for w in words if w == "verb"]) + tags
            if "noun" in tags and "noun" not in words and not noun and (words or "f" in tags):      # nor is the feminine of a word without a label
                tags.remove("noun")
            if not {"m", "f", "mf"} & set(tags) and "noun" in tags:
                tags += [t for t in main.tags if t in ("m", "f", "mf")]
            tags += [t for t in main.tags if t in ("compound", "multiword-expression", "uncertain") or t.startswith("loan")]
            order = re.match(r"([23])\.?\s?p\.", form.labels[-1]) or re.match(r"([23])\.?\s?p\.", form.labels[0])
            past = re.match(r"([234]) past\.", form.labels[0])
            row = Row(key_of(article, form), text, gloss, clean_native(form.native),
                      PARTICIPLE[order[1]] if order else PAST[past[1]] if past else "", origin,
                      main.key, (), tuple(dict.fromkeys(tags + ["alternate"])), place)
            self.add(row)
            written[text, tuple(sorted(grammar(form.labels)[0]))] = row.key

    def add(self, row: Row) -> None:
        assert row.key not in self.by_key, f"{row.key} would stand for two forms"
        self.by_key[row.key] = row
        self.rows.append(row)

    # ------------------------------------------------------------------------ links between rows

    def settle_links(self) -> None:
        """Point spellings and derived words at rows that exist, and never round in a ring."""
        for (key, number), choice in self.decisions.items():
            if choice.status != "installed" or not (choice.alike or choice.parent):
                continue
            article = self.references.articles[self.references.order[key]]
            row = next((self.by_key[k] for k in (key_of(article, f) for f in article.nodes[number].forms) if k in self.by_key), None)
            for place, derived in ((choice.alike, False), (choice.parent, True)):
                if row is None or place is None:
                    continue
                target = self.target(place)
                if not target or target == row.key or self.leads_to(target, row.key):
                    choice.review.append("the word it belongs to has no row of its own")
                    continue
                if derived:
                    row.parents = tuple(dict.fromkeys(row.parents + (target,)))
                else:
                    row.variant_of = target
                    row.parents = tuple(k for k in row.parents if k != target)      # ‹boḍuy› is ‹boḍᵘ› with a particle, not derived from it as well
                    if "alternate" not in row.tags:
                        row.tags += ("alternate",)

    def drop_empty(self) -> None:
        """Cross-references that lead only to one another, ``‹önta› see ‹ö̃ta›`` and ``‹ö̃ta› i.q. ‹önta›``, stay in the audit."""
        family: dict[str, str] = {}

        def first(key: str) -> str:
            while family.setdefault(key, key) != key:
                key = family[key]
            return key

        for row in self.rows:
            for other in filter(None, (row.variant_of, *row.parents)):
                family[first(row.key)] = first(other)
        telling = {first(row.key) for row in self.rows if row.gloss or row.notes}
        empty = {row.key for row in self.rows if first(row.key) not in telling}
        self.rows = [row for row in self.rows if row.key not in empty]
        self.by_key = {key: row for key, row in self.by_key.items() if key not in empty}
        for article in self.articles:
            for number, node in enumerate(article.nodes):
                if empty & {key_of(article, form) for form in node.forms} and self.decisions[article.key, number].status == "installed":
                    self.decisions[article.key, number] = Decision("audit-only", "cross-reference; no such word was found", self.decisions[article.key, number].sense)

    def join(self) -> None:
        """One row for a word that two articles print alike."""
        pointers = {key_of(article, form) for article in self.articles for node in article.nodes[1:] if ELSEWHERE in node.entry.flags for form in node.forms}
        self.joined = join_twins(self.rows, self.by_key, pointers & set(self.by_key))
        lost = {key for key in pointers & set(self.by_key) if not self.by_key[key].gloss}
        self.rows = [row for row in self.rows if row.key not in lost]
        self.by_key = {row.key: row for row in self.rows}
        assert not lost & {key for row in self.rows for key in (row.variant_of, *row.parents)}
        for article in self.articles:
            for number, node in enumerate(article.nodes):
                keys, choice = {key_of(article, form) for form in node.forms}, self.decisions[article.key, number]
                if choice.status == "installed" and keys & set(self.joined) and not keys & set(self.by_key):
                    choice.status, choice.reason = "joined", "the same word stands in another article"
                elif choice.status == "installed" and keys & lost:
                    choice.status, choice.reason = "audit-only", "cross-reference to a page where the word is explained"

    def row_of(self, article: Article, form: Form) -> str:
        """The key of the row that stands for a printed form, if there is one."""
        key = key_of(article, form)
        return self.joined.get(key, key if key in self.by_key else "")

    def target(self, place: Place) -> str:
        key = key_of(place.article, place.form)
        if key in self.by_key:
            return key
        for form in place.article.nodes[place.number].forms:
            if key_of(place.article, form) in self.by_key:
                return key_of(place.article, form)
        return ""

    def leads_to(self, start: str, goal: str) -> bool:
        seen, waiting = set(), [start]
        while waiting:
            key = waiting.pop()
            if key == goal:
                return True
            if key in seen:
                continue
            seen.add(key)
            row = self.by_key[key]
            waiting += [k for k in (row.variant_of, *row.parents) if k]
        return False


NAMES = {"nom": "nominative", "acc": "accusative", "dat": "dative", "ag": "agent case", "abl": "ablative", "gen": "genitive",
         "voc": "vocative", "loc": "locative", "instr": "instrumental", "obl": "oblique"}
