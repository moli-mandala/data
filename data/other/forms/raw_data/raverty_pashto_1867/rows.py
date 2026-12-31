"""From what the reader finds in a paragraph to rows, usage texts and one audit line.

A paragraph gives one row for the headword, one for every other spelling or synonym printed beside
it, one for every derived word that has a meaning, and one for every plural, feminine or verb form
that ``inflection.regular`` does not predict.  Phrases, and derived words that are written and
romanised in two words, go to the usage text of the headword.
"""

from __future__ import annotations

import csv
import difflib
import itertools
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import entries as N
import extract
import inflection as I
import model as M
import parse as P
import transcribe as T

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- how alike two words are

_FOLD = str.maketrans({"ā": "a", "ī": "i", "ū": "u", "o": "u", "e": "i", "ə": "a", "ʿ": None, "ṭ": "t", "ḍ": "d",
                       "ṛ": "r", "ṇ": "n", "q": "k", "ẓ": "g", "ź": "z", "ʣ": "z", "ʦ": "s", "ś": "s", "c": "s",
                       "ɣ": "g", " ": None, "-": None, "’": None})


def fold(said: str) -> str:
    """The word without length and doubling; the sounds in which the dialects differ are one."""
    return re.sub(r"(.)\1+", r"\1", said.replace("x́", "ṣ").translate(_FOLD))


def consonants(said: str) -> str:
    return "".join(c for c in fold(said) if c not in "aiu")


# sounds that the spellings of one word exchange: caj/cac, xīk/xīg, aopcī/aobcī, ślom/ślonb
_NEAR = str.maketrans({"b": "p", "v": "p", "f": "p", "m": "n", "j": "s", "z": "s", "g": "k", "x": "k", "d": "t",
                       "ṣ": "s"})


def alike(a: str, b: str) -> float:
    """1 = the same consonants; below ``ALIKE`` two spellings are taken as two words."""
    x, y = consonants(a), consonants(b)
    if x == y:
        return 1.0
    x, y, p, q = (re.sub(r"(.)\1+", r"\1", t.translate(_NEAR)) for t in (x, y, fold(a), fold(b)))
    if sorted(x) == sorted(y):                                # qufl/qulf, rīna/nīra
        return 0.95
    return 0.5 * difflib.SequenceMatcher(None, p, q).ratio() + 0.5 * difflib.SequenceMatcher(None, x, y).ratio()


ALIKE = 0.72
# words made from one base with different endings: other words with the same meaning
_ABSTRACT = re.compile(r"[ -]?(tob|tīā|tyā|vālay|vāle|valī|vulī|galvī|galī|iyat)$")
_FORMATIONS = ((re.compile(r"edal$"), "edal"), (re.compile(r"[ao]vul$"), "avul"),
               (re.compile(r"ana$"), "ana"), (re.compile(r"[^n]ah?$"), "a"))
_SUFFIX = {"galī": "galvī", "vāle": "vālay", "vulī": "valī"}


def formation(said: str) -> str:
    if m := _ABSTRACT.search(said):
        return _SUFFIX.get(m[1], m[1])
    return next((name for pattern, name in _FORMATIONS if pattern.search(said)), "")


def same_word(a: str, b: str) -> bool:
    x, y = formation(a), formation(b)
    if x != y and (_ABSTRACT.search(a) or _ABSTRACT.search(b) or {x, y} in ({"edal", "avul"}, {"ana", "a"})):
        return False
    return alike(a, b) >= ALIKE


_ENDING = re.compile(r"(?<=[^ ])(?:edal|avul|āvul|ūlay|vālay|valī|galvī|tob|tīā|tyā|gay|kay|ana|ah|a|ay|ī|aī|e|i|al|ul)$")


def stem(said: str) -> str:
    """The consonants of a word without its ending."""
    return consonants(_ENDING.sub("", said)) or consonants(said)


def made_of(word: str, base: str) -> bool:
    """Whether a word printed under ``base`` contains it: they share two consonants of their stems."""
    short = [re.sub(r"(?<=[^aāiīuūoeə ])v(?=[aāə])", "", x) for x in (word, base)]    # sor, svaredal
    for x, y in ((word, base), short):
        a = stem(y)
        if not a:
            return fold(x).startswith(fold(y)[:2])
        for b in (stem(x), consonants(x)):
            size = difflib.SequenceMatcher(None, a, b).find_longest_match(0, len(a), 0, len(b)).size
            if size >= min(2, len(a)):
                return True
    return False


# ---------------------------------------------------------------- rows


@dataclass
class Row:
    key: str
    native: str
    roman: str
    gloss: str = ""
    tags: list[str] = field(default_factory=list)
    lects: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    etymology: list[str] = field(default_factory=list)
    variant_of: str = ""
    parents: list[str] = field(default_factory=list)
    see: list[str] = field(default_factory=list)            # Pashto spellings that it refers to
    entry: str = ""                                          # 100:5
    near: "Row | None" = None                                # the neighbouring entry that it refers to
    beside: str = ""                                         # the row whose meaning it has
    origin: N.Origin | None = None
    read: str = ""                                           # instead of a missing or misprinted romanisation

    def __post_init__(self) -> None:
        if self.roman.startswith("*"):                        # supplied by hand: the book prints none
            self.roman, self.read = "", self.roman[1:]

    @property
    def said(self) -> str:
        return T.house(self.native, self.read or self.roman)

    @property
    def form(self) -> str:
        """As printed, with a blank for the hyphen between two words; the Pashto word if it has no romanisation."""
        return T.spaced(self.native, self.roman) or self.native

    @property
    def phonemic(self) -> str:
        """The reading, unless the romanisation alone says the same."""
        return T.reading(self.native, self.read)[0] if self.read else T.phonemic(self.native, self.form)


@dataclass
class Audit:
    entry: str
    keys: list[str] = field(default_factory=list)
    usages: int = 0
    regular: list[str] = field(default_factory=list)
    left: list[str] = field(default_factory=list)
    remark: str = ""


FORM_TAGS = {"pl": ["pl"], "sg": ["sg"], "fem": ["f"], "masc": ["m"], "pres": ["pres"], "past": ["pret"],
             "imp": ["impv"], "pp": ["participle", "pp"], "vn": ["noun"], "act": ["participle"], "fut": ["fut"],
             "prespart": ["participle", "pres"], "inf": ["inf"], "aor": ["aor"]}
ORDINAL = {"1": "1st", "2": "2nd", "3": "3rd"}
LECT = {"W": "Western", "E": "Eastern"}


def head_tags(head: P.Head) -> list[str]:
    return M.merge(*(M.label_tags(label) for label in head.labels),
                   [M.CLASS_TAG.format(n) for n in head.classes])


def _own_grammar(tags: list[str]) -> list[str]:
    """Without the participle in ``A «غالب», adj. (act. part. of «غلب»)``: that is Arabic grammar."""
    return [t for t in tags if t not in ("participle", "pp", "pres")]


def class_note(tags: str, lect: str, of_word: list[str]) -> str:
    """``Also masculine, 5th declension (Western).``"""
    names = {"m": "masculine", "f": "feminine", "adj": "adjective", "adv": "adverb", "interj": "interjection",
             "mf": "masculine and feminine"}
    new = [t for t in tags.split() if t not in of_word]
    words = [names[t] for t in new if t in names]
    words += [f"{ORDINAL.get(t[-1], t[-1] + 'th')} declension" for t in new if t.startswith("Pashto-noun-class-")]
    if not words:
        return ""
    return "Also " + ", ".join(words) + (f" ({LECT[lect]})" if lect in LECT else "") + "."


# English cardinal numbers: compounds like "atah las", Eighteen, are words
_UNIT = "one|two|three|four|five|six|seven|eight|nine"
_NUMBER = re.compile(
    r"(?:ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen"
    rf"|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:-(?:{_UNIT}))?)(?:, etc\.?)?", re.I)


# meanings that only point to the word before or to another entry
_POINTER = re.compile(r"(?:which see|(?:the )?fem(?:inine|\.) of the (?:above|preceding))\.?", re.I)


# "See preceding.", "Same as the above": the entry printed before or after this one
_NEXT_DOOR = re.compile(r"\b(?P<what>See|Same as|[Oo]f|from)(?: the)? (?P<which>preceding|above|following)(?: words?| infinitives?)?"
                        r"(?=[.,]|$| and\b)")


_ABOVE = re.compile(r"\bthe above(?: (tribe|clan|sect))?(?=$|[;,.])")


def named(gloss: str, main: "Row | None") -> str:
    """``a female of the above`` under the name of a tribe: ``a female of the Abāzī tribe``."""
    m = _ABOVE.search(gloss)
    if not m or main is None or not re.search(r"\bnames? (?:of|given|also|by)\b", main.gloss):
        return gloss
    kind = m[1] or next((x for x in ("tribe", "clan", "sect") if re.search(rf"\b{x}s?\b", main.gloss)), "")
    name = main.said[:1].upper() + main.said[1:]
    return f"{gloss[:m.start()]}the {name} {kind}".rstrip() + gloss[m.end():]


def loose(native: str) -> str:
    """The Pashto spelling without vowel signs and with one letter for the kinds of ye and he."""
    text = re.sub(r"[\u064b-\u0652\u0670]", "", native)
    return text.translate(str.maketrans({"ي": "ی", "ى": "ی", "ې": "ی", "ۍ": "ی", "ئ": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه"}))


_SAID_IN = re.compile(r" \((Western|Eastern)\)$")


def place_key(place: str) -> str:
    """``100:5:sub:1`` → ``raverty1867:p100:e5:sub:1``."""
    return "{}:p{}:e{}{}".format(M.SOURCE_ID, *re.match(r"(\d+):(\d+)(.*)", place).groups())


@dataclass
class Article:
    """What has been made of one paragraph so far."""

    page: int
    number: int
    parsed: P.Parsed
    audit: Audit
    first: int                                                # the number of rows before it
    main: Row | None = None                                  # the headword
    noted: bool = False                                      # its notes are written by hand
    spoken: list[N.Spelling] = field(default_factory=list)   # the first spelling of every unit
    before: str = ""                                          # the meaning of the unit before
    row: Row | None = None                                    # its row, if it has one
    lines: list[str] = field(default_factory=list)
    words: int = 0
    later: list[tuple] = field(default_factory=list)         # printed forms of a word that comes later

    @property
    def key(self) -> str:
        return f"{M.SOURCE_ID}:p{self.page}:e{self.number}"


class Builder:
    """Goes through the paragraphs in order; ``build`` returns rows, usage lines and audit."""

    def __init__(self) -> None:
        self.decisions: dict[tuple[int, int, str], dict[str, str]] = defaultdict(dict)
        for r in _read("editorial.csv"):
            self.decisions[int(r["Page"]), int(r["Number"]), r["Unit"]][r["What"]] = T.nfc(r["Value"])
        self.used: set = set()
        texts = {(page, number): text for page, number, _, text in extract.load()}
        self.joined: dict[tuple[int, int], str] = {}          # paragraphs that go on with another one
        for (page, number, unit), found in self.decisions.items():
            if "join" in found:
                self.joined[page, number] = found["join"]
                self.used.add((page, number, unit, "join"))
        for place in sorted(self.joined):
            texts[tuple(map(int, self.joined[place].split(":")))] += " " + texts[place]
        self.parsed: dict[tuple[int, int], P.Parsed] = {
            place: P.parse(*P.mark(text)) for place, text in texts.items()}
        self.lexicon, self.arabic = M.Lexicon(), M.Lexicon()  # all headwords, those that are marked A
        for parsed in self.parsed.values():
            for head in parsed.units[0].heads:
                for s in N.spellings(head.alts):
                    for spelling in (s.native, *s.also):
                        self.lexicon.add(spelling, s.roman)
                        if "A" in parsed.origin.split():
                            self.arabic.add(spelling, s.roman)
        self.names = M.Names((u.gloss for parsed in self.parsed.values() for u in parsed.units),
                             (parsed.text for parsed in self.parsed.values()))
        self.reader = N.Reader(self.names, self.lexicon)
        self.forms = {(int(r["Page"]), int(r["Number"]), int(r["Unit"]), T.nfc(r["Form"])): r
                      for r in _read("forms.csv")}
        self.rows: list[Row] = []
        self.usages: dict[str, list[str]] = {}
        self.audit: list[Audit] = []
        self.resolved: list[tuple[Row, Row]] = []

    def decided(self, art: Article, unit, what: str) -> str | None:
        """A decision made by hand in ``editorial.csv``."""
        value = self.decisions.get((art.page, art.number, str(unit)), {}).get(what)
        if value is not None:
            self.used.add((art.page, art.number, str(unit), what))
        return value

    def build(self):
        for (page, number), parsed in self.parsed.items():
            self.article(Article(page, number, parsed, Audit(f"{page}:{number}"), len(self.rows)))
        self.name_neighbours()
        self.resolve()
        self.forms_of()
        self.corruptions()
        self.straighten()
        return self.rows, self.usages, self.audit

    # ------------------------------------------------------------ a paragraph

    def article(self, art: Article) -> None:
        self.audit.append(art.audit)
        if (art.page, art.number) in self.joined:
            art.audit.remark = f"goes on from {self.joined[art.page, art.number]}"
            return
        skipped = self.decided(art, "", "skip")
        if skipped is not None:
            art.audit.remark = skipped
            return
        for index, unit in enumerate(art.parsed.units):
            self.unit(art, index, unit)
        self.senses(art)
        for word, *form in art.later:                         # "0" is the headword
            place = art.key if word == "0" else f"{art.key}:{word}"
            self.form(art, next(r for r in self.rows[art.first:] if r.key == place), *form)
        corrected = [self.decided(art, f"line:{n}", "text") for n in range(1, len(art.lines) + 1)]
        art.lines = [line if new is None else new for line, new in zip(art.lines, corrected)]
        if (added := self.decided(art, "", "usage")) is not None:
            art.lines += added.split(" || ")
        art.lines = [line for line in art.lines if line]
        if art.main and art.lines:
            self.usages[art.main.key] = art.lines
            art.audit.usages = len(art.lines)

    def heads(self, art: Article, index: int, unit: P.Unit, verb: bool) -> list[tuple[P.Head, N.Spelling]]:
        """The spellings of the unit, written in full, each with the head it belongs to."""
        found = [(head, s) for head in unit.heads for s in N.spellings(head.alts, head.lects or _front(unit))]
        if (dropped := self.decided(art, index, "drop")) is not None:
            found = [(head, s) for head, s in found if s.said not in dropped.split("; ")]
        for _, s in found:
            if spelt := self.decided(art, index, f"spell {s.said or s.native}"):
                s.native, s.roman = (T.nfc(x.strip()) for x in spelt.split("/"))
        N.complete([s for _, s in found], verb)
        last = art.spoken[-1] if art.spoken else None
        for _, s in found:                                    # "ئِي a’ī", s.f.: the feminine of the word before
            if s.roman == "a’ī" and last and (ending := re.search(r"(aey|ī)$", last.roman)):
                s.native = re.sub(r"ي[\u064b-\u0652]?$", "", last.native) + s.native
                s.roman = last.roman[:ending.start()] + s.roman
        for added in (self.decided(art, index, "also") or "").split("; "):
            if added:
                native, roman, *lect = (x.strip() for x in added.split("/"))
                found.append((unit.heads[0], N.Spelling(native, roman, lect)))
        spoken = [(head, s) for head, s in found if s.roman]
        for _, s in found:                                    # a spelling without a reading
            if not s.roman and spoken:
                spoken[0][1].also.append(s.native)
        return spoken

    def unit(self, art: Article, index: int, unit: P.Unit) -> None:
        """The rows or usage lines of a headword or a derived word."""
        text, words = art.parsed.text, art.parsed.words
        of_word = M.merge(*(head_tags(head) for head in unit.heads[:1]))
        spoken = self.heads(art, index, unit, "verb" in of_word)
        if not spoken:
            art.audit.left.append(P.show(text[unit.start:unit.end], words))
            return
        first = spoken[0][1]
        reading = self.reader.read(unit, text, words, of_word, 0 < index == len(art.parsed.units) - 1)
        margin = [N.MARGIN.get(code, code) for code in art.parsed.origin.split()]
        # an Arabic root is not read as the Pashto word that is spelled like it (رود rod, a river)
        lexicon = self.arabic if "A" in margin else self.lexicon
        origin = N.read_origin([note for head in unit.heads for note in head.notes] + reading.origin, words, lexicon)
        etymology, loans = origin.etymology, N.loan_tags(origin.codes)
        if index == 0 and margin:
            etymology = ([N.URDU] if "HI" in margin else []) + etymology
            loans = N.loan_tags(margin)
        meant = [t for t in reading.meaning.tags if t not in ("m", "f") or "noun" not in of_word]
        more = M.merge(meant, origin.tags, *(t.split() for t, _ in reading.classes))
        if loans:
            of_word, more = _own_grammar(of_word), _own_grammar(more)
        closing = N.read_origin(reading.closing, words, lexicon)
        if index == 0:
            etymology, loans = etymology + closing.etymology, loans or N.loan_tags(closing.codes)
        else:
            self.of_headword(art, closing)
        if (named_by_hand := self.decided(art, index, "loan")) is not None:
            loans = N.loans(named_by_hand.split())
        if (tags := self.decided(art, index, "tags")) is not None:
            of_word, more = tags.split(), []
            loans = [t for t in of_word if t.startswith("loan")] or (loans if index == 0 and margin else [])
        notes = reading.notes + [n for t, lect in reading.classes if (n := class_note(t, lect, of_word))]
        see = [M.native(words[int(n)][0])
               for x in [*unit.see, *(note for head in unit.heads for note in head.notes), *reading.origin]
               for n in M.WORD.findall(x) if words[int(n)][0]]
        if 0 < index == len(art.parsed.units) - 1 and art.main:   # "See X" at the end is said of the whole article
            closing = [n for n in notes if n.startswith("See ")]
            art.main.notes += [n for n in closing if n not in art.main.notes and not art.noted]
            art.main.see += see if closing else []
            notes = [n for n in notes if n not in closing]

        if (written := self.decided(art, index, "notes")) is not None:
            notes = [x for x in written.split(" | ") if x]
            art.noted |= index == 0
        if (written := self.decided(art, index, "etymology")) is not None:
            etymology = [x for x in written.split(" | ") if x]
        etymology = list(dict.fromkeys(etymology))
        gloss = self.decided(art, index, "gloss")
        if "form" in self.decisions.get((art.page, art.number, str(index)), {}):
            gloss = ""                                        # it gets the meaning of the word that it is a form of
        if gloss is None:
            gloss = "" if _POINTER.fullmatch(reading.meaning.text) else named(reading.meaning.text, art.main)
        # "…, a mean cowardly fellow (E.)": said of the word, unless another sense has another label
        if (m := _SAID_IN.search(gloss)) and ";" not in gloss and gloss.count("ern)") == 1:
            gloss = gloss[:m.start()]
            first.lects = first.lects or [m[1][0]]
        if lect := self.decided(art, index, "lect"):
            first.lects = [lect]
        kind = self.decided(art, index, "kind")
        base = None
        if index and not gloss and kind in (None, "by-form"):
            kind, base = self.wordless(art, unit, first, M.merge(of_word, more), kind == "by-form")
            gloss = base.gloss if base else art.before if kind == "row" else ""
        if kind in ("skip", "feminine"):
            (art.audit.regular if kind == "feminine" else art.audit.left).append(
                " or ".join(s.said for _, s in spoken))
            self.of_headword(art, origin)
            art.spoken.append(first)
            return

        phrases = [] if index == 0 or kind == "word" else \
            [(head, s) for head, s in spoken if kind == "usage" or " " in s.roman and not _ABSTRACT.search(s.said)]
        single = [x for x in spoken if x not in phrases]
        if phrases and (gloss or notes):
            art.lines.append(usage_line([s for _, s in phrases], M.merge(of_word, more), gloss, [] if single else notes))
        if not single:
            self.of_headword(art, origin)
        art.row = None
        if single:
            row = self.row(art, index, single[0][1], gloss, M.merge(of_word, more, loans), notes, etymology)
            row.see, row.origin = see, origin
            if base:
                self.tie(row, base, self.decided(art, index, f"like {row.said}"))
                if row.variant_of and self.decided(art, index, "etymology") is None:
                    self.of_headword(art, origin)             # said of the word, not of this form of it
                    row.etymology, row.tags = [], [t for t in row.tags if not t.startswith("loan")]
            made, counts = [row], Counter()
            for head, s in single[1:]:
                labels = head_tags(head) if head.labels else of_word
                self.beside(art, index, made, counts, s, M.merge(_own_grammar(labels) if loans else labels, more), loans)
            self.written(art, index, made, counts, reading, M.merge(of_word, more), loans)
            art.audit.keys += [r.key for r in made]
            self.rows += made[1:]
            self.inflected(art, index, unit, reading, row)
            art.row = row
        art.spoken.append(first)
        art.before = gloss or art.before
        self.phrases(art, reading, index == len(art.parsed.units) - 1)
        art.audit.left += [P.show(x, words) for x in reading.left]

    def of_headword(self, art: Article, origin: N.Origin) -> None:
        """An origin remark behind a phrase or a regular form is said of the headword.

        ``«غنم رنګه / g̠ẖanam ranga’h», ({P} «گندم»)`` ends the article on *g̠ẖanam*, wheat.
        """
        if art.main and origin.etymology and self.decided(art, 0, "etymology") is None:
            art.main.etymology += [text for text in origin.etymology if text not in art.main.etymology]
            if not art.parsed.origin and self.decided(art, 0, "loan") is None and self.decided(art, 0, "tags") is None:
                art.main.tags = M.merge(art.main.tags, N.loan_tags(origin.codes))

    def row(self, art: Article, index: int, s: N.Spelling, gloss, tags, notes, etymology) -> Row:
        row = Row(art.key if index == 0 else f"{art.key}:sub:{index}", s.native, s.roman, gloss, tags, s.lects,
                  list(notes), list(etymology), entry=f"{art.page}:{art.number}")
        row.read = self.decided(art, index, "reading") or row.read
        if s.also:
            row.notes.append("Also spelled " + ", ".join(s.also) + ".")
        self.rows.append(row)
        if index == 0:
            art.main = row
            row.parents = [place_key(place) for place in (self.decided(art, 0, "parent") or "").split()]
        elif art.main:
            row.parents = self.bases(art, index, row)
        return row

    def senses(self, art: Article) -> None:
        """Another word under the same headword: ``A «سم / samm» Venom. 2. «sam», A description of arrow``."""
        for n in itertools.count(1):
            unit = f"sense:{n}"
            if (word := self.decided(art, unit, "word")) is None:
                return
            native, roman, *lect = (x.strip() for x in word.split("/"))
            told = {what: self.decided(art, unit, what) or "" for what in ("gloss", "tags", "notes", "etymology")}
            row = Row(f"{art.key}:{unit}", native, roman, told["gloss"], told["tags"].split(), lect,
                      [x for x in told["notes"].split(" | ") if x], [x for x in told["etymology"].split(" | ") if x],
                      entry=f"{art.page}:{art.number}")
            made = [row]
            for added in (self.decided(art, unit, "also") or "").split("; "):
                if added:
                    native, roman, *lect = (x.strip() for x in added.split("/"))
                    self.beside(art, unit, made, Counter(), N.Spelling(native, roman, lect), row.tags, [])
            self.rows += made
            art.audit.keys += [r.key for r in made]

    # ------------------------------------------------------------ derived words without a meaning

    def wordless(self, art: Article, unit: P.Unit, s: N.Spelling, tags: list[str],
                 by_form: bool) -> tuple[str, Row | None]:
        """What a derived word without a meaning is, and the row whose meaning it has.

        The feminine that every adjective has needs no row, but *tandar*, s.m. Thunder. *Also tandara’h*,
        s.f., is another form of a word that has no feminine; *Also written ṯṯuḵẖaey* has the meaning of
        the headword, *or halāk-tob* that of the word before it.
        """
        romans = [x.roman for x in art.spoken]
        romans += [r.roman for r in self.rows[art.first:] if r is not art.main]
        if "f" in tags and "verb" not in tags and I.regular("fem", I.lemmas(romans), s.roman, romans):
            before = art.row.tags if art.row else ()
            if by_form or unit.joined and "noun" in before and "Pashto-noun-class-5" not in before:
                return "row", art.row
            return "feminine", None
        near = [r for r in (art.row, art.main) if r is not None]
        if not near:
            return "row", None
        best = max(near, key=lambda r: (same_word(r.said, s.said), alike(r.said, s.said)))
        if unit.joined and not same_word(best.said, s.said):
            best = art.row
        return "row", best

    def tie(self, row: Row, base: Row, like: str | None = None) -> None:
        """Connects a word that has the meaning of ``base``."""
        row.beside = base.key
        if like == "variant" or like is None and same_word(row.said, base.said):
            row.variant_of, row.parents = base.key, []
        elif "f" in row.tags and "m" in base.tags and row.key != base.key and formation(row.said) == "a":
            row.variant_of, row.parents = base.key, []
            row.notes.insert(0, f"feminine of <i>{base.said}</i>")
        else:
            row.parents = list(base.parents)
            row.notes.append(f"Given beside {base.said} with the same meaning.")

    # ------------------------------------------------------------ other spellings and synonyms

    def written(self, art: Article, index: int, made, counts, reading: N.Reading, tags, loans) -> None:
        """Rows for "Also written …"; its plurals are predictable like all others."""
        for alt in reading.also:
            if not alt.roman or not alt.native or " " in alt.native and " " not in made[0].native:
                continue
            s = N.Spelling(M.native(alt.native), alt.roman, [alt.lect] if alt.lect else [])
            if spelt := self.decided(art, index, f"spell {s.said}"):
                s.native, s.roman = (T.nfc(x.strip()) for x in spelt.split("/"))
            romans = [r.roman for r in made]
            if any(s.said == r.said for r in made):
                continue
            if s.said.endswith(("ūnah", "ān")) and I.regular("pl", I.lemmas(romans), s.roman, romans):
                art.audit.regular.append(f"Pl. {s.said}")
                continue
            self.beside(art, index, made, counts, s, tags, loans)

    def beside(self, art: Article, unit, made: list[Row], counts: Counter, s: N.Spelling, tags, loans) -> None:
        """A spelling or a synonym printed beside the first row of ``made``."""
        row = made[0]
        if any((s.native, s.said) == (r.native, r.said) for r in made):
            return
        near = max((r for r in made if not r.variant_of or r is row),
                   key=lambda r: (r.native == s.native, alike(r.said, s.said)))
        like = self.decided(art, unit, f"like {s.said}")
        same = like == "variant" if like else near.native == s.native or same_word(near.said, s.said)
        kind = "variant" if same else "synonym"
        counts[kind] += 1
        new = Row(f"{row.key}:{kind}:{counts[kind]}", s.native, s.roman, row.gloss,
                  M.merge(tags, loans if same else ()), s.lects, entry=row.entry)
        if s.also:
            new.notes.append("Also spelled " + ", ".join(s.also) + ".")
        if (labels := self.decided(art, unit, f"tags {s.said}")) is not None:
            new.tags = labels.split()
        if (lect := self.decided(art, unit, f"lect {s.said}")) is not None:
            new.lects = lect.split()
        if (written := self.decided(art, unit, f"notes {s.said}")) is not None:
            new.notes += [x for x in written.split(" | ") if x]
        own = self.decided(art, unit, f"gloss {s.said}")
        if own is None:
            new.beside = row.key
        else:
            new.gloss = own
        if same:
            new.variant_of = near.key
        else:
            new.parents = [x for x in row.parents if x != art.main.key or made_of(new.said, art.main.said)]
            if own is None:
                new.notes.append(f"Given beside {row.said} with the same meaning.")
        made.append(new)

    # ------------------------------------------------------------ references

    def name_neighbours(self) -> None:
        """"Same as preceding", "dimin. of the above": the entry that is meant is named."""
        mains = [r for r in self.rows if r.key.count(":") == 2]
        place, by_key = {r.key: i for i, r in enumerate(mains)}, {r.key: r for r in self.rows}
        for row in self.rows:
            for texts in (row.notes, row.etymology):
                for i, text in enumerate(texts):
                    m = _NEXT_DOOR.search(text)
                    if not m or not (texts is row.etymology or m["what"][0] == "S"):
                        continue
                    at = place.get(":".join(row.key.split(":")[:3]))
                    if at is None or row.key not in place and m["which"] == "following":
                        continue
                    step = 1 if m["which"] == "following" else -1
                    if row.key in place:
                        meant = mains[at + step] if 0 <= at + step < len(mains) else None
                    else:                                    # inside an article, "the above" is its headword
                        before = row.key.split(":sub:")
                        meant = by_key.get(f"{before[0]}:sub:{int(before[1].split(':')[0]) - 1}") \
                            if m["what"] == "Same as" and len(before) == 2 else None
                        meant = meant or mains[at]
                    if meant is None:
                        continue
                    texts[i] = f"{text[:m.start()]}{m['what']} {meant.said}{text[m.end():]}"
                    row.near = meant
                    if texts is row.etymology and row.key in place and not row.parents:
                        row.parents = [meant.key]

    def resolve(self) -> None:
        """An entry that only says "See X" or "Same as preceding" takes the meaning of X."""
        by_key = {r.key: r for r in self.rows}
        places: dict[str, list[Row]] = defaultdict(list)
        for row in self.rows:
            if ":inflection:" not in row.key:
                places[loose(row.native)].append(row)
        meant: dict[str, tuple[Row, str]] = {}                # the entry named by hand
        for (page, number, unit), found in self.decisions.items():
            if "same" in found:
                key = f"{M.SOURCE_ID}:p{page}:e{number}" + (f":sub:{unit}" if unit != "0" else "")
                meant[key] = by_key[place_key(found["same"])], found.get("like", "")
                self.used |= {(page, number, unit, what) for what in ("same", "like") if what in found}
        for _ in range(4):                                    # a reference can lead to another one
            for row in self.rows:
                if row.gloss or row.variant_of and row.key not in meant:
                    continue
                target, like = meant.get(row.key, (None, ""))
                if target is None and row.near is not None and row.near.gloss:
                    target = row.near
                if target is None:
                    kinds = {"noun", "verb", "adj", "tr", "intr", "adv"} & set(row.tags)
                    found = [x for n in row.see for x in places.get(loose(n), []) if x.gloss and x is not row]
                    target = max(found, default=None, key=lambda x: (
                        len(kinds & set(x.tags)), x.key.count(":") == 2, alike(x.said, row.said)))
                if target is None or not target.gloss:
                    continue
                row.gloss = target.gloss
                if like == "variant" or not like and same_word(row.said, target.said) and row.key.count(":") == 2:
                    row.variant_of, row.parents = target.key, []
                self.resolved.append((row, target))

    def forms_of(self) -> None:
        """An entry that is only a form of another one, as «lāndah», Pl. of «lūnd», which see."""
        by_key = {r.key: r for r in self.rows}
        for (page, number, unit), found in self.decisions.items():
            if "form" not in found:
                continue
            self.used.add((page, number, unit, "form"))
            place, kind, *wording = found["form"].split()
            row = by_key[place_key(f"{page}:{number}" + (f":sub:{unit}" if unit != "0" else ""))]
            base = by_key[place_key(place)]
            row.gloss, row.variant_of, row.parents = found.get("gloss", base.gloss), base.key, []
            if "tags" not in found:
                row.tags = M.merge([t for t in base.tags if t in M._POS or t in ("tr", "intr", "loanword")
                                    or t.startswith("loan:")], FORM_TAGS[kind])
            row.notes.insert(0, f"{' '.join(wording) or I.NAMES[kind]} of <i>{base.said}</i>")
            for r in self.rows:
                if r.beside == row.key:                       # its other spellings
                    r.gloss, r.tags = row.gloss, list(row.tags)
                    r.notes.insert(0, row.notes[0])

    def corruptions(self) -> None:
        """A word that the book calls a corruption of another headword, as «تلب» of «طلب», is a variant of it."""
        by_key = {r.key: r for r in self.rows}
        for (page, number, unit), found in self.decisions.items():
            if "variant" in found:
                self.used.add((page, number, unit, "variant"))
                row = by_key[place_key(f"{page}:{number}" + (f":sub:{unit}" if unit != "0" else ""))]
                row.variant_of, row.parents = by_key[place_key(found["variant"])].key, []

    def straighten(self) -> None:
        """A variant points to the headword itself; words beside another one have its meaning."""
        by_key = {r.key: r for r in self.rows}
        for row in self.rows:
            seen = {row.key}
            while row.variant_of and by_key[row.variant_of].variant_of and row.variant_of not in seen:
                seen.add(row.variant_of)
                row.variant_of = by_key[row.variant_of].variant_of
        for row in self.rows:
            if not row.gloss and row.beside:
                row.gloss = by_key[row.beside].gloss
            if row.beside and row.variant_of and not any(t.startswith("loan") for t in row.tags):
                row.tags = M.merge(row.tags, [t for t in by_key[row.variant_of].tags if t.startswith("loan")])
            # a few infinitives stand without "verb trans." or "verb intrans."
            if row.gloss.startswith("to ") and row.said.endswith("l") and not set(row.tags) - {"loanword"}:
                row.tags = ["verb", *row.tags]

    def bases(self, art: Article, index, row: Row) -> list[str]:
        """The headword from which a word printed under it is made, or the entries named by hand."""
        decided = self.decided(art, index, "parent")
        if decided is None:
            decided = "yes" if made_of(row.said, art.main.said) else "no"
        if decided in ("yes", "no"):
            return [art.main.key] if decided == "yes" else []
        return [place_key(place) for place in decided.split()]

    # ------------------------------------------------------------ plurals, feminines, tenses

    def inflected(self, art: Article, index: int, unit: P.Unit, reading: N.Reading, row: Row) -> None:
        text, words = art.parsed.text, art.parsed.words
        spelt = [a.roman for h in unit.heads for a in h.alts if a.roman]
        forms = [f for h in unit.heads for f in h.forms] + unit.forms
        for f in forms:
            kind = I.kind_of(f.label)
            gaps = [(a, b) for a, b, kd in unit.spans if kd == "text" and b <= f.start] if f.start >= 0 else []
            quoted = [words[int(n)][1] for a, b in gaps for n in re.findall(r"«(\d+)»", text[a:b])]
            earlier = [a.roman for g in forms if 0 <= g.start < f.start for a in g.alts if a.roman]
            lemmas = I.lemmas(spelt + [x for x in quoted if x] + earlier)
            own = reading.own.get(next((i for i, g in enumerate(unit.forms) if g is f), -1))
            for n, a in enumerate(f.alts):
                if not a.roman:
                    continue
                place = (art.page, art.number, index, T.nfc(a.roman))
                decision = self.forms.get(place, {}).get("Decision", "")
                if decision:
                    self.used.add(place)
                if decision == "skip" or not own and (I.regular(kind, lemmas, a.roman, spelt)
                                                      or kind in ("act", "vn", "fut")):
                    art.audit.regular.append(f"{f.label} {T.house(M.native(a.native), a.roman)}")
                    continue
                lects = [a.lect] if a.lect else [x for x in "WE" if f"({x}.)" in f.label]
                form = (index, kind, M.native(a.native), a.roman, lects if len(lects) == 1 else [], own, n,
                        decision == "word")
                if word := self.decided(art, index, f"of {T.house(M.native(a.native), a.roman)}"):
                    art.later.append((word, *form))           # it belongs to a word printed inside the article
                else:
                    self.form(art, row, *form)

    def form(self, art: Article, row: Row, index: int, kind: str, native: str, roman: str, lects: list[str],
             own: M.Meaning | None, n: int, another: bool) -> None:
        """The row of a printed form; ``another`` = another word, printed as if it were a form."""
        said = T.house(native, roman)
        if spelt := self.decided(art, index, f"spell {said}"):
            native, roman = (T.nfc(x.strip()) for x in spelt.split("/"))
        count = 1 + sum(r.key.startswith((f"{row.key}:form:", f"{row.key}:inflection:"))
                        for r in self.rows[art.first:])
        new = Row(f"{row.key}:{'form' if another else 'inflection'}:{count}", native, roman, row.gloss, [], lects,
                  entry=row.entry)
        if another:
            new.tags = list(row.tags)
            self.tie(new, row, self.decided(art, index, f"like {said}"))
        else:
            keep = [t for t in row.tags if t in ("noun", "adj", "verb", "tr", "intr", "pron", "personal", "poss", "loanword")
                    or t.startswith("loan:")]
            if kind == "vn":
                keep = [t for t in keep if t not in ("tr", "intr")]
            if own:
                new.gloss = named(own.text, art.main)
                keep = [t for t in keep if t not in M._POS] if set(own.tags) & set(M._POS) else keep
                keep += own.tags
            new.tags = M.merge(keep, FORM_TAGS[kind])
            new.notes.append(f"{I.NAMES[kind]} of <i>{row.said}</i>")
            if n and own and self.rows[-1].key == f"{row.key}:inflection:{count - 1}":
                new.variant_of = self.rows[-1].variant_of or self.rows[-1].key
            elif kind in ("fem", "masc", "vn") and own:
                new.parents = [row.key]
            else:
                new.variant_of = row.key
        if (gloss := self.decided(art, index, f"gloss {said}")) is not None:
            new.gloss = gloss
        if (labels := self.decided(art, index, f"tags {said}")) is not None:
            new.tags = labels.split()
        if (lect := self.decided(art, index, f"lect {said}")) is not None:
            new.lects = lect.split()
        if (written := self.decided(art, index, f"notes {said}")) is not None:
            new.notes = [x for x in written.split(" | ") if x]
        self.rows.append(new)
        art.audit.keys.append(new.key)

    # ------------------------------------------------------------ phrases

    def phrases(self, art: Article, reading: N.Reading, last: bool) -> None:
        if last and art.main and reading.phrases:             # "See X" at the end is said of the whole article
            phrase = reading.phrases[-1]
            m = re.search(r"(?:^| )(See (?!under |also under |my |Grammar).*)$", phrase.note)
            if m and phrase.text and m[1] not in art.main.notes:
                phrase.note = phrase.note[:m.start()]
                art.main.notes += [] if art.noted else [m[1]]
        for phrase in reading.phrases:
            spoken = [s for s in phrase.spellings if s.roman]
            if not phrase.spellings or not art.main:
                continue
            notes = [phrase.note] if phrase.note else []
            single = spoken and all(" " not in s.native for s in spoken if s.native)
            number = bool(_NUMBER.fullmatch(phrase.text))
            if not (spoken and phrase.text and (single or number)):
                art.lines.append(usage_line(phrase.spellings, phrase.tags, phrase.text, notes))
                continue
            art.words += 1
            unit = f"word:{art.words}"
            for s in spoken:
                if spelt := self.decided(art, unit, f"spell {s.said}"):
                    s.native, s.roman = (T.nfc(x.strip()) for x in spelt.split("/"))
            kind, gloss = self.decided(art, unit, "kind"), self.decided(art, unit, "gloss")
            if gloss is None:
                gloss = named(phrase.text, art.main)
            if kind == "usage":
                art.lines.append(usage_line(phrase.spellings, phrase.tags, gloss, notes))
            if kind in ("usage", "skip"):
                continue
            tags, written = self.decided(art, unit, "tags"), self.decided(art, unit, "notes")
            row = Row(f"{art.key}:{unit}", spoken[0].native, spoken[0].roman,
                      gloss.removesuffix(", etc.") if number else gloss,
                      M.merge(["adj", "num"] if number else [], phrase.tags) if tags is None else tags.split(),
                      spoken[0].lects, notes if written is None else [x for x in written.split(" | ") if x],
                      entry=art.main.entry)
            row.parents = self.bases(art, unit, row)
            made, counts = [row], Counter()
            for s in spoken[1:]:
                self.beside(art, unit, made, counts, s, list(row.tags), [])
            self.rows += made
            art.audit.keys += [r.key for r in made]


def usage_line(spellings: list[N.Spelling], tags: list[str], text: str, notes: list[str]) -> str:
    """``پټ پنهم **paṭ pinham** (adj.): totally hidden``"""
    shown = []
    for s in spellings:
        said = f"**{s.said}**" if s.roman else ""
        lect = f" ({s.lects[0]}.)" if len(s.lects) == 1 else ""
        native = "" if shown and s.native == spellings[0].native else s.native
        shown.append(f"{native} {said}{lect}".strip())
    label = next((f" ({t}.)" for t in ("adj", "adv", "conj", "prep", "interj") if t in tags and "noun" not in tags), "")
    line = ", ".join(shown) + label + (f": {text}" if text else "")
    return f"{line.removesuffix('.')}. {' '.join(notes)}" if notes else line


def _front(unit: P.Unit) -> list[str]:
    found = re.search(r"\((W|E|w|e)\.?\)", unit.front)
    return [found[1].upper()] if found else []


def _read(name: str) -> list[dict]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))
