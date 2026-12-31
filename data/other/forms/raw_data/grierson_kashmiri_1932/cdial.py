"""Turner's Kashmiri words in CDIAL, found again among Grierson's entries.

Turner took most of his Kashmiri words from this dictionary.  A word is found again by its
spelling, for which the two books use different signs, and by its meaning, which has to share a
word with Turner's.  What the program cannot decide was decided by reading both books; those
decisions are in ``cdial-review.csv``.

``turner-words.csv`` is a copy of the Kashmiri lines of ``data/cdial/cdial.csv``, so that a later reading of
CDIAL cannot change this package unseen; ``import_source.py --turner`` makes it anew.  Every line gets a
:class:`Match`, also when nothing was found.
"""
from __future__ import annotations

import collections
import csv
import html
import re
import unicodedata as ud
from dataclasses import dataclass, field
from pathlib import Path

from rows import Row

REVIEW = Path(__file__).with_name("cdial-review.csv")
TURNER = Path(__file__).with_name("turner-words.csv")
FIELDS = ["Line", "CDIAL", "Form", "Gloss", "Remark", "Etymon", "Etymon_Gloss"]
RAISED = str.maketrans({"a": "ᵃ", "i": "ⁱ", "u": "ᵘ", "e": "ᵉ", "o": "ᵒ", "y": "ʸ"})
# Turner's sign, or Grierson's, and the one that both are compared in
SIGNS = [("\u1df4", "ᵘ\u0308"), ("u\u0324", "u\u0308"), ("c\u0307", "ʦ"), ("sh", "s\u0301"), ("ṣ", "s\u0301"), ("\u02c5", "\u0306"), ("°", "ᵒ")]
EMPTY = frozenset("""a an the of to in on or and for with by from as at is be one it its any used at end compounds etc e g i c esp especially
    generally metaphorically made make cause become being having so that which who what when some something someone person thing kind sort
    name certain not up out off into upon also used""".split())
ONES = """zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen
    nineteen""".split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINALS = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
DOUBTED = re.compile(r"\brather\b|\bbut see\b|^see\b|\bcf\b")      # Turner sends the reader to another number


@dataclass(frozen=True)
class Citation:
    """One Kashmiri word cited by Turner."""
    line: int                        # in data/cdial/cdial.csv, counted from 0; the number in its legacy ID
    number: str
    form: str
    gloss: str
    remark: str = ""
    etymon: str = ""
    etymon_gloss: str = ""


@dataclass
class Match:
    citation: Citation
    status: str                      # linked, other origin preferred, through its headword, ambiguous, rejected, not found
    reason: str
    entry: str = ""                  # the row that carries the link
    candidates: list[str] = field(default_factory=list)


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", "", text))).strip()


def spelling(form: str) -> str:
    """A Kashmiri word in letters that do not depend on which of the two books it stands in."""
    form = re.sub(r"<superscript>(.*?)</superscript>", lambda m: ud.normalize("NFD", m[1]).translate(RAISED), form)
    form = ud.normalize("NFD", html.unescape(re.sub(r"<[^>]*>", "", form)).lower())
    for sign, common in SIGNS:
        form = form.replace(sign, common)
    form = re.sub(r"[\s\-'’]+", "", form)
    return ud.normalize("NFC", "".join(m[0] + "".join(sorted(m[1:])) for m in re.findall(r".[\u0300-\u036f]*", form)))


def words(gloss: str) -> set[str]:
    """The words of a definition that say something, without their endings."""
    out = set()
    for word in re.findall(r"[a-z]+", ud.normalize("NFD", plain(gloss).lower()).encode("ascii", "ignore").decode()):
        if word in EMPTY or len(word) < 3:
            continue
        for ending in ("ing", "ed", "es", "s", "ly"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                word = word[:-len(ending)]
                break
        out.add(word[:-1] if word.endswith("e") and len(word) > 4 else word)
    return out


def number_word(gloss: str) -> str:
    """``43`` -> forty-three, ``11th`` -> eleventh: Turner writes in figures what Grierson writes out."""
    found = re.search(r"(?<![\w.])(\d+)(st|nd|rd|th)?\b", gloss)
    if not found or re.search(r"[a-z]{3}", gloss[:found.start()]):
        return ""
    value = int(found[1])
    if value >= 100:
        return {100: "hundred", 1000: "thousand", 100000: "hundred thousand"}.get(value, "")
    parts = [ONES[value]] if value < 20 else [TENS[value // 10]] + ([ONES[value % 10]] if value % 10 else [])
    if found[2]:
        last = parts[-1]
        parts[-1] = ORDINALS.get(last, last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return "-".join(parts)


def copy_citations(path: Path) -> list[Citation]:
    """The Kashmiri lines of ``data/cdial/cdial.csv``.  The form keeps its raised letters, which are marked there."""
    heads: dict[str, tuple[str, str]] = {}
    out = []
    with path.open(encoding="utf-8", newline="") as handle:
        for line, row in enumerate(csv.reader(handle)):
            if not row:
                continue
            if row[0] == "Indo-Aryan":
                heads.setdefault(row[1], (plain(row[2]), plain(row[3])))
            elif row[0] == "K":
                out.append(Citation(line, row[1], row[2], plain(row[3]), plain(row[6]), *heads.get(row[1], ("", ""))))
    return out


def read_citations(path: Path = TURNER) -> list[Citation]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [Citation(int(row["Line"]), *(row[name] for name in FIELDS[1:])) for row in csv.DictReader(handle)]


@dataclass(frozen=True)
class Ruling:
    """A decision taken by reading: which entries a citation belongs to, or that it belongs to none."""
    entries: tuple[str, ...]
    reason: str


def read_review(path: Path = REVIEW) -> dict[tuple[str, str], Ruling]:
    """``(CDIAL number, Turner's form)`` -> the ruling."""
    out: dict[tuple[str, str], Ruling] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            entries = tuple("grierson-kashmiri:" + x for x in row["Entries"].split()) if row["Decision"] == "accept" else ()
            assert (row["CDIAL"], row["Form"]) not in out, f"two rulings on {row['CDIAL']} {row['Form']}"
            out[row["CDIAL"], row["Form"]] = Ruling(entries, row["Reason"])
    return out


class Finder:
    """Looks Turner's words up in the rows made from Grierson."""

    def __init__(self, rows: list[Row], review: dict[tuple[str, str], Ruling]):
        self.rows = {row.key: row for row in rows}
        self.review = review
        self.by_spelling: dict[str, list[Row]] = collections.defaultdict(list)
        self.phrases: dict[str, list[Row]] = collections.defaultdict(list)
        for row in rows:
            self.by_spelling[spelling(row.form)].append(row)
            for parent in row.parents:
                self.phrases[parent].append(row)
        missing = {key for ruling in review.values() for key in ruling.entries} - set(self.rows)
        assert not missing, f"the review names rows that do not exist: {sorted(missing)[:5]}"

    def main(self, row: Row) -> Row:
        """The headword of a spelling or an inflected form."""
        while row.variant_of:
            row = self.rows[row.variant_of]
        return row

    def likeness(self, cited: Citation, main: Row, found: Row) -> float:
        """How much of Turner's meaning Grierson's has."""
        text = f"{main.gloss} {found.gloss}"
        if not text.strip():                                          # a headword that only its phrases explain
            text = " ".join(row.gloss for row in self.phrases[main.key])
        figure = number_word(cited.gloss)
        if figure:
            return float(bool(re.search(rf"(?<![\w-]){figure}(?![\w-])", text)))
        wanted = words(cited.gloss) or words(cited.etymon_gloss)
        return round(len(wanted & words(text)) / len(wanted), 3) if wanted else 0.0

    def find(self, cited: Citation) -> list[Match]:
        found: dict[str, Row] = {}
        for row in self.by_spelling.get(spelling(cited.form), []):
            found.setdefault(self.main(row).key, row)
        names = list(found)
        ruling = self.review.get((cited.number, cited.form))
        if ruling:
            if not ruling.entries:
                return [Match(cited, "rejected", ruling.reason, candidates=names)]
            return [Match(cited, "linked", ruling.reason, key, names) for key in ruling.entries]
        if not found:
            return [Match(cited, "not found", "no word spelled so in the dictionary")]
        scored = {key: self.likeness(cited, self.rows[key], row) for key, row in found.items()}
        if not any(scored.values()):
            return [Match(cited, "rejected", "the meanings share no word", candidates=names)]

        def rank(key: str) -> tuple[bool, bool, float]:
            """Headwords before compounds, the very spelling before a variant, then the likeness of the meaning."""
            headword = ":b" not in found[key].key                     # also one that is the same as another headword
            return not self.rows[key].parents, headword or spelling(self.rows[key].form) == spelling(cited.form), scored[key]

        order = sorted((key for key in scored if scored[key]), key=rank, reverse=True)
        if len(order) > 1 and rank(order[0]) == rank(order[1]):
            return [Match(cited, "ambiguous", "several entries fit equally well", candidates=order)]
        reason = "same spelling and a meaning in common" if len(found) == 1 else "the best of several entries spelled so"
        return [Match(cited, "linked", reason, order[0], names)]


def settle(matches: list[Match], rows: list[Row]) -> list[Match]:
    """One origin for each entry: where Turner cites a word under several numbers, the one he prefers."""
    by_key = {row.key: row for row in rows}
    of_entry: dict[str, list[Match]] = collections.defaultdict(list)
    formed: list[Match] = []
    for match in matches:
        if match.status == "linked":
            (formed if by_key[match.entry].parents else of_entry[match.entry]).append(match)
    for key, group in of_entry.items():
        numbers = list(dict.fromkeys(m.citation.number for m in group))
        if len(numbers) == 1:
            continue
        chosen = CHOSEN.get(key.split(":", 1)[1]) or prefer(group, by_key[key])
        assert chosen in numbers, f"{key}: Turner does not cite it under {chosen}"
        for match in group:
            if match.citation.number != chosen:
                match.status, match.reason = "other origin preferred", f"Turner cites the word under CDIAL {chosen} as well"
    numbers = {(m.entry, m.citation.number) for m in matches if m.status == "linked" and not by_key[m.entry].parents}
    for match in formed:                                              # a row has either a headword or an origin
        match.status = "through its headword"
        above, waiting = set(), list(by_key[match.entry].parents)
        while waiting:
            row = by_key[waiting.pop()]
            if row.key not in above:
                above.add(row.key)
                waiting += [row.variant_of] if row.variant_of else row.parents
        match.reason = ("a word formed from the headword, which carries the origin" if any((key, match.citation.number) in numbers for key in above)
                        else "a compound, phrase or form for which Turner has a number of its own; the row points to its headword")
    return matches


def prefer(group: list[Match], row: Row) -> str:
    """The number under which Turner cites the headword's own form without sending the reader elsewhere."""
    def rank(match: Match) -> tuple[bool, bool, int]:
        cited = match.citation
        return bool(DOUBTED.search(cited.remark)), spelling(cited.form) != spelling(row.form), cited.line

    return min(group, key=rank).citation.number


# Entries that Turner cites under several numbers where the rule in ``prefer`` picks another number than his text does
CHOSEN = {
    "p91:e1": "9435",       # bôgᵘ, a share
    "p128:e2": "8280",      # brō̃ṭh
    "p140:e6": "8280",      # bō̃ṭh
    "p205:e1": "5585",      # ḍĕka
    "p227:e14": "5526",     # ḍangur, a bullock
    "p271:e9": "6546",      # dyārathᵃr
    "p287:e23": "4424",     # gan, a log
    "p338:e4": "13954",     # hanḍun
    "p354:e13": "14039",    # hostᵘ
    "p359:e7": "13943",     # haṭun, whose two meanings both stand there
    "p359:e11": "12779",    # hẹ̆tᵘ̈rᵘ̈
    "p362:e6": "12701",     # hāwun, to show
    "p383:e17": "3213",     # kŏch, lap
    "p411:e5": "3819",      # khorᵘ, pure
    "p415:e1": "3838",      # khārun, to raise, with its other form khālun
    "p514:e1": "10895",     # lagun
    "p555:e10": "10362",    # muhun, to delude
    "p593:e5": "10211",     # mūrun, to shell
    "p595:e16": "9784",     # mas
    "p601:e9": "10005",     # māsaturᵘ
    "p610:e7": "10181",     # mŏʦun
    "p653:e1": "7559",      # nērun
    "p684:e7": "8424",      # pŏh, the month
    "p730:e13": "8349",     # pul, straw
    "p772:e5": "8999",      # priwa
    "p781:e3": "8383",      # pisholᵘ; under 8152, as a loan from Torwali, he adds "but cf."
    "p808:e1": "8956",      # pọ̆ʦhᵘ
    "p811:e12": "8963",     # pāvᵘ̈rᵘ̈
    "p859:e1": "10779",     # rōzun
    "p922:e11": "12916",    # sanun
    "p928:e3": "13355",     # sār, essence
    "p1109:e7": "12188",    # wakhonᵘ, a lecture
    "p1121:e1": "1204",     # wān, a shop, "rather than" from 1191
    "p1125:e12": "11773",   # wōnun
    "p1128:e1": "11484",    # wôñᵘ, a shopkeeper; under 1204 he adds "or poss." from here
    "p1150:e1": "14247",    # wasun
    "p1179:e24": "12044",   # vizun
    "p1232:e21": "5235",    # zirin
}
