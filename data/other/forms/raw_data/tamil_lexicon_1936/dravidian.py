"""Which entry of the Dravidian Etymological Dictionary (DEDR) a word of the Lexicon belongs to.

DEDR took its Tamil words and most of their meanings from the Lexicon, so the same word is found by its
form and by the wording of its meaning. DEDR often divides the meanings of one article over several entries;
the article then goes to the entry of its first meaning, and the audit lists the others. What the wording
does not settle was read and decided in dedr.csv.
"""

from __future__ import annotations

import csv
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from book import Article, Book, table
from senses import Senses

WEAK = set(
    "a an the of to in or and as for on by with from at be is are that which who one something having used being its it his her "
    "their person thing kind species variety type name see also state act etc esp especially usually expression large small medium "
    "sized tree shrub plant so any etc anything like intransitive transitive noun verb local colloquial jaffna".split()
)


DRAVIDIAN = {"Telugu", "Kannada", "Malayalam", "Tulu"}


def foreign(a: Article) -> bool:
    """Whether the Lexicon derives a word from a language that is not Dravidian, without a doubt."""
    first = a.claims[0] if a.claims else None
    return bool(first and first.sign == "<" and first.terms and first.terms[0].kind in ("foreign", "english")
                and not first.terms[0].doubtful and first.terms[0].language not in DRAVIDIAN)


def _stem(word: str) -> str:
    for ending in ("ings", "ing", "edly", "ness", "ies", "ied", "es", "ed", "s", "ly"):
        if word.endswith(ending) and len(word) - len(ending) >= 3:
            word = word[: -len(ending)]
            break
    return word.rstrip("e")


def words(meaning: str) -> set[str]:
    meaning = re.sub(r"<[^>]+>", "", meaning.lower())
    return {_stem(w) for w in re.findall(r"[a-zāīūēōṭḍṇṅñṟṉḷḻṣšṛ]+", meaning) if w not in WEAK and len(w) > 1}


def spelling(form: str) -> str:
    """A form of DEDR as the Lexicon writes it."""
    form = unicodedata.normalize("NFC", form).replace("r̤", "ḻ").replace("ɨ", "u")
    return re.sub(r"[^a-zāīūēōṭḍṇṅñṟṉḷḻḵ]", "", re.sub(r"\([^)]*\)|\[[^\]]*\]", "", form))


@dataclass
class Fit:
    """How well an article agrees with an entry of DEDR."""

    number: str
    first: float  # share of the first meaning that DEDR has, 0–1
    cover: float  # share of DEDR's meaning that the article has, 0–1
    weight: float  # information in the words they share
    shared: int  # how many words that is
    gloss: str

    @property
    def good(self) -> bool:
        return self.shared > 0 and (self.first >= .5 or self.cover >= .5 or self.weight >= 12 and self.shared > 1)


class Dedr:
    def __init__(self, repository: Path, book: Book, senses: Senses):
        self.decided: dict[tuple[int, int], dict[str, bool]] = defaultdict(dict)  # place -> number -> the same word or not
        for row in table("dedr.csv"):
            self.decided[int(row["page"]), int(row["entry"])][row["number"]] = row["same"] == "yes"
        self.glosses: dict[str, str] = {}
        self.rows: dict[str, list[tuple[str, str]]] = defaultdict(list)  # spelling -> (number, meaning)
        with (repository / "data/dedr/dedr_new.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.reader(file):
                if row[0] == "Tam" and re.fullmatch(r"da?\d+[a-z]?", row[1]):
                    self.glosses.setdefault(row[1], row[3])
                    for form in re.split(r"[,/] ?(?=[^()]*(?:\(|$))", row[2]):
                        if spelling(form):
                            self.rows[spelling(form)].append((row[1], row[3]))
        self.senses = senses
        self.said = {a.place: [words(f"{s.text} {s.literal}") for s in senses.full(a)] for a in book.articles}
        count = Counter(w for meanings in self.said.values() for w in set().union(*meanings))
        self.weigh = lambda found: sum(math.log(len(book.articles) / (1 + count[w])) for w in found)

    def fits(self, a: Article) -> list[Fit]:
        """The entries that have a word of this spelling, the best first."""
        said = self.said[a.place]
        every, out = set().union(*said), {}
        for number, gloss in self.rows.get(a.plain, ()):
            theirs = words(gloss)
            both = every & theirs
            fit = Fit(number, self.weigh(said[0] & theirs) / (self.weigh(said[0]) or 1) if said else 0,
                      self.weigh(both) / (self.weigh(theirs) or 1), self.weigh(both), len(both), gloss)
            old = out.get(number)
            if not old or (fit.good, fit.first, fit.weight) > (old.good, old.first, old.weight):
                out[number] = fit
        return sorted(out.values(), key=lambda f: (f.good, round(f.first, 1), f.weight), reverse=True)

    def entry(self, a: Article) -> tuple[str, list[Fit]]:
        """The entry that an article belongs to ("" = none), and the others that have a word of its form."""
        told, fits = self.decided.get(a.place, {}), self.fits(a)
        least = .3 if foreign(a) else 0  # a loan is not the Dravidian word that one of its later meanings recalls
        right = [f.number for f in fits if told.get(f.number, f.good and f.first >= least)]
        right += [n for n, same in told.items() if same and n not in {f.number for f in fits}]
        chosen = right[0] if right else ""
        return chosen, [f for f in fits if f.number != chosen]
