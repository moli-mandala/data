"""Find the entry that already holds a word of Gwynn's: Burrow and Emeneau print their own Telugu words in DEDR and DBIA.

A word is linked when they have the same word (the spelling agrees after the differences between the two books
are levelled out, see ``key``) with a meaning in common, and when all such words stand under one entry. Everything
else stays without a link; ``Link.rejected`` lists what was considered. ``editorial.csv`` overrides the rule with
the field "parent": an entry ("d1159"), several ("d106|d105", the one of the main meaning first), or "none".
"""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from spelling import convert

WEAK = set(                       # words that do not tell two definitions apart
    "a an and any are as at be been being but by do does doing done etc for from get got had has have having he her him his id in into is it "
    "its kind like made make making not of off on one or other out over own partic particular person phr place put sbdy "
    "sbd small smb some someone something sort sp species still sth such than that the their them then thing to up upon used used "
    "very was when where which while who with without word would become becoming cause causing esp especially ded dedr intr tr also "
    "oneself anything state act action one's ones colloquial classical dialectal figuratively literally formal archaic".split()
)
UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
NUMBERS = {word: str(n) for n, word in enumerate(UNITS) if n > 1} | {
    ten + unit: str(20 + 10 * t + u) for t, ten in enumerate(TENS) for u, unit in enumerate(("", *UNITS[1:10]))
}
COLUMNS = ("Language_ID", "Parameter_ID", "Form", "Gloss", "Native", "Phonemic", "Notes", "Source", "Cognateset", "Etymology", "Entry_Key")
# a build gives an entry that has no Proto-Dravidian form the head of its branch (branch_headwords.py)
PROTO = {"PDr", "PSTDr", "PSD1", "PSD2", "PCDr", "PKMDr", "PNDr"}
LOOKALIKES = str.maketrans("țţņļșşḳ", "ṭṭṇḷṣṣk")                    # letters typed with a cedilla or comma


@lru_cache(maxsize=None)
def key(form: str) -> str:
    """A Telugu word without what sets the two books apart.

    DEDR writes the older spelling: ṟ, a nasal vowel before a consonant, -mu at the end of nouns and -mugā at the
    end of adverbs, for Gwynn's r, plain vowel, -m and -ŋgā. Gwynn writes ḷ after ḍ, ṭ and ṇ where the script has
    l. In 13 words the digital DEDR has ūg for ũg (pulūgu 'bird').
    """
    form = re.split(r"\s*[(\[,;=/&?]", unicodedata.normalize("NFC", form.casefold()).lstrip("*"))[0].translate(LOOKALIKES)
    form = unicodedata.normalize("NFD", form).replace("\u0303", "").replace("\u0306", "")
    form = unicodedata.normalize("NFC", form).replace("ṟ", "r").replace("r̩", "ṛ")
    form = re.sub(r"[^\w]+|\d+", "", form)
    form = re.sub(r"[mnñŋṇ](?=[kgcjṭḍtdpb])", "n", form)
    form = re.sub(r"(?<=[ṭḍ])ḷ|(?<=nḍ)ḷ", "l", form)
    form = re.sub(r"(?<=[aeiouāēīōū])([^\Waeiouāēīōū]+)ūg", r"\1ug", form)
    return re.sub(r"(?<=[aeiu])mu$", "m", re.sub(r"mu(?=gā$)", "n", form))


def alike(form: str, keys: set[str]) -> float:
    """1 for a word with one of these keys, less the more its own differs from them."""
    return max(SequenceMatcher(None, key(form), other).ratio() for other in keys)


@lru_cache(maxsize=None)
def content(meaning: str) -> tuple[frozenset[str], frozenset[str]]:
    """The words of a definition cut back to a stem: those that say something, and all of them."""
    meaning = re.sub(r"<[^>]+>|&\w+;|\((?:\d+|[ivx]+|[IVX]+)\)|\bDEDS?\b[ (),NS\d]*", " ", meaning or "")      # numbers that count nothing
    meaning = "".join(c for c in unicodedata.normalize("NFD", meaning.casefold()) if not unicodedata.combining(c))
    strong, every = set(), set()
    pairs = re.findall(r"([a-z]+)[- ](?=([a-z]+))", meaning)
    joined = [a + b for a, b in pairs if a + b in NUMBERS or len(a + b) > 7 and not WEAK & {a, b}]            # axle-tree, axletree
    for word in re.findall(r"[a-z]+|\d+", meaning) + joined:
        word = NUMBERS.get(word, word)
        forms = {word}
        for ending in ("ing", "ed", "es", "s", "er", "ly", "y", "e"):
            if word.endswith(ending) and len(word) - len(ending) >= 3:
                forms.add(word[: -len(ending)])
        every |= forms
        if word not in WEAK and (len(word) > 2 or word.isdigit() or word in ("ox", "go", "ax")):
            strong |= forms
    return frozenset(strong), frozenset(every)


def shared(one: str, other: str) -> set[str]:
    """The words that two definitions have in common, a word and its derivative included (repent, repentance)."""
    strong, strong2 = content(one)[0], content(other)[0]
    found = set(strong & strong2)
    found |= {min(a, b, key=len) for a in strong for b in strong2 if min(len(a), len(b)) > 4 and (a.startswith(b) or b.startswith(a))}
    return found


@dataclass(frozen=True)
class Known:
    """A Telugu word that Jambu has from DEDR or DBIA."""

    ident: str
    form: str
    gloss: str
    parent: str                   # the entry's address in a source file: d1159, da4, dbia12
    source: str                   # where the word is printed

    def __str__(self) -> str:
        """Without the numbers of DEDR's first edition, which the digital text leaves in the definition (a small stone. DED(N) 271)."""
        gloss = re.sub(r"[. ]*\bDEDS? ?(?:\([SN, ]+\))? ?\d[^;]*", "", re.sub(r"<[^>]+>", "", self.gloss))
        gloss = "; ".join(dict.fromkeys(gloss.split("; ")))
        return f"{self.parent} {self.form} '{gloss if len(gloss) <= 80 else gloss[:80].rsplit(' ', 1)[0].rstrip(',;') + ' …'}'"


@dataclass
class Link:
    parents: list[str] = field(default_factory=list)              # the entry of the main meaning first
    rule: str = ""
    words: list[str] = field(default_factory=list)                # the word that each entry has
    rejected: list[str] = field(default_factory=list)
    lender: tuple[str, str] | None = None                         # the Tamil, Kannada or Tulu word that Telugu borrowed: its ID and the word


def read(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        if handle.readline().startswith("version https://git-lfs"):
            raise SystemExit(f"{path} is a Git LFS pointer; fetch the real file first (git lfs pull)")
        handle.seek(0)
        yield from csv.DictReader(handle)


class Dravidian:
    """The Telugu words of DEDR, as Jambu has compiled them, and those of DBIA, from ``data/dbia/forms.csv``.

    A build turns the words of DBIA's sets and of DEDR's appendix into loans of the Indo-Aryan word behind the set
    (``dravidian_loans.py``). Their number in the book is still known: from DBIA's own table, and for the appendix
    from the word's first address (da4-3).
    """

    def __init__(self, repository: Path):
        names, appendix = {}, {}
        for row in read(repository / "cldf/form-id-aliases.csv"):
            if re.match(r"d(?:a|bia)?\d", row["Legacy_ID"]) and "-" not in row["Legacy_ID"]:
                names.setdefault(row["Form_ID"], row["Legacy_ID"])
            elif found := re.fullmatch(r"(da\d+[a-z]?)-\d+", row["Legacy_ID"]):
                appendix[row["Form_ID"]] = found[1]
        rows, heads, self.neighbours = {}, {}, {}
        for row in read(repository / "cldf/forms.csv"):
            if row["Language_ID"] == "Telugu" and re.match("dedr|burrow-emeneau", row["Source"]):
                rows[row["ID"]] = row
            elif re.match(r"d\d|f_", row["ID"]):
                heads[row["ID"]] = row["Language_ID"]
            if row["Language_ID"] in ("Tamil", "Kannada", "Tulu"):
                self.neighbours[row["ID"]] = f"{row['Language_ID']} {row['Form']}"
        above = {}
        for edge in read(repository / "cldf/edges.csv"):
            if edge["Child_ID"] in rows and edge["Rank"] == "1":
                above[edge["Child_ID"]] = edge["Parent_ID"]
        self.entries = {names.get(entry, entry): entry for entry, language in heads.items() if language in PROTO}
        with (repository / "data/dedr/params.csv").open(encoding="utf-8", newline="") as handle:
            for entry, *_ in csv.reader(handle):
                self.entries.setdefault(entry, "")                      # an entry that no build has seen yet
        self.words: dict[str, list[Known]] = defaultdict(list)
        self.under: dict[str, list[Known]] = defaultdict(list)
        for ident, row in rows.items():
            entry = ident
            while entry in rows and entry in above:                 # a variant hangs on another Telugu word
                entry = above[entry]
            if ident in appendix or heads.get(entry) in PROTO:
                self.add(Known(ident, row["Form"], row["Gloss"], appendix.get(ident) or names.get(entry, entry), row["Source"]))
        self.sets: dict[str, str] = {}                              # where DBIA prints each of its sets
        with (repository / "data/dbia/forms.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, COLUMNS):
                self.sets.setdefault(row["Parameter_ID"], row["Source"])
                if row["Language_ID"] == "Telugu":
                    self.entries.setdefault(row["Parameter_ID"], "")        # a set that no build has seen yet
                    self.add(Known(row["Entry_Key"], convert(row["Form"], "dedr"), row["Gloss"], row["Parameter_ID"], row["Source"]))

    def add(self, word: Known) -> None:
        self.words[key(word.form)].append(word)
        self.under[word.parent].append(word)

    def cited(self, parent: str) -> str:
        """Where DEDR or DBIA prints an entry."""
        return self.sets.get(parent) or f"dedr[{'appendix ' * parent.startswith('da')}entry {parent.lstrip('da')}]"

    def decided(self, value: str, forms: list[str], meaning: str) -> Link:
        """The entries that ``editorial.csv`` names; ``words`` holds the word that comes closest in each."""
        parents = [] if value == "none" else value.split("|")
        keys, words = {key(form) for form in forms}, []
        for parent in parents:
            if parent not in self.entries:
                raise SystemExit(f"{parent} does not exist (editorial.csv)")
            near = [word for word in self.under[parent] if key(word.form) in keys or shared(meaning, word.gloss)]
            words.append(str(max(near, key=lambda word: (alike(word.form, keys), len(shared(meaning, word.gloss))))) if near else parent)
        own = {str(word) for parent in parents for word in self.under[parent]}
        by_rule = self.link(forms, meaning)
        return Link(parents, "decided", words, [word for word in by_rule.words + by_rule.rejected if word not in own])

    def lender(self, value: str) -> tuple[str, str]:
        """The word that "f_yvnthp2mh7qys=Tamil tayir" in ``editorial.csv`` names."""
        ident, _, named = value.partition("=")
        if self.neighbours.get(ident) != named:
            raise SystemExit(f"{ident} is {self.neighbours.get(ident)} and not {named} (editorial.csv)")
        return ident, named

    def link(self, forms: list[str], meaning: str) -> Link:
        """``forms`` in Jambu's spelling, the main form first."""
        rejected: list[str] = []
        for number, form in enumerate(forms):
            found = [word for word in self.words.get(key(form), []) if word.gloss]
            if not found:
                continue
            fitting = {word: common for word in found if (common := shared(meaning, word.gloss))}
            parents = {word.parent for word in fitting}
            as_form = f", as {form}" if number else ""
            if len(parents) == 1:
                word = max(fitting, key=lambda w: len(fitting[w]))
                return Link([word.parent], f"same word and meaning{as_form}", [str(word)], [str(w) for w in found if w.parent != word.parent])
            rejected += [str(w) for w in found]
            if parents:
                return Link([], f"several entries fit{as_form}", [], rejected)
        return Link([], "same form with another meaning" if rejected else "", [], rejected)
