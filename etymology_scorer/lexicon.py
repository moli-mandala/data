"""The words of Jambu whose origin is known, and those that are still open, as the scorer looks them up.

Read from the compiled tables in cldf/. What a source has gained since the last build is not in them: run `make all`
first if that matters."""
from __future__ import annotations

import csv
import hashlib
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

from .endings import is_verb, verb_stem
from .meanings import CACHE
from .sounds import broad, narrow, stem

ROOT = Path(__file__).resolve().parent.parent
TABLES = ("forms.csv", "edges.csv", "languages.csv")
OLD = "Indo-Aryan"  # the Language_ID of Turner's headwords and of the heads of Jambu's own sets
# A Nuristani word is never inherited from an Indo-Aryan entry, so these clades leave out that branch.
CLADES = {
    "OIA", "MIA", "Early NIA", "Pashai", "Chitrali", "Shinaic", "Kohistani", "Kunar", "Kashmiric", "Sindhic", "Lahndic",
    "Punjabic", "W. Pahari", "C. Pahari", "E. Pahari", "Eastern", "Bihari", "E. Hindi", "W. Hindi", "Rajasthanic",
    "Gujaratic", "Bhil", "Khandeshi", "Marathi-Konkani", "Halbic", "Insular", "Migratory",
}


class Word(NamedTuple):
    id: str
    language: str
    form: str
    gloss: str
    source: str
    verb: bool
    origin: str  # the old word at the end of its links, '' if none is known
    kind: str  # 'inherited', 'borrowed' or 'derived', '' without an origin
    narrow: str


class Entry(NamedTuple):
    form: str
    gloss: str
    language: str


class Lexicon:
    def __init__(self, tables: Path = ROOT / "cldf"):
        csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
        self.stamp = stamp(tables)
        self.clade = {row["ID"]: row["Clade"] for row in rows(tables / "languages.csv")}
        link: dict[str, tuple[str, str]] = {}
        base: dict[str, list[str]] = defaultdict(list)
        compound: set[str] = set()
        for edge in rows(tables / "edges.csv"):
            if edge["Kind"] == "component":
                compound.add(edge["Child_ID"])
            elif edge["Kind"] == "derived":
                base[edge["Child_ID"]].append(edge["Parent_ID"])
            elif edge["Rank"] == "1":
                link[edge["Child_ID"]] = (edge["Parent_ID"], edge["Kind"])
        language: dict[str, str] = {}
        redirect: dict[str, str] = {}
        text: dict[str, tuple[str, str]] = {}
        found = []
        for row in rows(tables / "forms.csv"):
            word = row["ID"]
            language[word] = row["Language_ID"]
            text[word] = (row["Form"], row["Gloss"])
            if row["Redirect"]:
                redirect[word] = row["Redirect"]
            elif row["Language_ID"] != OLD and self.clade.get(row["Language_ID"]) in CLADES and row["Form"]:
                found.append((word, re.split(r"[\[;]", row["Source"])[0], is_verb(row["Gloss"], row["Tags"])))

        def top(word: str) -> tuple[str, set[str]]:
            """The old word at the end of the links, and the kinds of the links on the way."""
            kinds: set[str] = set()
            seen = {word}
            while True:
                if word in link:
                    word, kind = link[word]
                elif len(base.get(word, ())) == 1 and word not in compound and self.clade.get(language.get(word)) != "OIA":
                    # A Sanskrit word that was borrowed is the origin itself, whatever it is formed from.
                    word, kind = base[word][0], "derived"
                else:
                    return word, kinds
                word = redirect.get(word, word)
                kinds.add(kind)
                if word in seen or language.get(word) == OLD:
                    return word, kinds
                seen.add(word)

        self.entries = {word: Entry(*text[word], OLD) for word, lect in language.items()
                        if lect == OLD and word not in redirect and is_word(text[word][0])}
        self.words: list[Word] = []
        for word, source, verb in found:
            origin, kinds = top(word)
            form, gloss = text[word]
            if kinds <= {"variant"} and language.get(origin) != OLD:
                if kinds or word in compound or word in base:
                    continue
                origin = kind = ""
            elif kinds == {"derived"} and language.get(origin) != OLD or not is_word(text.get(origin, ("", ""))[0]):
                continue
            else:
                # A survey list links Persian words to the Persian one without saying that they are loans.
                foreign = self.clade.get(language[origin]) not in CLADES and language[origin] != OLD
                kind = "borrowed" if "borrowed" in kinds or foreign else "derived" if "derived" in kinds else "inherited"
                self.entries.setdefault(origin, Entry(*text[origin], language[origin]))
                gloss = gloss or text[origin][1]
            self.words.append(Word(word, language[word], form, gloss, source, verb, origin, kind, narrow(form)))
        # Two entries are of one family if one is formed from the other or both from the same word.
        self.parents: dict[str, frozenset[str]] = {}
        for entry in self.entries:
            above = [link[entry][0]] if entry in link else []
            above = {redirect.get(word, word) for word in above + base.get(entry, [])}
            above = (above | {top(word)[0] for word in above}) & self.entries.keys() - {entry}
            if above:
                self.parents[entry] = frozenset(above)
        self._index()

    def _index(self) -> None:
        self.by_broad: dict[str, list[int]] = defaultdict(list)
        self.by_stem: dict[str, list[int]] = defaultdict(list)
        self.by_verb: dict[str, list[int]] = defaultdict(list)
        self.entry_by_broad: dict[str, list[str]] = defaultdict(list)
        for number, word in enumerate(self.words):
            key = broad(word.form)
            if not key:
                continue
            self.by_broad[key].append(number)
            if (short := stem(word.form)) != key:
                self.by_stem[short].append(number)
            if word.verb:
                self.by_verb[verb_stem(word.form, word.language)].append(number)
        for entry, (forms, _, _) in self.entries.items():
            for key in {broad(form) for form in forms.split(",")} - {""}:
                self.entry_by_broad[key].append(entry)

    def family(self, one: str, other: str) -> bool:
        """The same entry of Turner, or one formed from the other, or both from the same word."""
        if one == other or one[0].isdigit() and one.split("-")[0] == other.split("-")[0]:
            return True
        if (self.parents.get(one, frozenset()) | {one}) & (self.parents.get(other, frozenset()) | {other}):
            return True
        # A Persian word and the Arabic, Hindi or Pashto one that other languages have taken it from.
        a, b = self.entries.get(one), self.entries.get(other)
        return bool(a and b) and not {OLD, "Sk"} & {a.language, b.language} and broad(a.form) == broad(b.form)


def is_word(form: str) -> bool:
    """Not a root, and not an empty headword."""
    return "√" not in form and bool(form.strip("*- "))


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def stamp(tables: Path) -> list:
    """Changes when the tables do, or the programs that read and spell them."""
    programs = b"".join(Path(__file__).with_name(name).read_bytes() for name in ("lexicon.py", "sounds.py", "endings.py"))
    return [hashlib.sha256(programs).hexdigest(),
            *((name, (tables / name).stat().st_size, (tables / name).stat().st_mtime_ns) for name in TABLES)]


def load(tables: Path = ROOT / "cldf", cache: Path = CACHE) -> Lexicon:
    """The lexicon of these tables, from the cache if they are as they were (a minute or two otherwise)."""
    saved = cache / "lexicon.pkl"
    if saved.exists():
        with saved.open("rb") as file:
            lexicon = pickle.load(file)
        if lexicon.stamp == stamp(tables):
            return lexicon
    lexicon = Lexicon(tables)
    cache.mkdir(parents=True, exist_ok=True)
    with saved.open("wb") as file:
        pickle.dump(lexicon, file, protocol=5)
    return lexicon
