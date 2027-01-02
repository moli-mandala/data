"""Put the parts of an article together: its words with their spelling and tags, its meaning, its notes, its origin."""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import book
import origin
import wording
from romanise import romanise

HERE = Path(__file__).resolve().parent
GENDER = re.compile(r"\b([mfn])\.")
FITS = {"ẽ": "n", "ā": "mf", "ī": "mf"}                    # what gender a word with this ending can have


def rows(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@dataclass
class Word:
    native: str
    form: str
    gender: str = ""                                       # where each spelling has a gender of its own


@dataclass
class Record:
    """An article, or an idiom inside one."""

    key: str                                               # tulpule:p1:e1, or tulpule:p1:e1:i1
    words: list[Word]
    tags: list[str]
    gloss: str
    notes: list[str]
    printed: str                                           # the brackets of the origin
    origin: origin.Origin
    see: str = ""                                          # the article refers to this word
    form_of: str = ""
    idioms: list[Record] = field(default_factory=list)

    @property
    def page(self) -> int:
        return int(self.key.split(":")[1][1:])

    @property
    def number(self) -> int:
        return int(self.key.split(":")[2][1:])

    @property
    def article(self) -> str:
        return f"{self.page}.{self.number}"


def stem(form: str) -> str:
    """A word without its last vowel and without nasals, to see whether two headwords differ in the ending only."""
    bare = unicodedata.normalize("NFC", unicodedata.normalize("NFD", form).replace("\u0303", ""))
    return re.sub(r"[ṅñṇnm](?=[kgcjṭḍtdpb])", "", re.sub("[aāiīuūeo]$", "", bare))


class Reader:
    """Everything the tables beside this file say about single articles, applied to the articles of the book."""

    def __init__(self) -> None:
        self.repairs = book.corrections()
        self.citations = wording.Citations()
        self.nasals = {row["Native"]: row["Form"] for row in rows("nasals.csv")}
        self.heads = {(row["Article"], row["Idiom"]): row["Headwords"].split(" | ") for row in rows("headwords.csv")}
        self.remarks = wording.table("remarks.csv")

    def form(self, native: str) -> str:
        return " ".join(self.nasals.get(word) or romanise(word) for word in native.split(" "))

    def words(self, entry: book.Entry, name: str) -> list[Word]:
        native = self.heads.get((f"{entry.page}.{entry.number}", name)) or [head[0] for head in entry.heads]
        words = [Word(word, self.form(word)) for word in dict.fromkeys(native)]
        genders = GENDER.findall(entry.label)
        if len(words) > 1 and len(words) == len(genders) == len(set(genders)) and "adj" not in entry.label:
            ends = [word.form[-1] for word in words]
            if (len({stem(word.form) for word in words}) == 1 and set(ends) != {"i", "ī"}
                    and all(gender in FITS.get(unicodedata.normalize("NFC", end), "mfn") for end, gender in zip(ends, genders))):
                for word, gender in zip(words, genders):
                    word.gender = gender
        return words

    def gloss(self, entry: book.Entry, article: str, label: wording.Label) -> tuple[str, list[str], list[str]]:
        """The meanings with their numbers, the notes on them, and the tags of labels that stand before one meaning."""
        meanings, notes, tags = [], [], []
        for sense in entry.senses:
            where = f"({sense.number}) " if sense.number and len(entry.senses) > 1 else ""
            own, read = wording.label(sense.label), wording.english(sense.meaning, self.citations)
            tags += own.tags
            meaning, remark = read.meaning or own.unread, self.remarks.get((article, sense.number))
            if remark:
                meaning = remark["Meaning"] or meaning
                notes += [where + remark["Note"]] if remark["Note"] else []
            notes += [f"{where}meaning from {read.whose}"] if read.whose else []
            notes += [where + read.note] if read.note else []
            notes += [where + note for note in own.notes]
            if meaning:
                mark = "(Mahānubhāva) " if own.sect and not label.sect else ""
                mark += "(figuratively) " if own.figurative and not label.figurative and not meaning.startswith("(figuratively)") else ""
                meanings.append((sense.number, mark + meaning))
        if len(alike := {text for _, text in meanings}) < 2:   # also "1 adv. inside; 2 postp. inside"
            return "".join(alike), notes, tags
        return "; ".join(f"({number or at}) {text}" for at, (number, text) in enumerate(meanings, 1)), notes, tags

    def read(self, entry: book.Entry, inner: int = 0) -> Record:
        article = f"{entry.page}.{entry.number}"
        label = wording.label(entry.label)
        gloss, notes, tags = self.gloss(entry, f"{article}:i{inner}" if inner else article, label)
        tags = list(dict.fromkeys([*label.tags, *tags]))
        if inner:
            tags = ["multiword-expression", *(tag for tag in tags if tag not in ("multiword-expression", "noun", "m", "f", "n"))]
        elif "multiword-expression" in tags:
            tags = [tag for tag in tags if tag != "multiword-expression"] + ["multiword-expression"]
        if label.figurative and gloss:
            gloss = f"(figuratively) {gloss}"
        notes = [*label.notes, *notes]
        if label.sect:
            notes.insert(0, "a technical term of the Mahānubhāvas")
        record = Record(entry.key + (f":i{inner}" if inner else ""), self.words(entry, str(inner or "")), tags, gloss,
                        notes, entry.origin, origin.read(entry.origin), label.see, label.form_of)
        record.idioms = [self.read(idiom, at) for at, idiom in enumerate(entry.idioms, 1)]
        return record

    def records(self, path: Path):
        for page, source in book.pages(path):
            for entry in book.articles(page, source.decode("utf-8"), self.repairs):
                yield self.read(entry)
