"""The dictionary as a list of records: every saved article, corrected, parsed and with clean spellings."""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import scripts
import spelling
from extract import corrected
from parse import Article, Head, plain, read_article

HERE = Path(__file__).resolve().parent

# letters before a headword that DSAL mistyped (the scan has H, S, "A P" …)
LETTERS = {"K": "H", "s": "S", "AP": "A P", "AH": "A H"}

# headwords that Platts prints in the scripts alone; the roman form is read from the Devanagari
UNPRINTED = {(65, 14): "ukaṭ", (143, 1): "bar", (322, 38): "taṛpānā", (323, 28): "tis", (984, 2): "mām"}


@dataclass
class Spelling:
    form: str                       # Platts's roman spelling, cleaned
    deva: list[str] = field(default_factory=list)
    arab: list[str] = field(default_factory=list)
    remark: str = ""                # "vulg", "and H", "(dialec.)" … as printed before it
    word_class: str = ""            # if it is not that of the first spelling: "X, s.m., or Y, s.f."
    profile: str = ""               # the sound profile that reads it rightly
    origin: str = ""                # of a second form of a compound, how its parts are joined
    joint: str = ""                 # of a form in an article: "compound", "multiword-expression", or "" for the headword again


@dataclass(eq=False)
class Record:
    """One article, with what the importer decides about it."""

    index: int
    article: Article
    raw: str
    fixes: list[dict]
    page: int                       # printed page of the headword
    letters: str                    # language letters: "H", "A P"
    spellings: list[Spelling]
    changes: list[dict] = field(default_factory=list)      # corrected headword spellings
    part: str = ""                  # "b", "c": an article that DSAL runs together with the one before it

    @property
    def key(self) -> str:
        return self.article.key + (f":{self.part}" if self.part else "")

    @property
    def form(self) -> str:
        return self.spellings[0].form

    @property
    def label(self) -> str:
        return f"{self.article.page}/{self.article.number}{self.part}"


def correct_heads(article: Article, fixes: list[dict]) -> None:
    """Apply the headword corrections of one article; each of them must fit."""
    heads = article.heads + article.own.heads + article.shared.heads
    for fix in fixes:
        old, new, used = fix["DSAL"], fix["Corrected"], False
        for head in heads:
            if fix["Field"] == "roman" and head.roman == old:
                head.roman, used = new, True
            elif fix["Field"] == "devanagari" and old in head.deva:
                head.deva, used = [new if d == old else d for d in head.deva], True
            elif fix["Field"] == "arabic" and old in head.arab:
                head.arab, used = [new if d == old else d for d in head.arab], True
            elif fix["Field"] == "arabic" and " ".join(head.arab) == old:
                head.arab, used = [new], True
        if not used:
            raise ValueError(f"p. {article.page}, entry {article.number}: headword correction does not fit: {fix}")


def in_pieces(head: Head) -> bool:
    """Whether DSAL typed one Devanagari spelling as two: ``मनी`` and ``थनी`` for manī-thanī."""
    said = scripts.roman_key(head.roman)
    apart = [scripts.distance(scripts.deva_key(piece), said) for piece in head.deva]
    return len(apart) > 1 and scripts.distance(scripts.deva_key("".join(head.deva)), said) < min(apart)


def spellings(article: Article) -> list[Spelling]:
    """The headword's spellings, one per roman form, with the scripts printed for each."""
    heads: list[Head] = article.heads + article.own.heads + article.shared.heads
    if (article.page, article.number) in UNPRINTED:
        heads[0].roman = UNPRINTED[article.page, article.number]
    if heads and not heads[0].roman and any(h.roman for h in heads):
        # the roman form of a few articles stands after the brace; the script before it
        first = next(h for h in heads if h.roman)
        first.arab = heads[0].arab + first.arab
        first.deva = heads[0].deva + first.deva
        heads = [h for h in heads if h.roman]
    out: list[Spelling] = []
    for head in heads:
        form = spelling.roman(head.roman)
        if not form or len(form) == 1 and out:
            continue
        if in_pieces(head):
            head.deva = [" ".join(head.deva)]
        same = next((s for s in out if s.form == form), None)
        if same is None:
            same = Spelling(form, remark=head.remark.strip(" ,"))
            out.append(same)
        same.deva += [d for d in map(spelling.devanagari, head.deva) if d and d not in same.deva]
        same.arab += [a for a in [" ".join(head.arab)] if a and a not in same.arab]
    return out


def load(folder: Path = HERE) -> list[Record]:
    heads = defaultdict(list)
    with (folder / "headword_corrections.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            heads[int(row["Page"]), int(row["Entry"])].append(row)
    with (folder / "letter_corrections.csv").open(encoding="utf-8", newline="") as handle:
        wrong = {(int(row["Page"]), int(row["Entry"])): row for row in csv.DictReader(handle)}
    out = []
    for page, number, part, raw, html, fixes in corrected(folder / "corrections.csv", folder / "word_corrections.csv"):
        article = read_article(page, number, html)
        changes = heads.pop((page, number), [])
        correct_heads(article, changes)
        breaks = re.findall(r'<pb n="(\d+)"', html)
        letters = re.sub(r"\s*(?:&|or)\s*|\s+", " ", LETTERS.get(article.label, article.label)).strip()
        fix = wrong.pop((page, number), None)
        if fix:
            if letters != fix["DSAL"]:
                raise ValueError(f"p. {page}, entry {number}: letter correction does not fit: {fix}")
            letters = fix["Corrected"]
            changes = [*changes, {"Field": "language letter", **{k: fix[k] for k in ("DSAL", "Corrected", "Reason")}}]
        out.append(Record(len(out), article, raw, fixes, int(breaks[0]) - 1 if breaks else page,
                          letters, spellings(article), changes, part))
    if heads or wrong:
        raise ValueError(f"headword corrections for articles that do not exist: {sorted([*heads, *wrong])[:5]}")
    return out


def _shape(text: str) -> str:
    return re.sub(r"[\s\-ʼ.]", "", spelling.nfc(text.casefold()))


def groups(records: list[Record]) -> list[list[Record]]:
    """Records that a brace joins before one text: each of them lists the others as equivalents."""
    def shapes(heads):
        return ({_shape(h.roman) for h in heads if h.roman} | {_shape(d) for h in heads for d in h.deva}
                | {_shape(" ".join(h.arab)) for h in heads if h.arab and not h.roman})

    parent = list(range(len(records)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    body = [re.sub(r"\W", "", plain(r.article.text)) + str(len(r.article.subs)) for r in records]
    own = [shapes(r.article.heads + r.article.own.heads + r.article.shared.heads)
           | {_shape(" ".join(h.arab)) for h in r.article.heads if h.arab} for r in records]
    for i, record in enumerate(records):
        for equivalent in record.article.equivalents:
            wanted = shapes(equivalent.heads)
            for j in range(max(0, i - 12), min(len(records), i + 13)):
                if j != i and wanted & own[j] and body[j] == body[i]:
                    parent[root(j)] = root(i)
    joined = defaultdict(list)
    for i, record in enumerate(records):
        joined[root(i)].append(record)
    return [members for members in joined.values() if len(members) > 1]
