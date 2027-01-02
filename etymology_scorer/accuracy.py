"""How often is the scorer right?  Words whose origin is known are hidden and scored again.

Every word that Turner prints stands under an entry that he chose. Some of them are drawn for each language, and each is
scored in three ways:

    known from a book     only what Turner himself lists for the language may not vote, other books of it may
    new to the language   no word of its language that stands under the same entry may vote
    entry taken away      as if Turner lacked the word: neither its entry nor the ten on each side of it, where most of
                          its relatives stand, may be the answer, so that every answer is wrong

Two other kinds of words are drawn as well:

    learned word          one taken from a Sanskrit word that Turner lacks, scored as new to the language
    loan from elsewhere   a Persian, Arabic, English, Portuguese or Turkish word, scored as if only Turner's entries
                          were known, so that every answer is wrong

An answer is right if it is the entry, one formed from it, or another entry where Turner lists the same word of that
language with the same meaning. He does so with many words: Hindi dāt 'gift' stands under 6140 and 6259."""
from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Callable, NamedTuple

from . import loans
from .lexicon import OLD, Lexicon, Word, rows
from .meanings import senses
from .scorer import Scorer

TURNER = "CDIAL"
LANGUAGES = ("H", "P", "N", "B", "Or", "A", "G", "M")
ELSEWHERE = ("Pers", "Ar", "Eng", "Port", "Tr")
KNOWN = ("known from a book", "new to the language", "learned word")
UNKNOWN = ("entry taken away", "loan from elsewhere")
BANDS = (.9, .75, .5, .25, 0.0)
# Dictionaries that print themselves whether a word is a loan, or whose mark of Sanskrit words says so.
MARKED = ("turner1931", "sen1971bengali", "molesworth1857")


class Answer(NamedTuple):
    language: str
    p: float
    right: bool
    listed: bool  # the right entry is among the answers


def draw(words: list[Word], size: int) -> list[Word]:
    """Different words, and always the same ones for the same tables."""
    words = sorted({(word.narrow, word.origin): word for word in sorted(words, key=lambda word: word.id)}.values(),
                   key=lambda word: word.id)
    return random.Random(0).sample(words, min(size, len(words)))


def homes(lexicon: Lexicon, language: str, words: list[Word]) -> dict[str, set[str]]:
    """The entries under which Turner lists each of these words, or one spelled like it with the same meaning."""
    spelled = defaultdict(list)
    for word in lexicon.words:
        if word.language == language and word.source == TURNER and word.origin:
            spelled[word.narrow].append(word)
    return {word.id: {word.origin} | {same.origin for same in spelled[word.narrow]
                                      if set(senses(word.gloss)) & set(senses(same.gloss))} for word in words}


def number(entry: str) -> int | None:
    found = re.match(r"\d+", entry)
    return int(found.group()) if found else None


def near(entry: str, home: str) -> bool:
    """Turner's entries stand in the order of the alphabet, so relatives are mostly neighbours."""
    one, other = number(entry), number(home)
    return one is not None and other is not None and abs(one - other) <= 10


def answers(scorer: Scorer, languages=LANGUAGES, size: int = 250) -> dict[str, list[Answer]]:
    lexicon = scorer.lexicon
    out: dict[str, list[Answer]] = {way: [] for way in KNOWN + UNKNOWN}

    def ask(way: str, word: Word, hidden: Callable[[Word], bool], gone: Callable[[str], bool],
            right: Callable[[str], bool]) -> None:
        families = scorer.score(word.language, word.form, word.gloss, word.verb,
                                lambda other: other.id == word.id or hidden(other), gone).families
        found = [any(map(right, entries)) for _, entries in families]
        out[way].append(Answer(word.language, families[0][0] if families else 0, bool(found) and found[0], any(found)))

    nothing = lambda _: False
    later = lambda entry: lexicon.entries[entry].language != OLD
    for language in languages:
        mine = [word for word in lexicon.words if word.language == language and word.origin and word.gloss]
        listed = draw([word for word in mine if word.source == TURNER and word.kind != "derived"
                       and lexicon.entries[word.origin].language == OLD], size)
        learned = draw([word for word in mine if lexicon.entries[word.origin].language == "Sk" and word.kind == "borrowed"],
                       size)
        foreign = draw([word for word in mine if lexicon.entries[word.origin].language in ELSEWHERE], size)
        scorer.prepare([(language, word.form, word.gloss, word.verb) for word in listed + learned + foreign])
        listed_at = homes(lexicon, language, listed)
        for word in listed:
            at = listed_at[word.id]
            right = lambda entry: any(lexicon.family(entry, home) for home in at)
            of_language = lambda other: other.language == language and bool(other.origin) and right(other.origin)
            ask("known from a book", word, lambda other: other.source == TURNER and of_language(other), nothing, right)
            ask("new to the language", word, of_language, nothing, right)
            gone = lambda entry: any(lexicon.family(entry, home) or near(entry, home) for home in at)
            ask("entry taken away", word, lambda other: bool(other.origin) and gone(other.origin), gone, nothing)
        for word in learned:
            right = lambda entry: lexicon.family(entry, word.origin)
            ask("learned word", word, lambda other: other.language == language and bool(other.origin) and right(other.origin),
                nothing, right)
        for word in foreign:
            ask("loan from elsewhere", word, lambda other: bool(other.origin) and later(other.origin), later, nothing)
    return out


def of_loans(tables: Path, lexicon: Lexicon) -> dict[str, dict[tuple[str, str], int]]:
    """For each dictionary with marks: (what it says, what the sounds say) -> words."""
    known = {word.id: word for word in lexicon.words if word.source in MARKED and word.origin}
    out: dict[str, dict[tuple[str, str], int]] = {source: defaultdict(int) for source in MARKED}
    for edge in rows(tables / "edges.csv"):
        word = known.get(edge["Child_ID"])
        # A link without a source of its own is the dictionary's.
        if word and edge["Rank"] == "1" and edge["Kind"] in ("reflex", "borrowed") and not edge["Source"]:
            if edge["Parent_ID"] == word.origin and lexicon.entries[word.origin].language == OLD:
                says = "borrowed" if edge["Kind"] == "borrowed" else "inherited"
                out[word.source][says, loans.judge(lexicon.entries[word.origin].form, word.form, word.verb).kind] += 1
    return out


def share(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "–"


def table(head: list[str], lines: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(cells) + " |" for cells in [head, ["---"] * len(head), *lines])


def report(found: dict[str, list[Answer]], marks: dict[str, dict[tuple[str, str], int]]) -> str:
    """The results as they stand in README.md."""
    def right(of: list[Answer]) -> str:
        return share(sum(answer.right for answer in of), len(of))

    bands = []
    for low, high in zip(BANDS, (2.0, *BANDS)):
        name = f"{low:.2f} and more" if high > 1 else f"{low:.2f} to {high:.2f}" if low else f"below {high:.2f}"
        within = [[answer for answer in found[way] if low <= answer.p < high] for way in KNOWN]
        bands.append([name, *(cell for of in within for cell in (f"{len(of):,}", right(of)))])
    languages = dict.fromkeys(answer.language for answer in found[KNOWN[0]])
    decided = {source: {pair: n for pair, n in pairs.items() if pair[1] in ("borrowed", "inherited")}
               for source, pairs in marks.items()}
    return "\n\n".join([
        table(["a word with an origin", "words", "right entry first", "right entry listed"],
              [[way, f"{len(found[way]):,}", right(found[way]),
                share(sum(answer.listed for answer in found[way]), len(found[way]))] for way in KNOWN]),
        table(["P", *(cell for way in KNOWN for cell in (f"{way}: words", "right"))], bands),
        table(["a word without one", "words", *(f"wrong answer with P from {low}" for low in BANDS[:3])],
              [[way, f"{len(found[way]):,}", *(share(sum(answer.p >= low for answer in found[way]), len(found[way]))
                                              for low in BANDS[:3])] for way in UNKNOWN]),
        table(["right entry first", *languages],
              [[way, *(right([answer for answer in found[way] if answer.language == language]) for language in languages)]
               for way in KNOWN]),
        table(["loan or inherited", "words", "decided", "as the dictionary says"],
              [[source, f"{sum(marks[source].values()):,}", f"{sum(of.values()):,}",
                share(sum(n for (says, sounds), n in of.items() if says == sounds), sum(of.values()))]
               for source, of in decided.items()]),
    ])
