"""Whether two answers of one village that are spelled alike are one word or two.

A survey asks for a few hundred meanings, and a village can give the same answer twice. Either one
word has both meanings (Hindi kal 'yesterday; tomorrow', vo 'he; that') or two words sound alike
(Western Tamang ŋa 'five' and ŋa 'I'). The first kind is one entry; the second must be two, because
an entry has one origin.

`one_word` decides by the English. The answers are one word if their meanings agree, if they have a
word in common ("older sister", "younger sister"), or if `one_word_senses.txt` lists them together:
it holds the meanings that one word of these languages often has. Everything else is two words. That
errs on the safe side: two entries for one word can be joined later, while a false entry passes the
origin of 'mouth' on to 'I'.

A glossary that is arranged by its English words is another matter. Rajapurohit's has Shina kuṭyṓno
under "beat", "hammer", "knock", "pound" and "thrash". Its settings say `identity: one_word_except`
with the few homonyms it contains, and all other words that are spelled alike are one.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

SENSES = Path(__file__).resolve().parent / "one_word_senses.txt"
# Words that say nothing about the meaning: "he fell" and "he died" have only "he" in common.
GRAMMAR = set(
    "singular plural sg pl sl masc fem masculine feminine neuter m f n informal formal inclusive exclusive inf "
    "polite honorific 1st 2nd 3rd 1 2 3 1s 2s 3s 1p 2p 3p nom acc gen dat prox dist distal proximal "
    "verb noun adj adjective adv adverb imperative imp past present tr intr transitive intransitive".split()
)
EMPTY = GRAMMAR | set(
    "a an the to of in on at for with and or as by from up down out off away back into over not no so very "
    "be is are was were been am do does did done don t get gets got make makes made have has had cause become "
    "it its he she they them him her we us you i me my his their your our this that these those some "
    "someone something somebody sb sth one ones thing things oneself s person near far "
    "used kind type sort part piece small big large little other another same also etc e g "
    "suffix agreement case declension".split()
)


def plain(meaning: str) -> str:
    """A meaning without its remarks, article and "to": "To fly (bird)" is "fly", "don't fly!" too."""
    bare = re.sub(r"\([^()]*\)|\[[^][]*\]", " ", meaning)
    words = re.findall(r"[^\W_]+", (bare if re.search(r"\w", bare) else meaning).casefold())
    words = [word for word in words if word not in GRAMMAR] or words
    while len(words) > 1 and words[0] in {"to", "a", "an", "the", "be", "don", "t"}:
        words = words[1:]
    return " ".join(words)


def stem(word: str) -> str:
    """An English word without its ending, so that "wrinkled" agrees with "wrinkle"."""
    return re.sub(r"(?<=\w{3})(?:ness|ing|ed|es|ly|s|d|e)$", "", word)


@functools.cache
def senses() -> dict[str, frozenset[int]]:
    """The groups of `one_word_senses.txt` in which a meaning stands."""
    groups: dict[str, set[int]] = {}
    lines = SENSES.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(line for line in lines if line and not line.startswith("#")):
        for meaning in line.split(","):
            groups.setdefault(plain(meaning), set()).add(number)
    return {meaning: frozenset(numbers) for meaning, numbers in groups.items()}


@functools.cache
def parts(gloss: str) -> tuple[frozenset[str], frozenset[str], frozenset[int]]:
    """(the meanings a gloss lists, the words that carry them, their groups of senses)"""
    bare = re.sub(r"\([^()]*\)|\[[^][]*\]", " ", gloss)
    meanings = {plain(piece) for piece in re.split(r"[;,/|!]|\bor\b", bare)} | {plain(gloss)}
    meanings.discard("")
    words = {stem(word) for meaning in meanings for word in meaning.split() if word not in EMPTY}
    groups = {number for meaning in meanings for number in senses().get(meaning, ())}
    return frozenset(meanings), frozenset(words), frozenset(groups)


def one_word(gloss: str, other: str) -> bool:
    """Whether two answers that are spelled alike can be one word with both meanings."""
    return any(mine & theirs for mine, theirs in zip(parts(gloss), parts(other)))


def words(glosses: list[str], homonyms: list[list[str]] | None = None) -> list[list[int]]:
    """Which of some answers that are spelled alike belong together: their places, word by word.

    Answers that have nothing in common are still one word if a third answer joins them: "younger
    brother" and "short" through "small". An answer without a meaning goes with the first word.
    ``homonyms`` are the exceptions of a source in which all answers that are spelled alike are one
    word otherwise. Each of them lists meanings that belong to different words.
    """
    if homonyms is not None:
        different = [{plain(meaning) for meaning in line} for line in homonyms]

    def belongs(gloss: str, word: list[int]) -> bool:
        if homonyms is None:
            return any(one_word(glosses[place], gloss) for place in word)
        mine, theirs = parts(gloss)[0], frozenset().union(*(parts(glosses[place])[0] for place in word))
        return bool(mine & theirs) or not any(line & mine and line & theirs for line in different)

    found: list[list[int]] = []
    for place, gloss in enumerate(glosses):
        if not parts(gloss)[0]:
            continue
        joined = [word for word in found if belongs(gloss, word)]
        if homonyms is not None:
            joined = joined[:1]
        found = [word for word in found if word not in joined]
        found.append(sorted([place, *(other for word in joined for other in word)]))
        found.sort()
    nameless = [place for place, gloss in enumerate(glosses) if not parts(gloss)[0]]
    if nameless:
        found = [sorted([*(found[0] if found else []), *nameless]), *found[1:]]
    return sorted(found)
