"""The scorer: which old word does this word go back to, and how sure is that?

Every known word that looks and means the same votes for the entry it stands under, and so does the entry itself if the
word equals its headword or what the headword would have become by the sound changes of the language. The votes of an
entry, divided by all votes, are its probability P. Words without an origin vote too: where one of them fits better than
all words of the best entry, the word probably belongs to them, and P goes down.

The weights below were set by hand on 31 December 2026 and have been tested since, see README.md."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Callable, NamedTuple

from .endings import is_verb, noun_stems, verb_stems
from .lexicon import Lexicon, Word
from .meanings import Meanings
from .sounds import broad, narrow, stem

# How much a vote counts by the form of the known word.
SAME_FORM, SAME_KEY, SAME_BUT_ENDING, SAME_VERB_STEM = 1.0, .55, .4, .8
OTHER_WORD_CLASS = .35  # a verb for a noun or the other way round
# ... by its language: the same, a neighbour, any other Indo-Aryan one
SAME_LANGUAGE, NEIGHBOUR, FAR = 1.0, .8, .45
CENTRAL = {"W. Hindi", "E. Hindi", "Bihari", "Rajasthanic", "Early NIA", "Halbic"}
DERIVED = .8  # a word that is only formed from a word of the entry
# ... and by its meaning: exp(9 (similarity - .9)), full from a similarity of .9 on.
SHARPNESS, ENOUGH = 9.0, .9
# The vote of an entry itself: its headword, and the forms expected from it in the language of the word.
HEADWORD, HEADWORD_KEY = .45, .15
EXPECTED, EXPECTED_KEY, WITH_ENDING = .25, .1, .6
UNKNOWN_MEANING = .35  # the similarity taken for an entry without a meaning
AGAIN = .55  # the second vote of an entry counts this much, the third its square, and so on
NOTHING = .012  # the vote for "none of these"
MARGIN, SLOPE = .12, .035  # how much better an open word has to fit before P goes down


class Vote(NamedTuple):
    weight: float
    fit: float  # of the form
    likeness: float  # of the meaning
    word: Word


class Result(NamedTuple):
    families: list[tuple[float, list[str]]]  # (P, entries that belong together), the best first
    votes: dict[str, list[Vote]]  # by entry, the strongest first
    open_words: list[Vote]  # without an origin, the closest in meaning first


class Scorer:
    def __init__(self, lexicon: Lexicon, meanings: Meanings, expected: Callable[[str], dict] = lambda language: {}):
        self.lexicon = lexicon
        self.meanings = meanings
        self.expected = expected

    def fits(self, language: str, form: str, verb: bool) -> dict[int, float]:
        """The known words that look like this one, and how well their forms fit."""
        words, key, short, exact = self.lexicon, broad(form), stem(form), narrow(form)
        fits: dict[int, float] = {}
        for n in words.by_broad.get(key, ()):
            fits[n] = SAME_FORM if words.words[n].narrow == exact else SAME_KEY
        if verb:
            for root in verb_stems(form, language):
                for n in words.by_verb.get(root, ()):
                    fits.setdefault(n, SAME_VERB_STEM)
        else:
            for n in [*(words.by_broad.get(short, ()) if short != key else ()), *words.by_stem.get(short, ())]:
                fits.setdefault(n, SAME_BUT_ENDING)
            for rank, other in enumerate(noun_stems(form)):
                for n in words.by_broad.get(other, ()):
                    fits.setdefault(n, .5 * .9 ** rank)
                for n in words.by_stem.get(other, ()):
                    fits.setdefault(n, .25 * .9 ** rank)
        return fits

    def near(self, one: str, other: str) -> float:
        if one == other:
            return SAME_LANGUAGE
        a, b = self.lexicon.clade.get(one), self.lexicon.clade.get(other)
        return NEIGHBOUR if a == b or a in CENTRAL and b in CENTRAL else FAR

    def prepare(self, words) -> None:
        """Compare many meanings at once, which is much faster; words are (language, form, gloss, verb)."""
        glosses = set()
        for language, form, gloss, verb in words:
            glosses.add(gloss)
            glosses.update(self.lexicon.words[n].gloss for n in self.fits(language, form, verb))
            entries = {*self.lexicon.entry_by_broad.get(broad(form), ()), *self.expected(language).get(broad(form), ())}
            glosses.update(self.lexicon.entries[entry].gloss for entry in entries)
        self.meanings.learn(glosses)

    def by_meaning(self, gloss: str, other: str, unknown: float = -1.0) -> tuple[float, float]:
        """(likeness, the share of a vote that it leaves)"""
        likeness = self.meanings.alike(gloss, other)
        likeness = unknown if likeness is None else likeness
        return likeness, math.exp(SHARPNESS * (min(likeness, ENOUGH) - ENOUGH))

    def score(self, language: str, form: str, gloss: str, verb: bool | None = None,
              hidden: Callable[[Word], bool] = lambda word: False,
              gone: Callable[[str], bool] = lambda entry: False) -> Result:
        """The probable origins of a word.

        For the accuracy test, `hidden` names known words that have no vote, and `gone` entries that have none."""
        lexicon = self.lexicon
        verb = is_verb(gloss) if verb is None else verb
        votes: dict[str, list[Vote]] = defaultdict(list)
        for n, fit in self.fits(language, form, verb).items():
            word = lexicon.words[n]
            if hidden(word):
                continue
            fit *= 1 if verb == word.verb else OTHER_WORD_CLASS
            likeness, share = self.by_meaning(gloss, word.gloss)
            weight = fit * share * self.near(language, word.language) * (DERIVED if word.kind == "derived" else 1)
            votes[word.origin].append(Vote(weight, fit, likeness, word))
        for of_entry in votes.values():
            of_entry.sort(key=lambda vote: -vote.weight)
        open_words = sorted(votes.pop("", []), key=lambda vote: -vote.likeness)

        share = {entry: self.together(of_entry) for entry, of_entry in votes.items()}
        for entry, weight in self.of_entries(language, form, gloss).items():
            if not gone(entry):
                share[entry] = share.get(entry, 0) + weight
        if not share:
            return Result([], votes, open_words)
        everything = sum(share.values()) + NOTHING
        ranked = sorted(share, key=lambda entry: (-share[entry], entry))[:12]
        best = ranked[0]
        linked = max([vote.likeness for vote in votes.get(best, ())] + [self.by_meaning(gloss, lexicon.entries[best].gloss)[0]])
        rival = max((vote.likeness for vote in open_words if vote.weight >= .02 or vote.fit >= .99), default=-1)
        belongs = 1 - 1 / (1 + math.exp(-(rival - linked - MARGIN) / SLOPE))

        families: list[list] = []
        for entry in ranked[:8]:
            p = share[entry] / everything * belongs
            for family in families:
                if lexicon.family(entry, family[1][0]):
                    family[0] += p
                    family[1].append(entry)
                    break
            else:
                families.append([p, [entry]])
        families.sort(key=lambda family: -family[0])
        return Result([(p, entries) for p, entries in families], dict(votes), open_words)

    @staticmethod
    def together(votes: list[Vote]) -> float:
        """One vote for each language and source, and each further one counts less."""
        best: dict[tuple[str, str], float] = {}
        for vote in votes:
            voter = (vote.word.language, vote.word.source)
            best[voter] = max(best.get(voter, 0), vote.weight)
        return sum(weight * AGAIN ** n for n, weight in enumerate(sorted(best.values(), reverse=True)))

    def of_entries(self, language: str, form: str, gloss: str) -> dict[str, float]:
        """The votes of the entries themselves."""
        key, exact = broad(form), narrow(form)
        out: dict[str, float] = {}
        for entry in self.lexicon.entry_by_broad.get(key, ()):
            forms, meaning, _ = self.lexicon.entries[entry]
            weight = HEADWORD if narrow(forms.split(",")[0]) == exact else HEADWORD_KEY
            out[entry] = weight * self.by_meaning(gloss, meaning, UNKNOWN_MEANING)[1]
        for entry, (expected, ending) in self.expected(language).get(key, {}).items():
            weight = (EXPECTED if narrow(expected) == exact else EXPECTED_KEY) * (WITH_ENDING if ending else 1)
            weight *= self.by_meaning(gloss, self.lexicon.entries[entry].gloss, UNKNOWN_MEANING)[1]
            out[entry] = max(out.get(entry, 0), weight)
        return out
