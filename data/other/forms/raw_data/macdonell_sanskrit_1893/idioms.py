"""Idioms and examples: what the book prints beside a word to show how it is used, ‹-ṃ kṛ, raise the voice› under ukti.

They are no words of their own. Each becomes a line in the entry text of the word under which it stands."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from lexicon import Entry, Lexicon
from spelling import bare, nfc, solid
from words import Word

HERE = Path(__file__).parent
ENDING = re.compile(r"-([a-zāīūṛḷṅñṭḍṇśṣṃḥ\u0300-\u0304-]+)(?= |$)")
VOWELS = "aāiīuūṛeo"
# a meaning that is cut off or only tells how a word is used: such an idiom needs its article beside it
NOT_CLEAR = re.compile(r"(?:^|[ ;,(-])(?:or|and|with|preceding|following|that is|etc|the|a|of|to)$|…|^[-=(,]|[-,]$|negative|interrogative|sometimes|verse|followed|emph|[Ii]ndef|clause|often|relative|used")


def by_hand() -> dict[tuple[str, str], str]:
    with open(HERE / "idioms.csv", encoding="utf-8", newline="") as f:
        return {(r["Article"], r["Form"]): r["Text"] for r in csv.DictReader(f)}


def inflected(word: str, ending: str) -> str:
    """The word with an ending: ukti and ‹-ṃ› give uktiṃ, sama-tā and ‹-tāṃ› samatāṃ, vaśa and ‹-e› vaśe."""
    ending = ending.replace("-", "")
    if word.endswith("m") and ending in ("m", "ṃ") or word.endswith("tas") and ending in ("taḥ", "to"):   # cira-m and ‹-ṃ kṛ›
        return word[:-len(ending)] + ending if ending != "to" else word[:-3] + ending
    for n in range(min(len(word), len(ending)), 1, -1):        # letters that the ending repeats: ‹-tāṃ› after -tā
        if word.endswith(ending[:n]):
            return word[:-n] + ending
    if ending[0] in VOWELS and word[-1] in VOWELS:
        return word[:-1] + ending
    return word + ending


def written(head: str, form: str) -> tuple[str, bool]:
    """An idiom with the headword in full, and whether the headword is in it."""
    head = nfc(solid(head)).strip("-")
    text = nfc(form)
    whole = ENDING.sub(lambda m: inflected(bare(head), m[1]), text, count=1) if text.startswith("-") else text
    if "—" in whole and not bare(solid(whole)).count(bare(head)):
        whole = whole.replace("—", head)
    whole = re.sub(r"(?<=\w)[-‿](?=\w)", lambda m: "" if m[0] == "-" else "‿", whole)
    stem = bare(head)[:-1] if bare(head)[-1] in VOWELS and len(head) > 2 else bare(head)
    return whole, stem in bare(whole)


class Idioms:
    def __init__(self, lexicon: Lexicon):
        own = by_hand()
        self.used: set[tuple[str, str]] = set()
        self.lines: list[tuple[Entry, int, str]] = []          # the word under which it stands, page, text
        self.left_out: list[tuple[str, str, str]] = []
        of_word = {id(e.word): e for e in lexicon.entries if e.word is not None}
        entry, covered = None, lexicon.covered
        for w in lexicon.words:
            if entry is not None and entry.article is not w.article:
                entry = None
            if id(w) in of_word:
                entry = of_word[id(w)]
            if w.kind not in ("phrase", "whole", "with"):
                continue
            at = (w.article.number, w.form)
            text = self.line(lexicon, w, entry) if (w.article.number, w.place) not in covered else ""
            if at in own:
                self.used.add(at)
                text = own[at].strip("-")
            if text and entry is not None:
                self.lines.append((entry, w.page, text))
            else:
                self.left_out.append((*at, "a form of a verb" if (w.article.number, w.place) in covered else "no meaning beside it"))
        idle = own.keys() - self.used
        assert not idle, f"idioms.csv names idioms that are not there: {sorted(idle)}"

    @staticmethod
    def line(lexicon: Lexicon, w: Word, entry: Entry | None) -> str:
        senses = lexicon.meanings.of(w).senses
        if not senses or entry is None:
            return ""
        from gloss import written_out
        gloss = written_out(senses, False)
        form, complete = written(entry.form, w.form)
        if w.kind != "phrase" or not complete or " " not in form or NOT_CLEAR.search(gloss) or re.search("[—=,]", form):
            return ""
        return f"*{form}* ‘{gloss}’"
