"""The roman spelling of a Bengali word, in the letters that Turner uses for Bengali.

The letters are written as they are spelled (ś, ṣ, s; ī, i), but the script does not say everything:

* **Inherent vowels.** A consonant without a vowel sign has the vowel *a* or none. It is written where it is
  spoken: ঘর *ghar*, কঠিন *kaṭhin*, but নত *nata*, and পাগলা *pāglā*, but অগণনীয় *agaṇanīya*. The rules are in
  ``final_is_spoken`` and ``inner_is_spoken``. They ask for the word class (participles in *-ita* are adjectives), for
  the parts of a compound, and for whether the word is Sanskrit, because Sanskrit words keep the vowel between two
  syllables. ``sanskrit.txt`` lists the words for which that decides the spelling.
* **ব after another consonant** mostly doubles it and is written *v* (বিদ্বান *bidvān*), but it is a *b* after some
  letters and where it begins the second part of a compound (জগদ্বন্ধু *jagadbandhu*).
* **অ্যা, য-ফলা + আ** are written *ä* and *yā*; ওয়া is *oyā*.

``recorded.csv`` has the spelling that a recorded pronunciation gives, also for the longer words that begin with the
word. ``spelling.csv`` has the decisions made by hand: ``roman`` the whole spelling, ``parts`` where a word is divided (the
word without a stroke is no compound), ``final`` whether its last vowel is spoken, ``native`` that a participle or
comparative is not formed as in Sanskrit, ``phrase`` the spelling of a word or of a few words inside phrases (হল *hala*
'became', but the headword *hal* 'plough').
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Collection
from functools import lru_cache
from pathlib import Path

from letters import CONSONANTS, INHERENT, Unit, compose, script, units

HERE = Path(__file__).parent
TILDE = "\u0303"
YA = "\u09df"


def words(text: str) -> set[str]:
    return set(compose(text).split())


def read_decisions() -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {"final": {}, "native": {}, "parts": {}, "phrase": {}, "roman": {}}
    with (HERE / "spelling.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[row["kind"]][compose(row["word"])] = compose(row["value"])
    return out


DECIDED = read_decisions()
with (HERE / "recorded.csv").open(encoding="utf-8", newline="") as _handle:
    RECORDED = {compose(row["word"]): row["roman"] for row in csv.DictReader(_handle)}
SANSKRIT = words((HERE / "sanskrit.txt").read_text(encoding="utf-8"))

# short words whose last vowel is spoken, or silent, although the rules say otherwise
SPOKEN = words("ঘন কত তত যত এত অত শত মত নত রত গত হত মৃত যেন কেন হেন তেন নব মম তব সম শুভ ধ্রুব বড় ছোট ভাল মেজ সেজ ন মাহ সতত অথচ")
SILENT = words("শাহ বাদশাহ গুনাহ আল্লাহ তোবাহ আষাঢ় রাঢ় শীত অতীত বিপরীত উচিত অদ্ভুত প্রস্তুত শ্বেত গীত সংগীত সঙ্গীত ঋণ সমেত")
FIRST_PARTS = words("উপ অপ অব অভি অনু সু কু স্ব নব সম চির শত মহা")     # they keep their last vowel in a compound
# The emphatic -i joins a word that ends in a consonant (ekhan-i). Other words in -ই keep the vowel before it (sātai).
EMPHATIC = words("অমনই একই এখনই কেবলই তখনই তেমনই যখনই যেমনই দুজনই")
NO_GLIDE = words("ঘোড়সওয়ার")

# ব is heard after these letters, and at the beginning of the second part of a compound
B_AFTER = set(compose("ম ব র গ ঘ ড় ঢ়").split())
B_HEARD = re.compile(compose(
    "উদ্ব|[ুোঔ]দ্ব(?=েগ|িগ্ন|াহ|ায়ী|াস্তু|োধ|র্ত|ৃত্ত|েল|ন্ধ|ম)|(?:জগ|তড়ি|বিদ্যু|ভবিষ্য|সুহৃ|ঈষ|কুমু|পশ্চা)দ্ব|বুদ্ব(?=ুদ)"
    "|^অ?(?:স|ত|এত|সদস)দ্ব|হরিদ্ব(?=র্ণ)|বাল্ব"
))

# These words with r̥ keep their last vowel at the end of a compound too
OPEN_AFTER_R = tuple(compose("মৃগ তৃণ নৃপ বৃক বৃষ কৃশ").split())


# ---------------------------------------------------------------- where a word is divided

def by_hand(word: str) -> tuple[int, ...] | None:
    """The last units of the parts of a word whose division is given by hand."""
    division = DECIDED["parts"].get(word)
    if not division:
        return None
    ends, n = [], 0
    for part in division.split("|")[:-1]:
        n += len(units(part))
        ends.append(n - 1)
    return tuple(ends)


def doubled(word: str) -> int | None:
    """The last unit of the first half of a doubled word: *cak-mak*, *kaṭ-maṭ*, *bak-bak-āni*."""
    parts = units(word)
    for half in range(2, len(parts) // 2 + 1):
        one, two = parts[:half], parts[half:2 * half]
        if len(one[0].onset) != 1 or len(two[0].onset) > 1:
            continue
        if any(x.onset != y.onset for x, y in zip(one[1:], two[1:])) or any(x.signs != y.signs for x, y in zip(one, two)):
            continue
        if all(x.vowel == y.vowel or k == 0 and y.vowel == "ā" for k, (x, y) in enumerate(zip(one[:-1], two[:-1]))):
            return half - 1
    return None


# ---------------------------------------------------------------- inherent vowels

def is_degree(parts: list[Unit]) -> bool:
    """A comparative, a superlative or an ordinal in *-tara*, *-tama* (*dūratama*, *br̥hattara*), but not *kātar*, *uttar*."""
    if len(parts) < 4 or parts[-1].onset not in (["র"], ["ম"]) or parts[-1].vowel not in (INHERENT, "a") or parts[-1].signs:
        return False
    if parts[-2].vowel != INHERENT:
        return False
    if parts[-2].onset == ["ত"]:
        return parts[-3].vowel not in ("ā", "e")
    return parts[-2].onset == ["ত", "ত"] and parts[-3].vowel == INHERENT


def final_is_spoken(parts: list[Unit], word: str, sanskrit: bool, adjective: bool | None) -> bool:
    if word in DECIDED["final"]:
        return DECIDED["final"][word] == "spoken"
    if word.endswith(("ব্রত", "প্রভ", "চ্যুত")) or word in SPOKEN:
        return True
    if word in SILENT:
        return False
    last = parts[-1]
    if len(parts) == 1 or last.signs or len(last.onset) > 1:                    # na; duḥkha; śabda
        return True
    before, letter = parts[-2], CONSONANTS[last.onset[0]]
    if before.vowel is None or before.signs.strip("ঁ") or letter in ("h", "ṛh"):       # baṁśa; bibāha, gāṛha
        return True
    if before.vowel == "r̥" and before.onset and (letter == "t" or len(parts) == 2 or word.endswith(OPEN_AFTER_R)):
        return True                                                             # kr̥ta, tr̥ṇa; but sadr̥ś, paitr̥k, masr̥ṇ
    if before.vowel in ("ai", "au") and sanskrit:                               # śaiba
        return True
    if letter == "y" and before.vowel in ("i", "ī", "e") or adjective and is_degree(parts):           # priya; dūratama
        return True
    if letter == "t":                                                                       # participles: calita, bhūta
        if adjective:
            return (before.vowel in ("i", "ī") or before.vowel == "ū" and before.onset == ["ভ"]
                    or sanskrit and before.vowel in ("ā", "u", "ū", "e", INHERENT))
        return adjective is None and sanskrit and before.vowel == "i"
    return False


def inner_is_spoken(parts: list[Unit], i: int, word: str, cuts: Collection[int], divided: bool, sanskrit: bool) -> bool:
    """Whether the inherent vowel of unit ``i``, which is not the last, is spoken. The vowels after it are decided."""
    this, after = parts[i], parts[i + 1]
    starts = i == 0 or i - 1 in cuts                                            # the first vowel of a word or a part
    if not starts and i + 2 < len(parts) and word not in NO_GLIDE:              # ওয় is the sound w: kotoyāl
        if (after.onset, after.vowel) == ([], "o") and (parts[i + 2].onset, parts[i + 2].vowel) == ([YA], "ā"):
            return False
    if starts or after.onset in (["ন"], ["ণ"]) and after.vowel == "ī" and i + 2 < len(parts) and parts[i + 2].onset == [YA]:
        return True                                                             # the gerundives in -anīya: lobhanīya
    before = parts[i - 1]
    start = max((cut + 1 for cut in cuts if cut < i), default=0)
    part = "".join(script(units(word)[start:i + 1]))
    if divided and i in cuts:
        return part in FIRST_PARTS or part in SPOKEN
    if after.onset[:1] == ["হ"] and this.onset and CONSONANTS[this.onset[-1]] in ("k", "g", "c", "j", "ṭ", "ḍ", "t", "d", "p", "b", "ṛ"):
        return True                                                             # t(a)h is not th
    if len(this.onset) != 1 or this.signs or CONSONANTS[this.onset[0]] in ("h", "ṛh"):
        return True
    if not before.vowel or before.signs.strip("ঁ"):                             # after a cluster, ṁ or ḥ
        return True
    if i in cuts:
        if i == start or part in FIRST_PARTS or part in SPOKEN:
            return True
        short = i == start + 1 and parts[start].vowel in (INHERENT, "a")        # jala-, jana-, gaṇa-
        return sanskrit and (len(after.onset) > 1 or short or before.vowel == "r̥" and bool(before.onset))         # tr̥ṇa-, not r̥ṇ-
    return sanskrit or len(after.onset) != 1 or not after.vowel


def decide(word: str, sanskrit: bool, adjective: bool | None, cuts: Collection[int],
           alone: Callable[[str], dict[int, str]] | None = None) -> list[Unit]:
    """The units of a word with every inherent vowel decided: *a* or nothing."""
    parts = units(word)
    if not parts:
        return parts
    last, native = len(parts) - 1, word in DECIDED["native"]
    if adjective and word.endswith("িত") and last > 2 and not native:           # these participles are formed as in Sanskrit
        sanskrit = True
    if parts[last].vowel == INHERENT:
        parts[last].vowel = "a" if final_is_spoken(parts, word, sanskrit, adjective) else ""
    if adjective and not native and is_degree(parts):
        for unit in parts[last - 2:last]:
            unit.vowel = "a" if unit.vowel == INHERENT else unit.vowel
    division = by_hand(word)
    twice = doubled(word) if division is None and not sanskrit else None
    cuts = set(division if division is not None else cuts if twice is None else [twice])
    for i in range(last - 1, -1, -1):
        if parts[i].vowel == INHERENT:
            parts[i].vowel = "a" if inner_is_spoken(parts, i, word, cuts, division is not None, sanskrit) else ""
    if alone and cuts:
        spelled, start = units(word), 0
        for end in [*sorted(cuts), last]:
            for k, vowel in alone("".join(script(spelled[start:end + 1]))).items():
                if start + k < end and not sanskrit or start + k == end < last and vowel:         # āmlā-tantra; priya-jan
                    parts[start + k].vowel = vowel
            start = end + 1
    for i, vowel in recorded_beginning(word).items():
        parts[i].vowel = vowel
    return parts


# ---------------------------------------------------------------- writing

def b_is_heard(word: str) -> set[int]:
    """The units in which a ব after another consonant is a *b*."""
    pieces = list(script(units(word)))
    ends = [len("".join(pieces[:i + 1])) for i in range(len(pieces))]
    return {next(i for i, end in enumerate(ends) if end >= m.end()) for m in B_HEARD.finditer("".join(pieces))}


def write_onset(onset: list[str], heard: bool) -> str:
    out = ""
    for k, letter in enumerate(onset):
        if letter == "য" and k:
            out += "y"
        elif letter == "ব" and k and onset[k - 1] not in B_AFTER and not heard:
            out += "v"
        elif letter == "ন" and onset[k + 1:k + 2] and onset[k + 1] in "টঠডঢ":
            out += "ṇ"
        else:
            out += CONSONANTS[letter]
    return out


def write(parts: list[Unit], heard: Collection[int] = ()) -> str:
    out = ""
    for i, unit in enumerate(parts):
        if not unit.onset and unit.vowel is None:
            out += unit.signs
            continue
        vowel = {INHERENT: "a", None: ""}.get(unit.vowel, unit.vowel)
        for sign in unit.signs:
            if sign == "ঁ":
                vowel = (vowel or "a") + (TILDE if vowel != "r̥" else "")
            else:
                vowel += {"ং": "ṅ", "ঃ": "ḥ"}.get(sign, sign)
        out += write_onset(unit.onset, i in heard) + vowel
    return out


# ---------------------------------------------------------------- recorded pronunciations

def vowels_in(word: str, spelling: str) -> dict[int, str]:
    """{unit: "a" or ""}, the choice of inherent vowels after the first unit that gives a spelling; {} if there is none"""
    parts, heard = units(word), b_is_heard(word)
    open_ones = [i for i, unit in enumerate(parts) if unit.vowel == INHERENT and i]
    for choice in range(2 ** len(open_ones)):
        for bit, i in enumerate(open_ones):
            parts[i].vowel = "a" if choice >> bit & 1 else ""
        if write(parts, heard) == spelling:
            return {i: parts[i].vowel for i in open_ones}
    return {}


@lru_cache(None)
def recorded_beginning(word: str) -> dict[int, str]:
    """The vowels of the longest recorded word with which this word begins."""
    parts = units(word)
    if word in RECORDED:
        return vowels_in(word, RECORDED[word])
    for n in range(len(parts), 2, -1):
        end = parts[n - 1]
        if not end.onset:
            continue
        begins = "".join(script([*parts[:n - 1], Unit(end.onset, INHERENT, end.signs)]))
        if begins in RECORDED:                                                  # tulnā for tulnāmūlak
            return {i: vowel for i, vowel in vowels_in(begins, RECORDED[begins]).items() if i < n - 1 or begins == word}
    return {}


# ---------------------------------------------------------------- the whole word

def is_sanskrit(word: str) -> bool:
    return word in SANSKRIT


def roman(word: str, adjective: bool | None = None, cuts: Collection[int] = (), pronounced: str = "",
          is_headword: Callable[[str], bool] | None = None, like: tuple[str, Collection[int]] | None = None,
          sanskrit: bool | None = None, alone: Callable[[str], dict[int, str]] | None = None) -> str:
    """A Bengali word in roman letters.

    ``adjective`` is None where the word class is not known. ``cuts`` are the last units of the parts of a compound.
    ``pronounced`` is the spelling in the dictionary's own note on the pronunciation. ``is_headword`` tells whether a word
    without the clitic -ও or -ই is a word. ``like`` is the word of which this one is an inflected form, with its cuts: the
    vowels that they share are read in the same way. ``alone`` gives the vowels of a part of a compound where it is a word
    of the dictionary: its first part keeps the last vowel that is spoken in the word alone (*priya*, *priyajan*).
    """
    word = compose(word)
    if word in DECIDED["roman"]:
        return DECIDED["roman"][word]
    if sanskrit is None:
        sanskrit = is_sanskrit(word) or like is not None and is_sanskrit(like[0])
    if is_headword and (word.endswith("ও") or word in EMPHATIC) and word not in RECORDED and len(word) > 2:
        host = units(word[:-1])
        if is_headword(word[:-1]) and len(host) > 1 and host[-1].vowel == INHERENT:
            return roman(word[:-1], False, cuts, sanskrit=sanskrit, alone=alone) + ("o" if word.endswith("ও") else "i")
    parts, spelled = decide(word, sanskrit, adjective, cuts, alone), units(word)
    if like and word not in RECORDED:
        model, read = units(like[0]), decide(like[0], is_sanskrit(like[0]), None, like[1], alone)
        for i in range(1, min(len(model), len(spelled)) - 1):
            if model[i] != spelled[i]:
                break
            parts[i].vowel = read[i].vowel
    if pronounced and spelled[-1].onset and spelled[-1].vowel == INHERENT:
        parts[-1].vowel = "" if units(pronounced)[-1].vowel in (None, INHERENT) else "a"
    return write(parts, b_is_heard(word))
