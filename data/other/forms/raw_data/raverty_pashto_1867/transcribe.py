"""Raverty's romanisation read beside his Pashto spelling.

The romanisation is regular (``conversion/raverty-pashto.txt`` turns it into Jambu's letters), but
it leaves some things open that the Pashto word next to it settles:

* ژ and ږ are both printed *j͟z*;
* *æ* stands for ع and also for the vowel ə;
* the printer often forgot the line under a digraph (*bādshāh* beside بادشاه).

The hyphen divides syllables as well as words (*iḳ-līm*, *malak-ul-maut*); it is a word break only
where the Pashto spelling has a blank, and ``spaced`` writes a blank there too.

``phonemic`` aligns the two spellings letter by letter and returns the reading for the words where
that makes a difference; the importer writes it to the ``Phonemic`` column. All other words are
left to the sound profile.

``pair`` finds out which romanisation belongs to which spelling where an entry prints several
spellings first and their romanisations after them, and completes the ones that are shortened.
"""

from __future__ import annotations

import difflib
import itertools
import re
import unicodedata as ud
from functools import lru_cache

# Raverty's letters -> reading (the letters of the Phonemic column)
SEGMENTS = {
    "ṟṟṉ": "ɳ", "ṟṟ": "ɽ", "ṯṯ": "ʈ", "ḏḏ": "ɖ", "ṯs̱": "ʦ", "ṯẕ": "ʦ", "ḏẕ": "ʣ", "ḏs̱": "ʣ",
    "ḵ́ẖ": "x́", "ś̱ẖ": "ʂ", "s̱ẖ": "ʃ", "c̱ẖ": "ʧ", "ḵẖ": "x", "g̠ẖ": "ɣ", "j̱ẕ": "ʒ",
    "s̤": "s", "t̤": "t", "ṭ": "t", "z̤": "z", "ṣ": "s", "ẓ": "z", "ẕ": "z", "ḥ": "h", "ḳ": "q",
    "ṇ": "n", "a’h": "a", "æ’h": "ʿa", "a’ī": "aī", "aey": "ay", "ey": "e",
    **{c: c for c in "bptjdrzsfkglmnhy"}, "w": "v",
    "a": "a", "ā": "ā", "i": "i", "ī": "ī", "u": "u", "ū": "ū", "e": "e", "o": "o",
    "æ": "ə", "’": "", "-": "", " ": " ",
}
SEGMENTS = {ud.normalize("NFC", k): v for k, v in SEGMENTS.items()}
_ORDER = sorted(SEGMENTS, key=len, reverse=True)
VOWEL = {ud.normalize("NFC", v) for v in
         ("a", "ā", "i", "ī", "u", "ū", "e", "o", "a’h", "a’ī", "aey", "ey", "’", "-", " ")}
BREAK = ("’", "-", " ")

# Pashto letters -> the segments they may be read as (first = the regular one)
LETTERS = {
    "ب": "bp", "پ": "p", "ت": "t", "ټ": "ʈ", "ٿ": "ʈ", "ث": "s", "ج": "j", "چ": "ʧ",
    "څ": "ʦʣ", "ځ": "ʣʦ", "ح": "h", "خ": "x", "د": "d", "ډ": "ɖ", "ڐ": "ɖ", "ڈ": "ɖ", "ذ": "z",
    "ر": "r", "ړ": "ɽ", "ڙ": "ɽ", "ڑ": "ɽ", "ز": "z", "ژ": "ʒ", "ږ": "ʐ", "س": "s", "ش": "ʃ",
    "ښ": "ʂx", "ص": "s", "ض": "z", "ط": "t", "ظ": "z", "ع": "ʿ", "غ": "ɣ", "ف": "f", "ق": "q",
    "ک": "k", "ك": "k", "ګ": "g", "گ": "g", "ل": "l", "م": "m", "ن": "n", "ڼ": "ɳ", "ڻ": "ɳ",
    "\u064b": "n",                       # tanwin: ابداً abadaṇ
}
WEAK = set("اآإأٱئءؤوويیىېۍهةۀھہ")       # written or read with a vowel: may stay without a partner
# A letter that the romanisation writes plainly although the script has a special one.
# digraph without its line, or a letter without its dot -> the script's reading is taken
UNMARKED = {
    ("s", "h"): "ʃʂ", ("c", "h"): "ʧ", ("k", "h"): "x", ("g", "h"): "ɣ", ("t", "t"): "ʈ",
    ("d", "d"): "ɖ", ("r", "r"): "ɽ", ("t", "s"): "ʦ", ("d", "z"): "ʣ", ("d", "s"): "ʣ",
    ("j", "z"): "ʒʐ",
}
NEAR = {"t": "ʈ", "d": "ɖ", "r": "ɽɳ", "n": "ɳ", "k": "q", "g": "ʐ", "q": "k"}
# two Pashto letters that one segment (or two) can stand for
DOUBLE = {("ن", "ړ"): "ڼ", ("ج", "ز"): "جز"}


def nfc(text: str) -> str:
    return ud.normalize("NFC", text)


def segments(roman: str) -> list[str]:
    """Raverty's letters; an unknown character stands for itself."""
    return list(_segments(roman))


@lru_cache(maxsize=None)
def _segments(roman: str) -> tuple[str, ...]:
    text = nfc(roman)
    out, at = [], 0
    while at < len(text):
        for key in _ORDER:
            if text.startswith(key, at):
                # "ey" before a vowel is a vowel and a consonant
                if key in ("ey", "a’h", "æ’h") and _vowel_at(text, at + len(key)):
                    continue
                out.append(key)
                at += len(key)
                break
        else:
            out.append(text[at])
            at += 1
    return tuple(out)


def _vowel_at(text: str, at: int) -> bool:
    return text[at:at + 1] in set("aāiīuūeoæ")


def letters(native: str) -> list[str]:
    return [ch for ch in nfc(native) if ch in LETTERS or ch in WEAK]


def gaps(native: str) -> list[int]:
    """Before which of the letters a blank stands."""
    out, count = [], 0
    for word in nfc(native).split()[:-1]:
        count += len(letters(word))
        out.append(count)
    return out


BAD = 10.0


def _steps(segs: list[str], lets: list[str], i: int, j: int):
    """What can be done with segment ``i`` and letter ``j``: (cost, segments, letters, marks)."""
    n, m = len(segs), len(lets)
    if i < n:
        seg = segs[i]
        free = seg in VOWEL or seg not in SEGMENTS
        yield 0.0 if free else 0.1 if seg in ("w", "y", "h", "æ", "æ’h") else BAD, 1, 0, (None,)
    if j < m:
        yield 0.05 if lets[j] in WEAK else 0.6 if lets[j] == "ع" else BAD, 0, 1, ()
    if i == n or j == m:
        return
    let = lets[j]
    after = segs[i + 1] if i + 1 < n else ""
    value = SEGMENTS.get(seg, "")
    both = DOUBLE.get((let, lets[j + 1])) if j + 1 < m else None
    if both == "ڼ" and seg == "ṟṟṉ":
        yield 0.0, 1, 2, ("ڼ",)
    elif both == "ڼ" and seg == "ṟṟ" and after == "n":
        yield 0.2, 2, 2, ("ڼ", "+")
    elif both == "جز" and seg == "j̱ẕ":
        yield 0.2, 1, 2, ("جز",)
    if let in WEAK:
        if (seg == "ā" and let in "اآ") or (seg in ("ū", "o") and let == "و") \
                or (seg in ("ī", "e", "ey") and let in "يیىېۍ"):
            yield 0.0, 1, 1, (None,)
        if (seg == "w" and let in "وؤ") or (seg == "y" and let in "يیىئېۍ") \
                or (seg == "h" and let in "هةۀھہ") or (seg == "t" and let == "ة"):
            yield -0.1, 1, 1, (let,)
        return
    reads = LETTERS[let]
    cost = None
    if value and value[0] in reads:
        cost = 0.0
    elif seg in ("æ", "æ’h") and let == "ع":
        cost = -0.1
    elif seg == "j̱ẕ" and let == "ږ":
        cost = 0.0
    elif seg == "m" and let == "ن" and j + 1 < m and lets[j + 1] in "بپ":
        cost = 0.05
    elif seg in NEAR and any(ch in reads for ch in NEAR[seg]):
        cost = 0.3
    if cost is not None:
        yield cost, 1, 1, (let,)
        if after == seg and cost == 0.0:                                  # doubled letter
            yield cost, 2, 1, (let, let)
        elif after == "-" and i + 2 < n and segs[i + 2] == seg and cost == 0.0:
            yield cost, 3, 1, (let, None, let)
    pair = UNMARKED.get((seg, after))
    if pair and any(ch in pair for ch in reads):
        yield 0.2, 2, 1, (let, "+")


@lru_cache(maxsize=None)
def align(native: str, roman: str) -> tuple[float, tuple[str | None, ...], tuple[int, ...]]:
    """Cost of the best pairing and, for every roman segment, the Pashto letter it renders and the
    number of letters that come before it."""
    segs, lets = segments(roman), letters(native)
    n, m = len(segs), len(lets)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]            # cost of all that follows (i, j)
    way = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n, -1, -1):
        for j in range(m - (i == n), -1, -1):
            low, chosen = float("inf"), None
            for step in _steps(segs, lets, i, j):
                cost = best[i + step[1]][j + step[2]] + step[0]
                if cost < low:
                    low, chosen = cost, step
            best[i][j], way[i][j] = low, chosen
    marks, places, i, j = [], [], 0, 0
    while (step := way[i][j]) is not None:
        marks += step[3]
        places += [j] * len(step[3])
        i, j = i + step[1], j + step[2]
    return best[0][0], tuple(marks), tuple(places)


SCRIPT = {"ژ": "ʒ", "ږ": "ʐ", "ش": "ʃ", "ښ": "ʂ", "چ": "ʧ", "خ": "x", "غ": "ɣ", "ټ": "ʈ", "ٿ": "ʈ",
          "ډ": "ɖ", "ڐ": "ɖ", "ڈ": "ɖ", "ړ": "ɽ", "څ": "ʦ", "ځ": "ʣ", "ق": "q", "ڼ": "ɳ", "جز": "jz"}


def plain(roman: str) -> str:
    """The reading that the romanisation gives by itself (what the sound profile does)."""
    out = []
    segs = segments(roman)
    for i, seg in enumerate(segs):
        if seg == "æ" and (_is_vowel(segs, i - 1) or _is_vowel(segs, i + 1)):
            out.append("ʿ")
        else:
            out.append(SEGMENTS.get(seg, seg))
    return "".join(out)


def _is_vowel(segs: list[str], i: int) -> bool:
    return 0 <= i < len(segs) and segs[i] in VOWEL and segs[i] not in BREAK


def _word_breaks(native: str, segs: list[str], pairs: list, places: list[int]) -> set[int]:
    """The hyphens of the romanisation that stand where the Pashto spelling has a blank.

    Raverty divides syllables and words alike (*iḳ-līm*, *malak-ul-maut* ملک الموت).
    """
    out = set()
    marked = [i for i, mark in enumerate(pairs) if mark and mark != "+"]
    for gap in gaps(native):
        near = []
        for i, seg in enumerate(segs):
            if seg in ("-", " "):
                left = max((places[x] + 1 for x in marked if x < i), default=0)
                right = min((places[x] for x in marked if x > i), default=1 << 30)
                if left <= gap <= right:
                    near.append((abs(places[i] - gap), seg == "-", -i))
        if near:
            _, hyphen, at = min(near)
            if hyphen:
                out.add(-at)
    return out


def reading(native: str, roman: str) -> tuple[str, float]:
    """The reading settled by the script, and the cost of the alignment (0 = letter for letter)."""
    roman = roman.replace("aæh", "æah")                       # s̱ẖī’aæh شیعه: two letters changed places in print
    cost, pairs, places = align(native, roman)
    segs = segments(roman)
    if cost >= BAD:
        return plain(roman), cost
    breaks = _word_breaks(native, segs, pairs, places) if "-" in segs else set()
    out = []
    i = 0
    while i < len(segs):
        seg, let = segs[i], pairs[i]
        value = " " if i in breaks else SEGMENTS.get(seg, seg)
        if i + 1 < len(segs) and pairs[i + 1] == "+":
            out.append(SCRIPT.get(let, value + SEGMENTS.get(segs[i + 1], "")))
            i += 2
            continue
        if seg == nfc("j̱ẕ") and let in ("ږ", "جز"):
            value = SCRIPT[let]
        elif seg == "æ":
            # s̱ẖā’ær شاعر: after a long vowel the letter carries the vowel of the syllable too
            long = "".join(segs[:i]).rstrip("’-")[-1:] in "āīū" and i > 0
            closed = i + 1 < len(segs) and not _is_vowel(segs, i + 1) and segs[i + 1] not in BREAK
            value = ("ʿə" if long and closed else "ʿ") if let == "ع" else "ə"
        elif seg in ("t", "d", "r", "n", "k") and let in ("ټ", "ډ", "ړ", "ڼ", "ق"):
            value = SCRIPT[let]
        out.append(value)
        i += 1
    return "".join(out), cost


def spaced(native: str, roman: str) -> str:
    """The romanisation with a blank for every hyphen that stands between two words."""
    segs = segments(roman)
    if "-" not in segs or not gaps(native):
        return nfc(roman)
    cost, pairs, places = align(native, roman)
    breaks = _word_breaks(native, segs, pairs, places) if cost < BAD else ()
    return re.sub(r" {2,}", " ", "".join(" " if i in breaks else seg for i, seg in enumerate(segs))).strip()


# Reading -> Jambu's letters, as in the sound profile
HOUSE = str.maketrans({"ʒ": "ź", "ʐ": "ẓ", "ʃ": "ś", "ʂ": "ṣ", "ʧ": "c", "ʈ": "ṭ", "ɖ": "ḍ",
                       "ɽ": "ṛ", "ɳ": "ṇ"})


def house(native: str, roman: str) -> str:
    """The word in Jambu's letters: what the profile makes of the Phonemic column or the Form."""
    return re.sub(r"\s+", " ", reading(native, roman)[0].translate(HOUSE)).strip()


# Raverty underlines the digraphs of Pashto names in his English text too (Afg͟hān) ...
_PLAIN_ENGLISH = {
    "ś̱ẖ": "sh", "s̱ẖ": "sh", "ḵ́ẖ": "kh", "ḵẖ": "kh", "c̱ẖ": "ch", "g̠ẖ": "gh", "j̱ẕ": "jz",
    "ṯs̱": "ts", "ṯẕ": "tz", "ḏẕ": "dz", "ḏs̱": "ds", "ṯṯ": "tt", "ḏḏ": "dd", "ṟṟṉ": "rrn",
    "ṟṟ": "rr", "S̱ẖ": "Sh", "Ś̱ẖ": "Sh", "Ḵẖ": "Kh", "Ḵ́ẖ": "Kh", "C̱ẖ": "Ch", "G̠ẖ": "Gh", "G̱ẖ": "Gh",
    "J̱ẕ": "Jz", "Ṯs̱": "Ts", "Ḏẕ": "Dz", "Ṯṯ": "Tt", "Ḏḏ": "Dd", "Ṟṟ": "Rr", "t̤": "t", "z̤": "z",
    # ... and writes his æ for the ع of Arabic names
    "Æalī": "ʿAlī", "Æabd-": "ʿAbd-", "Æajāʼīb-": "ʿAjāʾib-", "Æīdu-": "ʿĪdu-", "S̱ẖaæ-bān": "Shaʿbān",
    "S̱ẖæbān": "Shaʿbān", "Ismæīl": "Ismāʿīl", "Ismā-æīl": "Ismāʿīl", "Ismāæīl": "Ismāʿīl", "S̱ẖī-æah": "Shīʿah",
    "S̱ẖīʼæah": "Shīʿah", "S̱ẖīʼaæh": "Shīʿah", "S̱ẖāfiʼæī": "Shāfiʿī", "S̱ẖaræ": "Sharʿ", "S̱ẖujāæ": "Shujāʿ",
    "Sæadī": "Saʿdī", "Israæl": "Israel", "gæṟṟ": "gərr", "debaucheé": "debauchee",
}
_PLAIN_ENGLISH = {nfc(k): v for k, v in _PLAIN_ENGLISH.items()}
_ENGLISH = re.compile("|".join(sorted(map(re.escape, _PLAIN_ENGLISH), key=len, reverse=True)))


def english(text: str) -> str:
    """Raverty's English without the lines under his digraphs: Afghān, Peshāwer."""
    return _ENGLISH.sub(lambda m: _PLAIN_ENGLISH[m[0]], nfc(text))


def phonemic(native: str, roman: str) -> str:
    """The reading, where it differs from what the romanisation alone says; else blank."""
    if not native or not roman:
        return ""
    value, cost = reading(native, roman)
    return value if value != plain(roman) else ""


# ---------------------------------------------------------------- several spellings at once


def _words(roman: str, breaks: str = " -") -> list[tuple[str, str]]:
    """``(blank or hyphen before the word, word)``."""
    return re.findall(rf"([{breaks}]*)([^{breaks}]+)", roman)


def _join(words: list[tuple[str, str]]) -> str:
    return "".join(glue + word for glue, word in words).strip(" -")


def _like(a: list, b: list) -> float:
    return difflib.SequenceMatcher(None, str(a), str(b)).ratio()


def _fill(short: list[tuple[str, str]], full: list[tuple[str, str]]) -> list[tuple[float, list]]:
    """The ways in which a shortened spelling can take its missing words from a fuller one.

    The words it replaces should look like it: *zoṟṟ or zaṟṟ tob* is zoṟṟ tob, not zaṟṟ zoṟṟ.
    """
    gap = len(full) - len(short)
    out = []
    for at in range(gap + 1) if gap > 0 else ():
        here = full[at:at + len(short)]
        words = [(old[0], new[1]) if n == 0 else new for n, (old, new) in enumerate(zip(here, short))]
        unlike = 1 - _like([w for _, w in here], [w for _, w in short])
        out.append((0.4 * unlike + 0.001 * (gap - at), full[:at] + words + full[at + len(short):]))
    return out


def fit(native: str, roman: str) -> float:
    return align(native, roman)[0]


def _lacking(native: str, roman: str) -> float:
    """A reading with fewer parts than the spelling has words is a shortened one."""
    return 1.0 if len(_words(roman)) < len(native.split()) else 0.0


def _overlap(native: str, romans: list[str]) -> list[str]:
    """*da w’reś̱ẖmo (W.) or w’reḵ́ẖmo g̠ẖoza’h (E.)* for three words: each lacks a word of the other."""
    width = len(native.split())
    parts = [r.split() for r in romans]
    if len(romans) != 2 or max(map(len, parts)) >= width or len(parts[0]) + len(parts[1]) <= width:
        return romans
    first = parts[0] + parts[1][len(parts[0]) - width:]
    second = parts[0][:width - len(parts[1])] + parts[1]
    done = [" ".join(first), " ".join(second)]
    return done if all(fit(native, r) < BAD for r in done) else romans


def pair(natives: list[str], romans: list[str], tail: str = "") -> list[tuple[str, str, float]]:
    """``(spelling, romanisation, cost)`` for every romanisation, completed where shortened.

    ``tail`` is a word printed after the last alternant that belongs to all of them.
    """
    if tail:
        romans = [f"{r} {tail}" for r in romans]
    if len(natives) == 1:
        romans = _overlap(natives[0], romans)
    width = max((len(n.split()) for n in natives), default=0)
    split = [[(" " if i else "", w) for i, w in enumerate(n.split())] for n in natives]
    # every spelling with its possible completions; a completed one is preferred
    spelt = []
    for native, words in zip(natives, split):
        options = [(0.0 if len(words) == width else 1.0, native)]
        options += [(cost, _join(way)) for full in split if len(full) == width
                    for cost, way in _fill(words, full)]
        spelt.append(options)
    read = []
    for roman in romans:
        options = [(0.0, roman)]
        for other, breaks in itertools.product(romans, (" ", " -")):
            options += [(0.5 + cost, _join(way))
                        for cost, way in _fill(_words(roman, breaks), _words(other, breaks))]
        read.append(options)
    table = {}
    for i, options in enumerate(spelt):
        for j, forms in enumerate(read):
            table[i, j] = min((fit(n, r) + a + b + (_lacking(n, r) if len(natives) == 1 else 0), n, r)
                              for a, n in options for b, r in forms)
    k, m = len(natives), len(romans)
    best = None
    for choice in itertools.product(range(k), repeat=m):
        if len(set(choice)) < min(k, m):
            continue
        # spellings are set from right to left: the first romanisation belongs to the last one
        cost = sum(table[i, j][0] for j, i in enumerate(choice)) \
            + sum(0.01 for a, b in zip(choice, choice[1:]) if a < b)
        if best is None or cost < best[0]:
            best = (cost, choice)
    return [(table[i, j][1], table[i, j][2], fit(*table[i, j][1:])) for j, i in enumerate(best[1])]
