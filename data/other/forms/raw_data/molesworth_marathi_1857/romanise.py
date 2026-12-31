"""Write Molesworth's Devanagari the way Turner writes Marathi in the CDIAL.

Molesworth prints Marathi in Devanagari only, so ``Form`` has to be derived from ``Native``. Three things
are not a matter of swapping letters:

* the inherent vowel is written only where it is pronounced (``करणें`` → ``karṇẽ``), see ``drop_schwas``;
* an anusvara is written as a nasal vowel, as Turner does for Marathi;
* च, ज and झ each stand for two sounds. Molesworth gives the rule himself (under च and ज) and notes about a
  hundred exceptions one by one; see ``affricates``.

The spelling is the one that the repository's ``cdial`` profile reads: ``ċ j̈ j̈h`` become ``ʦ ʣ ʣʰ``.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ", "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ñ",
    "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ऱ": "r", "ल": "l", "व": "v",
    "श": "ś", "ष": "ṣ", "स": "s", "ह": "h", "ळ": "ḷ", "ड़": "ṛ", "ढ़": "ṛh",
}
VOWELS = {
    "अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ऋ": "r̥", "ॠ": "r̥̄", "ऌ": "l̥", "ए": "e", "ऐ": "ai",
    "ओ": "o", "औ": "au", "ऍ": "ĕ", "ऑ": "ŏ",
}
SIGNS = {
    "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "r̥", "ॄ": "r̥̄", "ॢ": "l̥", "े": "e", "ै": "ai", "ो": "o",
    "ौ": "au", "ॅ": "ĕ", "ॉ": "ŏ",
}
VIRAMA, NUKTA = "्", "़"


@dataclass
class Unit:
    """One vowel with the consonants before it; ``vowel`` is "" where a virama closes the word."""

    onset: list[str]
    vowel: str
    nasal: bool = False
    visarga: bool = False
    inherent: bool = False


def units(word: str) -> list[Unit]:
    word = unicodedata.normalize("NFC", word)
    word = word.replace("ड" + NUKTA, "ड़").replace("ढ" + NUKTA, "ढ़")
    out: list[Unit] = []
    onset: list[str] = []
    i = 0
    while i < len(word):
        c = word[i]
        two = word[i:i + 2]
        if unicodedata.normalize("NFC", two) in ("ड़", "ढ़") and len(two) == 2 and two[1] == NUKTA:
            letter, i = CONSONANTS[unicodedata.normalize("NFC", two)], i + 2
        elif c in CONSONANTS:
            letter, i = CONSONANTS[c], i + 1
        elif c in VOWELS:
            if onset:
                out.append(Unit(onset, ""))
                onset = []
            out.append(Unit([], VOWELS[c]))
            i += 1
            continue
        elif c in "ंँ" and out:
            out[-1].nasal = True
            i += 1
            continue
        elif c == "ः" and out:
            out[-1].visarga = True
            i += 1
            continue
        elif c == "ऽ":
            out.append(Unit([], "'"))
            i += 1
            continue
        else:
            raise ValueError(f"no value for {c!r} (U+{ord(c):04X}) in {word!r}")
        onset.append(letter)
        nxt = word[i] if i < len(word) else ""
        if nxt == NUKTA:
            i += 1
            nxt = word[i] if i < len(word) else ""
        if nxt == VIRAMA:
            i += 1
        elif nxt in SIGNS:
            out.append(Unit(onset, SIGNS[nxt]))
            onset = []
            i += 1
        else:
            out.append(Unit(onset, "a", inherent=True))
            onset = []
    if onset:
        out.append(Unit(onset, ""))
    return out


def spell(parts: list[Unit], keep: list[bool]) -> str:
    """The word with the vowels of ``parts`` whose ``keep`` is false left out."""
    out = []
    for n, (part, kept) in enumerate(zip(parts, keep)):
        out.append("".join(part.onset))
        if not kept:
            continue
        vowel = part.vowel
        out.append(vowel)
        if part.nasal:
            out.append(NASAL)
        if part.visarga:
            out.append("ḥ")
    return "".join(out)


NASAL = "\u0303"


ASPIRATED = {"m", "n", "ṇ", "l", "ḷ", "v", "r", "y"}       # म्ह, न्ह, ल्ह, व्ह …: one consonant, not two


def _single(onset: list[str]) -> bool:
    return len(onset) == 1 or (len(onset) == 2 and onset[1] == "h" and onset[0] in ASPIRATED)


def _seams(parts: list[Unit]) -> set[int]:
    """Where a new member starts in a doubled word: ``खडखडाट`` is ``khaḍ-khaḍāṭ``, not ``khaḍakhḍāṭ``, and ``खडाखडां`` is
    ``khaḍā-khaḍā̃``. The first half may end in any vowel. ``वणावणें`` 'to stoop' is not doubled: its last part is the ending of the
    infinitive."""
    for size in (3, 2):
        one, two = parts[:size], parts[size:2 * size]
        if len(parts) >= 2 * size and all(a.onset == b.onset for a, b in zip(one, two)) and all(
            a.vowel == b.vowel for a, b in zip(one[:-1], two[:-1])
        ) and not (two[-1] is parts[-1] and _infinitive(parts) and not one[-1].inherent):
            return {size}
    return set()


def _infinitive(parts: list[Unit]) -> bool:
    return parts[-1].onset == ["ṇ"] and parts[-1].vowel == "e" and parts[-1].nasal


def affricates(parts: list[Unit], learned: bool = False, foreign: bool = False, noted: dict[str, list[str]] | None = None) -> None:
    """Tell ``ts dz dzh`` (written ``ċ j̈ j̈h``) from ``c j jh``, by the rule that Molesworth prints under च and ज.

    "In all words not marked S, (S), P, A, or H" च is *ts* before a, ā, u, ū, ai, o and au, and *ch* before i, ī
    and e; ज is *dz* and *j* before the same vowels in all words not marked S or (S), Persian and Arabic words
    included; झ follows ज. A following y stands for the palatal sound (``झ्या``). छ has one sound, *chh*.

    ``learned``: the headword is marked S or (S). ``foreign``: its origin is marked P, A or H. ``noted``: the
    exceptions that he prints at single headwords, as the letters to use in order, for example ``{"c": ["ċ", "c"]}``.
    """
    dental = {"c": "ċ", "j": "j̈", "jh": "j̈h"}
    noted = {k: list(v) for k, v in (noted or {}).items()}
    for part in parts:
        for i, letter in enumerate(part.onset):
            if letter not in dental:
                continue
            if letter in noted:
                queue = noted[letter]
                part.onset[i] = queue.pop(0) if len(queue) > 1 else queue[0]
                continue
            if learned or (foreign and letter == "c"):
                continue
            following = part.onset[i + 1:]
            if "y" in following or "ñ" in part.onset or part.vowel in ("i", "ī", "e", "ĕ"):
                continue
            part.onset[i] = dental[letter]


def drop_schwas(parts: list[Unit], seams: set[int] = frozenset(), verbal: bool = False) -> list[bool]:
    """Which vowels are pronounced: the last inherent one is not, nor every one in V C _ C V, from the right.

    ``seams`` holds the positions where a new member of a compound starts; the rule then runs in each
    member by itself, so that the end of one member loses its vowel like the end of a word.

    Where two neutral vowels in a row could go, Turner's Marathi forms drop the second in open words (``ukarḍā``,
    and all verbs: ``ukarṇẽ``) but the first in closed ones (``paḍkhaḷaṇ``) and before a member in v- (``haṇvaṭī``,
    ``śeṇvaṇī``), except in nouns of verbs in -vaṇẽ (``viṇavṇī``: ``verbal``).
    """
    seams = sorted({s for s in (seams or _seams(parts)) if 0 < s < len(parts)})
    if seams:
        keep: list[bool] = []
        for start, end in zip([0, *seams], [*seams, len(parts)]):
            keep += drop_schwas(parts[start:end], frozenset(), verbal)
        return keep
    keep = [True] * len(parts)
    if sum(bool(p.vowel) for p in parts) < 2:
        return keep
    last = len(parts) - 1
    if parts[last].inherent and not parts[last].nasal and not parts[last].visarga and _single(parts[last].onset):
        keep[last] = False                                   # but after two consonants it stays: citra
    causative = len(parts) > 3 and [("".join(p.onset), p.vowel) for p in parts[-2:]] == [("v", "i"), ("ṇ", "e")]
    end = last if keep[last] else last - 1                    # the last vowel that is pronounced
    if end >= 3 and all(parts[i].inherent and _single(parts[i].onset) and not parts[i].nasal for i in (end - 2, end - 1)) and (
        _single(parts[end].onset) and parts[end - 3].vowel and not (end >= 4 and parts[end - 3].inherent)
    ):
        if not keep[last] or (parts[end - 1].onset == ["v"] and not verbal and parts[end].onset != ["ṇ"]) or (
            parts[end - 1].onset == ["v"] and not verbal and parts[end].vowel == "ī"
        ):
            keep[end - 2] = False
    for i in range(last - 1, 0, -1):
        if not keep[i]:
            continue
        here, after = parts[i], parts[i + 1]
        if not here.inherent or here.nasal or here.visarga:
            continue
        if causative and i == last - 2:                      # बुडविणें is buḍaviṇẽ
            continue
        if not _single(here.onset) or not _single(after.onset) or not after.vowel or not keep[i + 1]:
            continue
        if not parts[i - 1].vowel or not keep[i - 1]:
            continue
        keep[i] = False
    return keep


def hiatus(word: str) -> set[int]:
    """A vowel letter after an inherent vowel begins a new member of a compound: ``आदळ|आपट``, ``बेत|ऊस``. It does not in the
    first two syllables (``मऊसर``) nor at the end of the word (``कोळऊ``), and ई is an ending: ``कल्हई``, ``कल्हईकर``. Before ऋ
    the vowel is written, because ``devr̥ṇ`` would be another word than ``देवऋण``."""
    parts = units(word)
    return set() if word in ("अतएव", "इतउपर") else {                  # Sanskrit ataḥ, itaḥ before a vowel
        i for i in range(2, len(parts) - 1)
        if parts[i - 1].inherent and not parts[i - 1].nasal and not parts[i].onset and parts[i].vowel not in ("ī", VOWELS["ऋ"], "'")}


def split_at(parts: list[Unit], seams: set[int]) -> set[int]:
    return {s for s in seams if 0 < s < len(parts)}


def romanise(word: str, learned: bool = False, foreign: bool = False, noted: dict[str, list[str]] | None = None,
             seams: set[int] = frozenset(), verbal: bool = False) -> str:
    """One word. ``seams`` are counted in vowels: 2 for ``हण|वटी``."""
    parts = units(word)
    affricates(parts, learned, foreign, noted)
    return unicodedata.normalize("NFC", spell(parts, drop_schwas(parts, split_at(parts, seams), verbal)))


HOMORGANIC = {**dict.fromkeys(("k", "kh", "g", "gh", "ṅ"), "ṅ"), **dict.fromkeys(("c", "ch", "j", "jh", "ñ", "ċ", "j̈", "j̈h"), "ñ"),
              **dict.fromkeys(("ṭ", "ṭh", "ḍ", "ḍh", "ṇ"), "ṇ"), **dict.fromkeys(("t", "th", "d", "dh", "n"), "n"),
              **dict.fromkeys(("p", "ph", "b", "bh", "m"), "m")}


def romanise_learned(word: str, noted: dict[str, list[str]] | None = None, final: bool = False) -> str:
    """A word that Molesworth marks as Sanskrit: the vowels inside it are all kept (``gaṇapati``), only the last inherent one
    goes, and an anusvara is the consonant that a Sanskrit reader says (``saṅgati``). ``final`` keeps the last vowel too.
    A member of a compound that stands before a vowel letter ends like a word: ``गलितअंग`` is ``galitaṅg``.
    """
    parts, out, ends = units(word), [], {i - 1 for i in hiatus(word)}
    affricates(parts, True, False, noted)
    last = len(parts) - 1
    many = sum(bool(p.vowel) for p in parts) > 1
    for i, part in enumerate(parts):
        out += part.onset
        silent = (i == last or i in ends) and many and part.inherent and not part.nasal and not part.visarga and _single(part.onset)
        if not silent or final:
            out.append(part.vowel)
        if part.nasal:
            following = parts[i + 1].onset[:1] if i < last else []
            out.append(HOMORGANIC.get(following[0], "ṁ") if following else NASAL)
        if part.visarga:
            out.append("ḥ")
    return unicodedata.normalize("NFC", "".join(out))
