"""Write the dictionary's Devanagari the way the book itself transliterates it.

The printed book gives each headword in "the standard scholarly system", with *e* and *o* (``karaṇe``) and with the
anusvara as "the nasal (ṅ, ñ, ṇ, n, m, or ṃ) corresponding to the following consonant or … a tilde over the preceding
vowel" (p. xiv). The digital edition of DSAL replaced this by a transliteration made by program (``karaṇē``,
``aṅgavaṇēm`` for अंगवणें), but it kept the book's own spelling in the brackets ``[cf. …]``, which name the other
spellings of a word. Some 1,200 words with an anusvara are named there, and they show the book's practice:

* at the end of a word and before a vowel, the tilde (``aṅgavaṇẽ``, ``kũāra``; 440 of 448 words);
* before a stop or a nasal, the consonant of its class (``aṅga``, ``kāṇṭāḷā``), also after a long vowel. Some thirty
  words have the tilde instead (``vā̃ṭā``, ``āvũṭha``), and so has the end of a word inside a longer one
  (``disẽdisẽ``);
* before y, r, l, v and h and before a sibilant, the tilde in Marathi words (``nā̃va``, ``kā̃sāra``) and ``ṃ`` in
  Sanskrit ones (``aṃśa``, ``saṃhāra``).

The same lists show that i and u have two dots where they stand as letters of their own after a or ā (``aïla`` for
अइल, ``āüṭha``, ``paï̃``; 134 of 148 words), so that they differ from the diphthongs of ऐ and औ, but not after another
vowel (``deu``, ``bhui``).

``nasals.csv`` has the words that the brackets or a word of the same family decide; the rules do the rest.
"""

from __future__ import annotations

import re
import unicodedata

CONSONANTS = dict(zip(
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
    "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h ḷ".split(),
)) | {"ऱ": "r"}
VOWELS = dict(zip("अआइईउऊऋॠऌएऐओऔ", "a ā i ī u ū ṛ ṝ ḷ e ai o au".split()))
SIGNS = dict(zip("ािीुूृॄेैोौ", "ā i ī u ū ṛ ṝ e ai o au".split()))
CLASSES = {letter: nasal for letters, nasal in
           (("कखगघङ", "ṅ"), ("चछजझञ", "ñ"), ("टठडढण", "ṇ"), ("तथदधन", "n"), ("पफबभम", "m")) for letter in letters}
SKIPPED = "\u200c\u200d।॥'’‘."


def nasal(vowel: str) -> str:
    """The last vowel of the text with a tilde."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", vowel) + "\u0303")


def romanise(native: str, learned: bool = False, tildes: set[int] | frozenset[int] = frozenset()) -> str:
    """``learned``: a Sanskrit word, in which the anusvara is a consonant. ``tildes``: the anusvaras, counted from 1,
    that are written as a tilde although a stop follows."""
    text = unicodedata.normalize("NFC", native).replace("ऱ", "ऱ")
    out, at, count = "", 0, 0
    while at < len(text):
        letter, at = text[at], at + 1
        if letter in CONSONANTS:
            out += CONSONANTS[letter]
            if text[at:at + 1] == "़":
                at += 1
            if text[at:at + 1] == "्":
                at += 1
            elif text[at:at + 1] in SIGNS and text[at:at + 1]:
                out += SIGNS[text[at]]
                at += 1
            else:
                out += "a"
        elif letter in "इउ" and unicodedata.normalize("NFD", out).rstrip("\u0303\u0304").endswith("a"):
            out += {"इ": "ï", "उ": "ü"}[letter]
        elif letter in VOWELS:
            out += VOWELS[letter]
        elif letter in "ंँ":
            count += 1
            after = text[at:at + 1]
            if after in CLASSES and after and count not in tildes:
                out += CLASSES[after]
            elif learned and after and after not in VOWELS and after not in " -":
                out += "ṃ"
            else:
                out = nasal(out)
        elif letter in "ः:":
            out += "ḥ"
        elif letter == "ऽ":
            out += "'"
        elif letter in SKIPPED:
            continue
        elif letter in " -":
            out += letter
        elif letter == "०":                                # फु०वौ: the sign of an abbreviation
            out += " "
        else:
            raise ValueError(f"{native}: {letter!r} U+{ord(letter):04X}")
    return unicodedata.normalize("NFC", out)
