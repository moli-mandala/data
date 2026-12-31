"""Assamese script to the Latin transliteration kept in the source file.

One sign for one letter, as in the usual transliteration of Indian scripts (চ c, ছ ch, য y, য় ẏ, ৱ v, ড় ṛ, ং ṃ,
nasal vowels ã ā̃ …). ``conversion/candrakanta.txt`` turns this into the broad spelling of Jambu's other Assamese
words (c ch → s, j jh y → z, ś ṣ s → x …).

The final a that Assamese does not pronounce is left out: ঘৰ ghar, but kept where it is heard, see ``final_a``. So is
the a between the halves of a doubled word: তুলতুলীয়া tultulīẏā, like গম্গম্ gamgam, which marks it.
"""

from __future__ import annotations

import re
import unicodedata

VOWELS = dict(zip("অআইঈউঊঋৠএঐওঔ", ("a", "ā", "i", "ī", "u", "ū", "r̥", "r̥̄", "e", "ai", "o", "au")))
SIGNS = dict(zip("\u09be\u09bf\u09c0\u09c1\u09c2\u09c3\u09c4\u09c7\u09c8\u09cb\u09cc",
                 ("ā", "i", "ī", "u", "ū", "r̥", "r̥̄", "e", "ai", "o", "au")))
CONSONANTS = {
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ṅ", "চ": "c", "ছ": "ch", "জ": "j", "ঝ": "jh", "ঞ": "ñ", "ট": "ṭ",
    "ঠ": "ṭh", "ড": "ḍ", "ঢ": "ḍh", "ণ": "ṇ", "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n", "প": "p", "ফ": "ph",
    "ব": "b", "ভ": "bh", "ম": "m", "য": "y", "ৰ": "r", "ল": "l", "ৱ": "v", "শ": "ś", "ষ": "ṣ", "স": "s", "হ": "h",
    "\u09dc": "ṛ", "\u09dd": "ṛh", "\u09df": "ẏ", "ক্ষ": "kṣ",
}
VIRAMA, NASAL, KHANDA = "\u09cd", "\u0981", "ৎ"
LETTER = re.compile("[" + "".join(CONSONANTS) .replace("ক্ষ", "") + "]")
CLUSTER = re.compile(rf"(?:{LETTER.pattern}{VIRAMA})+{LETTER.pattern}$|[ংঃ]{LETTER.pattern}$|ৎ{LETTER.pattern}$")
DOUBLED = re.compile(rf"([^{VIRAMA}]+{LETTER.pattern})(?=\1)")
NUMERALS = {"এঘাৰ", "বাৰ", "তেৰ", "পোন্ধৰ", "পোন্ধ্ৰ", "সোতৰ", "ওঠৰ", "অঠৰ", "কত", "যত", "তত", "এত", "ইমান"}


def single(text: str) -> str:
    """ড়, ঢ় and য় as one code point each, and one kind of apostrophe."""
    for two, one in (("\u09a1\u09bc", "\u09dc"), ("\u09a2\u09bc", "\u09dd"), ("\u09af\u09bc", "\u09df"), ("’", "'"), ("‘", "'")):
        text = text.replace(two, one)
    return text


def final_a(word: str, adjective: bool = False, numeral: bool = False) -> bool:
    """Whether the a after the last consonant of ``word`` (in Assamese script) is spoken.

    It is after a conjunct (শব্দ śabda, দুঃখ, মাংস), after ৃ + consonant (মৃগ), after iẏ, eẏ (প্ৰিয়), after ঢ় (গাঢ়), in
    learned adjectives in -t (নত, আহত), in the numerals 11 to 18 and in কত, যত, তত, এত, and in words of one letter
    (দ 'deep', the verbs ক, ল and হ).
    """
    if LETTER.fullmatch(word):
        return True
    if CLUSTER.search(word) or re.search(rf"[ৃঋ]{LETTER.pattern}$", word):
        return True
    if re.search("[ইঈিী\u09c7এ]\u09df$", word) or word.endswith("\u09dd"):
        return True
    return (adjective and word.endswith("ত")) or (numeral and word in NUMERALS)


def joined_v(word: str, i: int) -> bool:
    """Whether the ব at ``word[i]`` is the second part of a conjunct that stands for v: স্বামী svāmī, দ্বাৰ dvār.

    It is b after ম, ৰ, ব and in ঋগ্বেদ, দিগ্বিজয়, ষড্বিধ and উদ্বেগ, where the first part is a word of its own.
    """
    if i < 2 or word[i - 1] != VIRAMA or word[i - 2] in "মৰবগডট":
        return False
    return not re.search("(?:^|[নিসম])(?:উদ|সদ|তদ|জগদ)্$", word[:i])


def latin(word: str, adjective: bool = False, numeral: bool = False) -> str:
    """One word without blanks or hyphens."""
    word = single(unicodedata.normalize("NFC", word))
    out, i, spoken = [], 0, final_a(word, adjective, numeral)
    half = DOUBLED.match(word)
    silent = half.end() if half and LETTER.match(word) and not final_a(half.group(1)) else 0
    while i < len(word):
        c = word[i]
        after = word[i + 1] if i + 1 < len(word) else ""
        if c in VOWELS:
            out.append("o" if c == "অ" and after == "'" else VOWELS[c])
            i += 1 + (c == "অ" and after == "'")
        elif c in CONSONANTS:
            out.append("v" if c == "ব" and joined_v(word, i) else CONSONANTS[c])
            i += 1
            if after in SIGNS:
                out.append(SIGNS[after])
                i += 1
            elif after == VIRAMA:
                i += 1
            elif after == "'":
                out.append("o")
                i += 1
            elif i != silent and (i < len(word) or spoken):
                out.append("a")
        elif c == NASAL:
            vowel = out[-1]
            out[-1] = vowel[0] + "\u0303" + vowel[1:] if vowel in ("ai", "au") else vowel + "\u0303"
            i += 1
        else:
            out.append({"ং": "ṃ", "ঃ": "ḥ", KHANDA: "t"}.get(c, c))
            i += 1
    return unicodedata.normalize("NFC", "".join(out))


def roman(text: str, adjective: bool = False, numeral: bool = False) -> str:
    """A headword: each part between blanks and hyphens by itself; the adjective rule holds for its last part."""
    parts = re.split(r"([\s-]+)", text.strip())
    last = max((i for i, part in enumerate(parts) if part and not re.fullmatch(r"[\s-]+", part)), default=0)
    return "".join(
        part if re.fullmatch(r"[\s-]*", part) else latin(part, adjective and i == last, numeral) for i, part in enumerate(parts)
    )
