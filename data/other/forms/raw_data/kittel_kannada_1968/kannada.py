"""Kannada script: Kittel's roman spelling, written syllables, and how far apart two spellings are."""

from __future__ import annotations

import re
import unicodedata

VOWELS = {
    "ಅ": "a", "ಆ": "ā", "ಇ": "i", "ಈ": "ī", "ಉ": "u", "ಊ": "ū", "ಋ": "ṛi", "ೠ": "ṛī", "ಌ": "lṛi", "ೡ": "lṛī",
    "ಎ": "e", "ಏ": "ē", "ಐ": "ai", "ಒ": "o", "ಓ": "ō", "ಔ": "au",
}
SIGNS = {
    "ಾ": "ā", "ಿ": "i", "ೀ": "ī", "ು": "u", "ೂ": "ū", "ೃ": "ṛi", "ೄ": "ṛī", "ೆ": "e", "ೇ": "ē", "ೈ": "ai",
    "ೊ": "o", "ೋ": "ō", "ೌ": "au", "ೢ": "lṛi", "ೣ": "lṛī",
}
CONSONANTS = {
    "ಕ": "k", "ಖ": "kh", "ಗ": "g", "ಘ": "gh", "ಙ": "ṅ", "ಚ": "c", "ಛ": "ch", "ಜ": "j", "ಝ": "jh", "ಞ": "ñ",
    "ಟ": "ṭ", "ಠ": "ṭh", "ಡ": "ḍ", "ಢ": "ḍh", "ಣ": "ṇ", "ತ": "t", "ಥ": "th", "ದ": "d", "ಧ": "dh", "ನ": "n",
    "ಪ": "p", "ಫ": "ph", "ಬ": "b", "ಭ": "bh", "ಮ": "m", "ಯ": "y", "ರ": "r", "ಱ": "r̤", "ಲ": "l", "ವ": "v",
    "ಶ": "ś", "ಷ": "ṣ", "ಸ": "s", "ಹ": "h", "ಳ": "ḷ", "ೞ": "l̤",
}
VIRAMA, ANUSVARA, VISARGA = "್", "ಂ", "ಃ"
ROWS = {"ṅ": "ಕಖಗಘಙ", "ñ": "ಚಛಜಝಞ", "ṇ": "ಟಠಡಢಣ", "n": "ತಥದಧನ", "m": "ಪಫಬಭಮ"}
NASAL = {letter: nasal for nasal, row in ROWS.items() for letter in row}      # the anusvara before a stop
LETTER = "\u0c80-\u0cff\u200c\u200d"                                       # for use inside a character class


def roman(text: str) -> str:
    """Kannada script in the roman spelling of the revised edition; everything else is left alone."""
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    out, i = [], 0
    while i < len(text):
        char = text[i]
        i += 1
        if char in VOWELS:
            out.append(VOWELS[char])
        elif char in CONSONANTS:
            out.append(CONSONANTS[char])
            if text[i : i + 1] == VIRAMA:
                i += 1
            elif text[i : i + 1] in SIGNS:
                out.append(SIGNS[text[i]])
                i += 1
            else:
                out.append("a")
        elif char == ANUSVARA:
            out.append(NASAL.get(text[i : i + 1], "ṁ"))
        elif char == VISARGA:
            out.append("ḥ")
        else:
            out.append(char)
    return unicodedata.normalize("NFC", "".join(out))


def spelling(word: str) -> str:
    """The word as a lookup key: the nasal before a stop is written with its own letter or with the anusvara."""
    word = unicodedata.normalize("NFC", word).replace("\u200c", "").replace("\u200d", "").strip(" -–.,;")
    for nasal, stops in (("ಙ್", "ಕಖಗಘ"), ("ಞ್", "ಚಛಜಝ"), ("ಣ್", "ಟಠಡಢ"), ("ನ್", "ತಥದಧ"), ("ಮ್", "ಪಫಬಭಮ")):
        word = re.sub(f"{ANUSVARA}(?=[{stops}])", nasal, word)
    return word


def syllables(word: str) -> list[str]:
    """The written syllables of a Kannada word."""
    return re.findall(
        r"(?:[\u0c95-\u0cb9\u0cde]್[\u200c\u200d]?)*(?:[\u0c95-\u0cb9\u0cde](?:್|[\u0cbe-\u0ccc\u0cd5\u0cd6]*)"
        r"|[\u0c85-\u0c94\u0ce0\u0ce1])[ಂಃ]?", word)


# How far apart two roman spellings are. Kittel's "=" joins the forms of one word (kaḍabu, kaḍubu; pēl̤, hēl̤u) as well as
# words that only mean the same; the cost of the changes that turn one spelling into the other tells them apart.
_SOUND = re.compile(r"(?:kh|gh|ch|jh|ṭh|ḍh|th|dh|ph|bh)|l̤|r̤|ḷ|ṛī|ṛi|ai|au|[^\u0300-\u036f][\u0300-\u036f]*")
_VOWEL = set("a ā i ī u ū e ē o ō ai au ṛi ṛī".split())
_CLOSE = """
p h .3  b v .2  r̤ r .15  l̤ r .35  l̤ ḷ .15  l̤ l .3  ḷ l .2  r l .4  ḷ ḍ .5  r̤ ṭ .5  ṇ n .2  ñ n .3  ṅ n .4  ṅ ṁ .1  m ṁ .2
n ṁ .2  ś s .15  ṣ s .2  ś ṣ .2  c s .4  c j .35  k g .3  ṭ ḍ .3  t d .3  p b .3  p v .35  k h .5  g h .5  b m .4  v m .4  y j .4
ḍ d .4  ṭ t .4  ḍ r .5  ṭ ḷ .5  c t .5  j d .5  c d .7  kh k .15  gh g .15  ch c .15  jh j .15  ṭh ṭ .15  ḍh ḍ .15  th t .15
dh d .15  ph p .15  bh b .15  dh ḍ .4  i e .25  u o .25  a e .35  a o .4  i u .4  a i .45  a u .45  ā a .25  ī i .2  ū u .2
ē e .2  ō o .2  ē i .35  ō u .35  ai e .3  ai ē .3  au o .3  au ō .3  ā e .45  ā o .45  ī e .35  ū o .35  ṛi i .4  ṛi a .4
ṛi u .4
""".split()
_COST = {pair: float(c) for a, b, c in zip(*[iter(_CLOSE)] * 3) for pair in ((a, b), (b, a))}


def sounds(word: str) -> list[str]:
    return _SOUND.findall(word)


def _loss(word: list[str], at: int) -> float:
    sound = word[at]
    if at == len(word) - 1 and sound in ("u", "i", "e", "a"):
        return 0.3                                     # the vowel that later Kannada adds at the end
    if at and word[at - 1] == sound:
        return 0.25                                    # one of two equal consonants
    if sound in ("ṁ", "n", "ṇ", "m", "ṅ", "ñ"):
        return 0.4
    return 0.5 if sound in _VOWEL or sound in ("r", "l̤", "r̤", "y", "v", "h", "l") else 1.0


def _changes(one: list[str], other: list[str]) -> float:
    table = [[0.0] * (len(other) + 1) for _ in range(len(one) + 1)]
    for i in range(1, len(one) + 1):
        table[i][0] = table[i - 1][0] + _loss(one, i - 1)
    for j in range(1, len(other) + 1):
        table[0][j] = table[0][j - 1] + _loss(other, j - 1)
    for i, a in enumerate(one, 1):
        for j, b in enumerate(other, 1):
            vowels = (a in _VOWEL) + (b in _VOWEL)
            change = 0 if a == b else _COST.get((a, b), {0: 1.0, 1: 1.6, 2: 0.6}[vowels])
            table[i][j] = min(table[i - 1][j - 1] + change, table[i - 1][j] + _loss(one, i - 1),
                              table[i][j - 1] + _loss(other, j - 1))
    return table[-1][-1]


def distance(one: str, other: str) -> tuple[float, float]:
    """The cost of the changes per sound of the word, and per sound of the part that differs."""
    a, b = sounds(one), sounds(other)
    cost = _changes(a, b)
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    whole, part = (len(a) + len(b)) / 2, (len(a) + len(b)) / 2 - start - end
    return cost / max(1.5, whole), cost / max(1.5, part)


# Kittel's "=" also joins learned Sanskrit words that only mean the same. They share the stem and have another ending (chēda,
# chēdana), or they share a member (śaśi-mukhi, śaśi-vaktre); the other member then has other consonants.
_ENDINGS = {
    "a": "[aeu]", "-ana": "an[aei]|aṇ[aei]", "-aka": "aka", "-ita": "it[ae]", "-ya": "(?<=[^aeiouy])y[ae]", "-in": "i", "-ike": "ike",
    "-te": "te", "-tva": "tva", "-tana": "tana", "-kāra": "kāra", "-karaṇa": "karaṇa", "-kṛiti": "kṛiti", "-kriye": "kriye",
    "-hāra": "hāra", "-haraṇa": "haraṇa", "-hṛiti": "hṛiti", "-kara": "kara", "-kāraka": "kāraka", "-ga": "ga", "-gama": "gama",
    "-gāmi": "gāmi", "-pa": "pa", "-pāla": "pāla", "-ja": "ja", "-janma": "janma", "-gār̤a": "[kg]ār̤a", "-iga": "iga",
    "-uvike": "uvike", "-uha": "uha",
}  # fmt: skip
_TWO_WORDS = [
    set(group.split())
    for group in (
        "a -ana", "-aka -ana", "-ana -ita", "-ana -ya", "-ana -in", "-ana -ike", "-ike -ya", "-te -tva -tana", "-tana -ike",
        "-kāra -karaṇa -kṛiti -kriye", "-hāra -haraṇa -hṛiti", "-kara -kāraka", "-ga -gama -gāmi", "-pa -pāla", "-ja -janma",
        "-gār̤a -iga", "-uvike -uha",
    )
]  # fmt: skip
_ONE_SOUND = str.maketrans("śṣḥḍḷbpfṅñṇmṁṭdgjz", "sssllvvvnnnnnttkcc")


def _plain(word: str) -> str:
    """Without the length of vowels and the breath of consonants."""
    word = unicodedata.normalize("NFD", re.sub(r"[\s-]", "", word)).replace("\u0304", "").replace("\u0306", "")
    return re.sub(r"(?<=[kgcjṭḍtdpb])h", "", unicodedata.normalize("NFC", word))


def differ_in_ending(one: str, other: str) -> bool:
    """Whether two loans are different derivatives of one stem: ugrate, ugratva; saṁskāra, saṁskṛiti."""
    stems: list[dict[str, str]] = [{}, {}]
    for found, word in zip(stems, (one, other)):
        for ending, pattern in _ENDINGS.items():
            if (at := re.search(f"(?:{pattern})$", word)) and at.start() >= 3:
                found[ending] = _plain(word[: at.start()]).translate(str.maketrans("ḷṇñṅṁ", "lnnnn"))
    return any(
        stem == other_stem and ending != other_ending and any({ending, other_ending} <= group for group in _TWO_WORDS)
        for ending, stem in stems[0].items()
        for other_ending, other_stem in stems[1].items()
    )


def _skeletons(word: str) -> set[str]:
    """The consonants of a loan, those counted as one that its spellings confuse; with and without a last consonant, which a
    Sanskrit stem can lose (tējas, tēja)."""
    word = _plain(word).replace("r̤", "r").replace("l̤", "l").replace("ṛ", "r")
    cut = re.sub(r"(?<=[aeiou])[tsnmḥkcjśṣṭḍdg]$", "", word)
    return {re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]", "", each.translate(_ONE_SOUND))) for each in (word, cut)}


def have_same_consonants(one: str, other: str) -> bool:
    """Whether two members of compounds can be spellings of one word; -ka at the end makes no difference."""
    first, second = _skeletons(one), _skeletons(other)
    return bool((first | {end + "k" for end in first}) & second or first & {end + "k" for end in second})
