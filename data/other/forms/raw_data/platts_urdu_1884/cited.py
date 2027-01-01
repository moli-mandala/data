"""The Sanskrit words that Platts cites as the source of a word, in roman letters.

``cited("Prk. कण्टओ; S. कण्टकः")`` → one ``Citation`` with the readings ["kaṇṭakaḥ", "kaṇṭa"]: first the word as
it is given, then what is left without the suffixes -ka and -ikā, which hardly change a meaning.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

CONSONANTS = dict(zip(
    "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहळ",
    "k kh g gh ṅ c ch j jh ñ ṭ ṭh ḍ ḍh ṇ t th d dh n p ph b bh m y r l v ś ṣ s h ḷ".split()))
VOWELS = dict(zip("अआइईउऊऋॠऌएऐओऔ", "a ā i ī u ū ṛ ṝ ḷ e ai o au".split()))
SIGNS = dict(zip("ािीुूृॄॢेैोौ", "ā i ī u ū ṛ ṝ ḷ e ai o au".split()))


def iast(text: str) -> str:
    """Devanagari in the usual roman letters: कृष्णः → kṛṣṇaḥ."""
    out, bare = [], False                        # bare: a consonant still waits for its vowel
    for ch in unicodedata.normalize("NFD", text):
        if ch in SIGNS:
            out.append(SIGNS[ch])
            bare = False
            continue
        if ch == "्":
            bare = False
            continue
        if ch == "़":                             # nukta
            continue
        if bare:
            out.append("a")
            bare = False
        if ch in CONSONANTS:
            out.append(CONSONANTS[ch])
            bare = True
        elif ch in VOWELS:
            out.append(VOWELS[ch])
        elif ch in "ंँ":
            out.append("ṃ")
        elif ch == "ः":
            out.append("ḥ")
        elif ch not in "ऽ\u200c\u200d":
            out.append(ch)
    return "".join(out) + ("a" if bare else "")


@dataclass
class Citation:
    forms: list[str]                              # the word in full, each reading of it
    bases: list[str] = field(default_factory=list)      # without -ka, -ikā
    parts: int = 1                                # words that are put together
    doubtful: bool = False                        # "prob.", "perhaps", "?"
    prakrit: bool = False                         # a Prakrit form stands before it
    verb: bool = False
    rest: str = ""                                # what stands before it: "gir˚ = Prk. गिर(इ) ="


D = r"[\u0900-\u097f]"
TERM = rf"{D}+(?:\s?\({D}+\))?˚?"
SANSKRIT = re.compile(
    rf"(?<!\w)S\.\s?(?P<all>(?:\((?={D}))?{TERM}\)?(?:\s?(?:\+|or|and|,)\s?\??\(?{TERM}\)?)*)(?P<tail>[^;=]*)"
)
KA = {"kaḥ", "ka", "kaṃ", "kā", "akaḥ", "aka"}
IKA = {"ikā", "ikaḥ", "ika", "ikaṃ"}


def join(one: str, other: str) -> str:
    """Two words with the commonest vowel changes at the seam."""
    if one[-1:] == "ḥ" or one[-1:] == "ṃ":
        one = one[:-1]
    if one[-1:] in "aā" and other[:1] in "aā":
        return one[:-1] + "ā" + other[1:]
    if one[-1:] in "aā" and other[:1] in "iī":
        return one[:-1] + "e" + other[1:]
    if one[-1:] in "aā" and other[:1] in "uū" and not other.startswith("uk"):
        return one[:-1] + "o" + other[1:]
    return one + other


def suffixed(base: str, suffix: str) -> str:
    base = re.sub("[ḥṃ]$", "", base)
    if suffix in KA:
        return re.sub("a$", "", base) + suffix if suffix.startswith("a") else base + suffix
    return re.sub("[aāiī]$", "", base) + suffix


def read(expression: str) -> tuple[list[str], list[str], int]:
    """(full forms, forms without -ka and -ikā, number of words) of "कण्ट+कः" or "व्याघ्र+नखः"."""
    expression = re.sub(rf"\s?\((?!{D}+\))[^()]*\)", "", expression)
    expression = re.sub(rf"({D})\s?\(({D}+)\)", r"\1\2", expression).replace("(", "").replace(")", "")
    pieces = [iast(p.strip(" ?")) for p in expression.split("+")]
    pieces = [p for p in pieces if p]
    if not pieces:
        return [], [], 0
    end = len(pieces)
    while end > 1 and pieces[end - 1] in KA | IKA:
        end -= 1
    base = pieces[0]
    for other in pieces[1:end]:
        base = join(base, other)
    full = base
    for suffix in pieces[end:]:
        full = suffixed(full, suffix)
    bases = [base] if end < len(pieces) else []
    if not bases:
        plain = re.sub("[ḥṃ]$", "", full)
        for ending, instead in (("ikā", ["ī", "i", "a", "ā"]), ("ika", ["a", "i"]), ("aka", ["a"]), ("akā", ["a", "ā"]), ("uka", ["u"])):
            if plain.endswith(ending) and len(plain) > len(ending) + 2:
                bases = [plain[:-len(ending)] + x for x in instead]
                break
    return [full], bases, end


VERB = re.compile(rf"({D}+)\s?\(({D}+)\)|({D}+?)नीयं?(?!{D})|({D}+)˚")


def cited(etymology: str) -> Citation | None:
    """The first Sanskrit source of an origin bracket."""
    text = re.sub(r"\(\s?(?:Vedic|rt\.|इन्|इ)[^()]*\)", "", etymology)
    match = SANSKRIT.search(text)
    if not match:
        return None
    before = text[:match.start()]
    if re.search(r"(?<!\w)cf\.|\bsyn\.|\bopp\.|\+", before):         # a comparison, or the source of an ending: "mirć+ī = S. इका"
        return None
    forms, bases, parts = [], [], 1
    verb = False
    for alternative in re.split(r"\s(?:or|and)\s|,\s?", match.group("all")):
        inflected = VERB.search(alternative) if "+" not in alternative else None
        if inflected and "(" in alternative:
            verb = True
        elif inflected and inflected.group(3):
            root = iast(inflected.group(3)).removesuffix("a")
            forms += [root + "ati", root + "ate", root + "ayati", root + "yate", root + "yati"]
            verb = True
            continue
        elif inflected and inflected.group(4):
            stem = iast(inflected.group(4))
            forms += [stem + "ti", stem + "te"]
            verb = True
            continue
        full, base, words = read(alternative)
        forms += full
        bases += base
        parts = max(parts, words)
    forms = list(dict.fromkeys(f for f in forms if len(f) > 1))
    if not forms:
        return None
    return Citation(forms, [b for b in dict.fromkeys(bases) if b not in forms and len(b) > 1], parts,
                    bool(re.search(r"\b(?:prob|perhaps|poss|evidently|perh)\b|\?", before + match.group("all"))
                         or re.match(r"\s?[()]?\s?\?", match.group("tail"))),
                    "Prk" in before, verb, before.strip(" =;"))
