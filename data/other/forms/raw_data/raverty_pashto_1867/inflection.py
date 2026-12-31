"""Which printed plurals, feminines and verb forms can be predicted from the word they belong to.

Raverty prints the plural of nearly every noun, the feminine of every adjective and seven tenses of
every verb.  Almost all of them follow the patterns below and are left out of Jambu; the others
(*sor*, plural *swārah*; *tlal* 'to go', present *ḏẕī*) become rows.  The comparison is made on the
plain reading of the romanisation, loosely enough to pass over the slips of the printer
(*āstānūnak* for *āstānūnah*).
"""

from __future__ import annotations

import re
from functools import lru_cache

import transcribe as T

CONSONANTS = set("bptjdrzsfkglmnhyvʈɖɽɳʦʣʂʃʧʒʐxɣq")


@lru_cache(maxsize=None)
def bare(roman: str) -> str:
    """The reading of a romanisation without blanks."""
    return T.plain(roman).replace(" ", "")


_PLAIN, _DOUBLED = str.maketrans("āīūoeʈɖqɣ", "aiuuitdkg"), re.compile(r"(.)\1+")


@lru_cache(maxsize=None)
def fold(text: str) -> str:
    """The reading without vowel length, the short vowel *æ* and doubled letters."""
    text = text.replace("x́", "ʂ").replace("ə", "").replace("ʿ", "")
    text = text.replace("sh", "ʃ").replace("ch", "ʧ").replace("dz", "ʣ").replace("ts", "ʦ")
    return _DOUBLED.sub(r"\1", text.translate(_PLAIN))


def skeleton(text: str) -> str:
    """The consonants alone, without a *w* after another consonant (*ḵẖwar-*, *ḵẖor*)."""
    text = re.sub(r"(?<=[^aiuh])v(?=[ai])", "", fold(text))
    return "".join(c for c in text if c in CONSONANTS)


# ---------------------------------------------------------------- the word that a form belongs to


def lemmas(romans) -> list[str]:
    """The readings of some spellings, and of their last words: *sar ḵẖel*, plural *ḵẖelān*."""
    out = []
    for roman in romans:
        out.append(bare(roman))
        parts = re.split(r"[ -]+", roman)
        out += [bare(" ".join(parts[i:])) for i in range(1, len(parts))]
    return [x for x in dict.fromkeys(out) if x]


# ---------------------------------------------------------------- patterns

_ANIMATE = ("ān", "gān", "yān", "vān")
_FEMALE = ("i", "ī", "e", "ay", "")


def plurals(word: str) -> set[str]:
    out = {word + end for end in
           ("", "ūnah", "ūna", "ān", "gān", "yān", "vān", "āna", "vī", "āvī", "aī", "e", "i",
            "ahār", "hār", "ah")}
    if word.endswith("ay"):
        out |= {word[:-2] + end for end in ("ī", "iyān", "e")}
    if word.endswith("a"):
        out |= {word[:-1] + end for end in ("e", "ī", "gān", "ān", "ūnah")}
    if word.endswith("ah"):
        out |= {word[:-2] + end for end in ("ūnah", "gān", "ān", "agān", "e", "ānah", "")}
        out |= {word[:-2] + "agān" + end for end in _FEMALE}
    if word.endswith("ī"):
        out |= {word[:-1] + end for end in ("iyān", "īān", "iān", "aī")}
    if word.endswith("e"):
        out.add(word[:-1] + "iyān")
    if word[-1:] in ("ū", "o"):
        out |= {word[:-1] + end for end in ("uvān", "uān")}
    if word.endswith("ūn"):
        out |= {word[:-2] + "ānah", word[:-2] + "āna"}
    if len(word) > 2 and word[-2] == "a" and word[-1] in CONSONANTS:       # janāwar, janāwær
        out |= {word[:-2] + "ə" + word[-1], word[:-2] + word[-1]}
    for end in _ANIMATE:                                                   # of females: -āni, -gāni
        out |= {word + end + i for i in _FEMALE}
        if word[-1:] in "aīūoe":
            out |= {word[:-1] + v + end + i for v in ("", "i") for i in _FEMALE}
    return out


def feminines(word: str) -> set[str]:
    out = {word + end for end in ("a", "ah", "aī", "i", "", "ama", "gāni", "āni")}
    if word.endswith("ay"):
        out |= {word[:-2] + end for end in ("aī", "e", "a", "i", "ī")}
    if word.endswith("ah"):
        out |= {word[:-2] + end for end in ("a", "aī", "ama")}
    if word.endswith("əh"):
        out |= {word[:-2] + end for end in ("a", "ah")}
    if word.endswith("ī"):
        out |= {word[:-1] + end for end in ("iya", "aī", "īa")}
    if word.endswith("e"):
        out |= {word[:-1] + end for end in ("ya", "iya", "aya")}
    if word.endswith("ā"):
        out.add(word + "ya")
    out.add(word[:-1] + "ama")
    return out


def presents(word: str) -> set[str]:
    out = set()
    for ending, news in (("edal", ("eʒī", "egī", "eʐī")), ("avul", ("avī",)), ("vul", ("avī", "vī")),
                         ("ūl", ("avī",)), ("ul", ("ī", "vī")), ("yil", ("yī",)), ("il", ("ī",)),
                         ("al", ("ī",))):
        if word.endswith(ending):
            out |= {word[:-len(ending)] + new for new in news}
    return out


def _stems(word: str) -> set[str]:
    return {word} | {word[:-len(end)] for end in ("edal", "avul", "dal", "tal", "vul", "al", "ul")
                     if word.endswith(end)}


_PREFIXES = ("", "vu", "u", "vubah", "vubahvu", "ubah", "bah", "bahvu", "v", "vuh")
# "X shah", "X bah wu-kṟṟī": tenses of a verb made from X with "become" or "make"
_LIGHT = re.compile(r"(?:bah)?(?:vu)?(?:kaɽ(?:ay)?|kɽ(?:ah|ī|alah)|kah|ka|kī|ʃah|ʃa|ʃvah|ʃva|ʃī|ʃhah|shah|ʃavay)$")


def _tense(words: list[str], form: str) -> bool:
    """Past, future and imperative keep the consonants of the infinitive's stem."""
    light = _LIGHT.search(form)
    if light:
        stem = skeleton(form[:light.start()])
        if any(skeleton(word).startswith(stem) for word in words):
            return True
    left = {skeleton(form[len(prefix):]).rstrip("h") for prefix in _PREFIXES
            if form.startswith(prefix)}
    stems = {skeleton(stem).rstrip("h") for word in words for stem in _stems(word)}
    return bool(left & (stems | {stem + end for stem in stems for end in ("ʒ", "g", "ʐ")}))


_SUFFIX = {"ī", "e", "aī", "ey", "ay", "i", "a", "ah", "ama", "ūnah", "ūna", "ān", "gān", "yān", "vī",
           "āvī", "yāvī", "tyāvī", "tīāvī", "vālī", "vālay", "tobūnah", "banduūnah", "hār", "ahār"}


def _one(kind: str, words: list[str], form: str) -> bool:
    if form in _SUFFIX or not form:
        return True
    if kind in ("pl", "fem"):                                 # endings replace two letters at most
        words = [w for w in words if fold(form).startswith(fold(w[:-2])[:-1])]
    if kind == "pl":
        wanted = {fold(form), fold(re.sub(r"ūna[kʧc]h?$", "ūnah", form))}
        females = (female for word in words for female in feminines(word))
        return any(wanted & {fold(x) for x in plurals(one)} for group in (words, females) for one in group)
    if kind == "fem":
        made = {fold(x) for word in words for x in feminines(word)}
        return bool({fold(form), fold(re.sub(r"(?<=a)[hk]$", "", form))} & made)
    if kind == "pres":
        return fold(form) in {fold(x) for word in words for x in presents(word)}
    if kind in ("past", "fut", "imp"):
        return _tense(words, form)
    # participles, verbal nouns: any ending on the stem of the infinitive
    made = skeleton(form)
    return any(made.startswith(skeleton(stem)) for word in words for stem in _stems(word)
               if skeleton(stem))


def regular(kind: str, words: list[str], roman: str, heads: list[str] = ()) -> bool:
    """Is this form of one of the words predictable?  ``heads`` are the spellings themselves.

    In a phrase each word may be inflected (*ṯṯola’h*, *ṯṯāla’h* …), so its words are also
    compared one by one.
    """
    if _one(kind, words, bare(roman)):
        return True
    for breaks in (r" +", r"[ -]+"):
        parts = [bare(x) for x in re.split(breaks, roman.strip()) if x]
        for head in heads:
            whole = [bare(x) for x in re.split(breaks, head.strip()) if x]
            if len(whole) == len(parts) > 1 and all(
                    fold(a) == fold(b) or _one(kind, [a], b) for a, b in zip(whole, parts)):
                return True
    return False


# ---------------------------------------------------------------- labels

_KINDS = (("s and pl", "pl"), ("s. and pl", "pl"), ("sing and pl", "pl"), ("sing. and pl", "pl"),
          ("s or pl", "pl"), ("s. or pl", "pl"), ("sing. or pl", "pl"), ("pl", "pl"), ("fem", "fem"),
          ("f", "fut"), ("masc", "masc"), ("pres. part", "prespart"), ("pr", "pres"),
          ("past part", "pp"), ("past. part", "pp"), ("part part", "pp"), ("past", "past"),
          ("imp", "imp"), ("act", "act"), ("verb", "vn"), ("sing", "sg"), ("inf", "inf"),
          ("aor", "aor"))


NAMES = {"pl": "plural", "sg": "singular", "fem": "feminine", "masc": "masculine", "pres": "present",
         "past": "past", "fut": "future", "imp": "imperative", "pp": "past participle", "vn": "verbal noun",
         "act": "active participle"}


def kind_of(label: str) -> str:
    """``Pl. (W.)`` → pl, ``(Fem.) (3rd)`` → fem, ``verb. n.`` → vn."""
    text = re.sub(r"\((?:W|E|w|e)\.?\)|\(\d[^)]*\)", "", label).strip(" .,;()").lower()
    text = re.sub(r"\s+", " ", text).replace("sing, and", "sing. and")
    if re.fullmatch(r"s(?:ing)?\. and p", text) or text.endswith((") pl", "fem. pl")):
        return "pl"
    if text.startswith("fut"):
        return "fut"
    for start, kind in _KINDS:
        if text.startswith(start):
            return kind
    if text.startswith("m"):
        return "masc"
    raise ValueError(f"unknown label of a form: {label!r}")
