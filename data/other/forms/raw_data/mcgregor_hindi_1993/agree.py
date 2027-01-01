"""Do the Devanagari and the transliteration of a word say the same? The inherent a is left out, since only the transliteration shows it."""
from __future__ import annotations

import re
import unicodedata as U

import roman

ORDER = sorted(["ḵẖ", "kh", "gh", "ch", "jh", "ṭh", "ḍh", "th", "dh", "ph", "bh", "ṛh", "ai", "au", "r̥̄", "r̥", "ṛ", "ḡ", "ṅ", "ñ", "ṇ", "ṭ", "ḍ", "ś", "ṣ", "ḥ",
                "ṃ", "ṁ", "ḷ", "ā", "ī", "ū", *"kgcjtdnpbmyrlvshqzfaiueoăwx'"], key=len, reverse=True)
SIGN = re.compile("|".join(map(re.escape, ORDER)))
PLAIN = {"â": "ā", "ê": "e", "ô": "o", "î": "ī", "û": "ū", "ŏ": "o", "ĕ": "e", "ē": "e", "ō": "o", "ě": "e", "ẓ": "z", "ż": "z"}
NASALS = {"ṃ", "ṁ", "ṅ", "ñ", "ṇ", "n", "m"}


def spelled(tran: str) -> list[str]:
    """The letters of the transliteration, without its hyphens and without the inherent a."""
    word = U.normalize("NFC", tran).lower().replace("aû", "au").replace("aî", "ai")
    word = U.normalize("NFC", "".join(PLAIN.get(c, c) for c in word))
    return [s for s in SIGN.findall(re.sub(r"[-\s·]", "", word).replace("aï", "i").replace("aü", "u")) if s not in ("a", "ă", "'")]


def written(deva: str) -> list[str]:
    """The letters of the Devanagari without the inherent a; a nasal sign is ṃ."""
    out = []
    for part in re.split(r"[-\s]+", deva):
        for sound, kind in roman.letters(part):
            if kind == "X" or sound == "a":
                continue
            out.append("ṃ" if kind == "N" else sound)
    return out


def same(d: str, t: str) -> bool:
    return d == t or d == "ṃ" and t in NASALS or d in ("ṅ", "ñ", "ṇ", "n", "m") and t in ("ṃ", "ṁ") or d == "n" and t in ("ñ", "ṅ", "ṇ") and False


def agree(deva: str, tran: str) -> bool:
    """Word by word, so that ‹kh› in ‹ek hī› is not read as one letter."""
    words, said = (re.split(r"[-\s]+", x.strip("- ")) for x in (deva, tran))
    if len(words) != len(said):                       # DSAL writes a compound in one word in one script and in two in the other
        words, said = ["".join(words)], ["".join(said)]
    return all(len(x) == len(y) and all(map(same, x, y)) for x, y in ((written(d), spelled(t)) for d, t in zip(words, said)))
