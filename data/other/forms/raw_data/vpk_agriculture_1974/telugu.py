"""Telugu script to the transcription of the database.

The dictionary writes the open vowels [æ] and [ǣ] with a bar under e and ē; entries.csv keeps the bar
as U+0331 after the vowel sign.  A final anusvara is m, one before a stop is the nasal of that stop.
"""

from __future__ import annotations

import re
import unicodedata

VOWELS = dict(zip("అఆఇఈఉఊఋఎఏఐఒఓఔ", ["a", "ā", "i", "ī", "u", "ū", "r̥", "e", "ē", "ai", "o", "ō", "au"]))
SIGNS = dict(zip("ాిీుూృెేైొోౌ", ["ā", "i", "ī", "u", "ū", "r̥", "e", "ē", "ai", "o", "ō", "au"]))
CONSONANTS = {
    "క": "k", "ఖ": "kʰ", "గ": "g", "ఘ": "gʰ", "ఙ": "ŋ", "చ": "c", "ఛ": "cʰ", "జ": "j", "ఝ": "jʰ", "ఞ": "ñ",
    "ట": "ṭ", "ఠ": "ṭʰ", "డ": "ḍ", "ఢ": "ḍʰ", "ణ": "ṇ", "త": "t", "థ": "tʰ", "ద": "d", "ధ": "dʰ", "న": "n",
    "ప": "p", "ఫ": "pʰ", "బ": "b", "భ": "bʰ", "మ": "m", "య": "y", "ర": "r", "ఱ": "ṟ", "ల": "l", "ళ": "ḷ",
    "వ": "v", "శ": "ś", "ష": "ṣ", "స": "s", "హ": "h",
}
VIRAMA, ANUSVARA, VISARGA, BAR, JOINER = "\u0c4d", "\u0c02", "\u0c03", "\u0331", "\u200c"
OPEN = {"e": "æ", "ē": "ǣ"}
NASALS = (("కఖగఘ", "ŋ"), ("చఛజఝ", "ñ"), ("టఠడఢ", "ṇ"), ("తథదధన", "n"), ("పఫబభమ", "m"))
HIATUS = re.compile("(?<=[\u0c00-\u0c7f])(?=[అ-ఔ])")


def transcribe(text: str) -> str:
    """The romanised word.  A vowel letter inside a word begins its second part: uppara-inām, not upparainām."""
    text = HIATUS.sub("-", unicodedata.normalize("NFC", text))
    out: list[str] = []
    position = 0
    while position < len(text):
        sign, after = text[position], text[position + 1:position + 2]
        if sign in VOWELS:
            out.append(VOWELS[sign])
        elif sign in CONSONANTS:
            out.append(CONSONANTS[sign])
            if after and after in SIGNS:
                out.append(SIGNS[after])
                position += 1
            elif after == VIRAMA:
                position += 1
            else:
                out.append("a")
        elif sign == ANUSVARA:
            following = text[position + 1:].lstrip(JOINER)[:1]
            out.append(next((nasal for stops, nasal in NASALS if following and following in stops), "m"))
        elif sign == VISARGA:
            out.append("ḥ")
        elif sign == BAR:
            out[-1] = OPEN[out[-1]]
        elif sign in " -":
            out.append(sign)
        elif sign != JOINER:
            raise ValueError(f"{sign!r} in {text!r}")
        position += 1
    return unicodedata.normalize("NFC", "".join(out))
