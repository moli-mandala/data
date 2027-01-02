"""Take the endings of verbs and nouns off, so that a citation form meets the forms of other languages."""
from __future__ import annotations

import functools
import re

from .sounds import VOWELS, blurred, letters, single

# Endings of the form under which dictionaries list a verb, in the letters of sounds.py, by Language_ID.
VERB_ENDING = {
    "H": "a?n[Ao]$", "P": "a?n[Ao]$", "L": "a?n[Ao]?$", "S": "a?nu?$", "N": "(?:a?nu?|ai)$", "M": "neN?$",
    "G": "b[ou]?N?$|buN$", "Or": "ibA?$", "A": "(?:ib)?A$|iba$", "B": "(?:Ano|A|An|nA)$",
    "MB": "(?:aNta|a|An|A|na|ite|e|i)$", "Bhoj": "(?:al|b|el|e)$", "Mth": "(?:ab|al|b|eb)$", "Aw": "(?:ab|b)$",
    "OAw": "(?:aE|E|ai|ata|ana|ab|ahi|e|i)$", "Brj": "(?:a?n[AoO]|ibO|bO|E)$", "OH": "(?:a?n[AoO]|E|ai)$",
    "Pk": "(?:Ei|ei|ai|i)$", "Pa": "(?:Eti|eti|Ati|ati|oti)$",
}
OTHER_VERB_ENDING = "(?:a?n[AoeOuE]N?|a?n)$"


def is_verb(gloss: str, tags: str = "") -> bool:
    return "verb" in tags.split() or bool(re.match(r"\s*(?:\d+\.\s*)?to\s", gloss))


@functools.lru_cache(maxsize=100_000)
def verb_stem(form: str, language: str) -> str:
    """The stem of a verb in its citation form, without length and nasal vowels."""
    word = single(letters(form))
    stem = re.sub(VERB_ENDING.get(language, OTHER_VERB_ENDING), "", word)
    return blurred(stem if len(stem) >= 2 or len(stem) == 1 and stem in "AIUeo" else word)


# The endings of inflected verbs and nouns in texts and in lists of all kinds, longest first at each place.
VERB_FORM = re.compile(
    "(?:anahArA|anihArA|anahAra|anahAro|anahArI|anihAra|anihAro|anihArI|ihahiN|ihahi|ihaUN|aihaiN|aihE|aihO|ihE|ihO|"
    "abata|Abata|AbahiN|Abahi|Abahu|AbahuN|AbE|AbA|AbO|Abe|aNti|aNtA|aNta|ahiN|ahuN|ahi|ahu|ata|ati|atu|atA|atI|ate|atE|"
    "ato|ana|anA|ani|anI|anu|anE|aniN|aNnA|anAN|aNnAN|anaN|ano|anO|aba|abA|abE|ibO|iba|ibe|asi|asu|isi|esi|esu|Esi|egA|EgA|"
    "EgI|EgO|aNgA|ige|igO|iyA|iyAN|iyo|iyO|iyata|iyahu|iyahi|ijE|ijai|ije|IjE|IjA|IjO|iE|iai|iahi|ia|iA|iAN|iO|io|iu|iuN|"
    "iUN|iyE|iye|Inha|InhI|InhA|Inhe|InhE|yO|yau|yo|yA|yE|ye|ANnA|AnA|Ani|Ana|AnE|Ayo|AyO|AyA|Aye|AyE|AI|Ai|Ae|AeN|Aja|ai|"
    "aiN|EN|au|auN|ON|eN|oN|E|O|e|o|i|I|IN|iN|u|U|uN|UN|A|AN|a)$")
NOUN_FORM = re.compile(
    "(?:anhi|anha|anhe|anho|inha|inhi|ahiN|ahi|ihi|ahuN|ahu|aiN|EN|ehi|ani|anu|ana|ina|ini|uni|ai|au|E|O|e|o|eN|oN|ON|uN|"
    "UN|u|U|i|I|iN|IN|AN|AeN|iyA|iyAN|iyana|iyoN|hiN|hi|hu|hE|nhi|na|ni)$")


def verb_stems(form: str, language: str) -> list[str]:
    """The stem if this is the citation form of a verb, then every stem that it can have if it is an inflected one."""
    word = single(letters(form))
    out = [verb_stem(form, language)]
    for cut in range(len(word), max(0, len(word) - 8), -1):
        stem = word[:cut]
        if cut < len(word) and not VERB_FORM.fullmatch(word[cut:]) or len(stem) < 2 and stem not in tuple("AIUeo"):
            continue
        causative = len(stem) > 2 and stem[-2:] in ("Ab", "Ob", "eb", "ob", "Ib")
        for one in (stem, stem[:-1]) if causative else (stem,):
            if (key := blurred(one)) not in out:
                out.append(key)
    return out[:9]


def noun_stems(form: str) -> list[str]:
    """Every base that this noun or adjective can have, if it is an inflected form."""
    word = single(letters(form))
    out = []
    for cut in range(len(word) - 1, 1, -1):
        stem = word[:cut]
        if NOUN_FORM.fullmatch(word[cut:]) and len(stem.replace("N", "")) >= 2:
            for one in (stem, stem + "A") if stem[-1] not in VOWELS else (stem,):
                if (key := blurred(one)) not in out:
                    out.append(key)
    return out[:8]
