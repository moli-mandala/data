"""Malayalam script of DSAL's Gundert: repair of its encoding, transliteration, and Gundert's own romanisation."""

from __future__ import annotations

import re
import unicodedata

CHILLU = {"ണ": "ൺ", "ന": "ൻ", "ര": "ർ", "ല": "ൽ", "ള": "ൾ", "ക": "ൿ"}
CONSONANTS = {
    "ക": "k", "ഖ": "kh", "ഗ": "g", "ഘ": "gh", "ങ": "ṅ", "ച": "c", "ഛ": "ch", "ജ": "j", "ഝ": "jh", "ഞ": "ñ",
    "ട": "ṭ", "ഠ": "ṭh", "ഡ": "ḍ", "ഢ": "ḍh", "ണ": "ṇ", "ത": "t", "ഥ": "th", "ദ": "d", "ധ": "dh", "ന": "n",
    "പ": "p", "ഫ": "ph", "ബ": "b", "ഭ": "bh", "മ": "m", "യ": "y", "ര": "r", "റ": "ṟ", "ല": "l", "ള": "ḷ",
    "ഴ": "ḻ", "വ": "v", "ശ": "ś", "ഷ": "ṣ", "സ": "s", "ഹ": "h",
}
SIGNS = {
    "ാ": "ā", "ി": "i", "ീ": "ī", "ു": "u", "ൂ": "ū", "ൃ": "r̥", "ൄ": "r̥̄", "െ": "e", "േ": "ē", "ൈ": "ai",
    "ൊ": "o", "ോ": "ō", "ൌ": "au", "ൗ": "au", "ൢ": "l̥", "ൣ": "l̥̄",
}
VOWELS = {
    "അ": "a", "ആ": "ā", "ഇ": "i", "ഈ": "ī", "ഉ": "u", "ഊ": "ū", "ഋ": "r̥", "ൠ": "r̥̄", "ഌ": "l̥", "ൡ": "l̥̄", "എ": "e",
    "ഏ": "ē", "ഐ": "ai", "ഒ": "o", "ഓ": "ō", "ഔ": "au",
}
FINALS = {"ൺ": "ṇ", "ൻ": "n", "ർ": "r", "ൽ": "l", "ൾ": "ḷ", "ൿ": "k", "ം": "ṁ", "ഃ": "ḥ"}
VIRAMA = "്"
LETTER = "\u0d02-\u0d65\u0d7a-\u0d7f"


def repair(text: str) -> str:
    """Undo DSAL's systematic ways of typing the old orthography; the spelling itself stays Gundert's."""
    text = text.replace("ඃ", "ഃ").replace("\u200c", "")
    text = re.sub("[൦ം]രം", "ഈ", text)                                  # ൟ, the old letter for ī, typed as three
    text = re.sub("്\u200d+(?=്)", "", text)                             # a final letter that carries a second virama
    text = re.sub("([ണനരലളക])്\u200d+", lambda m: CHILLU[m.group(1)], text)
    text = text.replace("\u200d", "")
    text = unicodedata.normalize("NFC", text)
    text = re.sub(f"(?<=[{LETTER}])൪(?![൦-൯])", "ർ", text)               # digits typed for the letters they look like
    text = re.sub(f"(?<=[{LETTER}])൯(?![൦-൯])", "ൻ", text)
    text = re.sub(f"(?<=[{LETTER}])൦(?![൦-൯])", "ം", text)
    text = re.sub("റ([െേൈ])റ(ാ?)", lambda m: "റ്റ" + unicodedata.normalize("NFC", m.group(1) + m.group(2)), text)
    text = re.sub("ൻ([െേ])റ", r"ൻറ\1", text)                            # vowel signs typed where they stand in print
    text = text.replace("ററ", "റ്റ").replace("ളള", "ള്ള").replace("ന്പ", "മ്പ").replace("ല്ള", "ല്ല")
    text = text.replace("എെ", "ഐ").replace("ഒാ", "ഓ").replace("അാ", "ആ").replace("ആാ", "ആ").replace("േൗ", "ൌ")
    text = re.sub("റ്റ([ഉഇ])", lambda m: "റ്റ" + {"ഉ": "ു", "ഇ": "ി"}[m.group(1)], text)
    text = re.sub("([െേ])ൃ", r"്യ\1", text)                             # ൃ typed for the hook that stands for ya
    text = re.sub(f"ൃ(?=ാ|[ംൻ](?![{LETTER}]))", "്യ", text)
    text = text.replace("്യ്ര", "്ര്യ").replace("ധൻമ്മ", "ധർമ്മ")
    text = re.sub("്(?=[ാിീൂൃെേൈൊോൌം])", "", text)
    text = re.sub(f"(?<=[{LETTER}])(?<![ംൻർൽൾൺ]):(?=[കഖപഫശഷസ])", "ഃ", text)        # visarga typed as a colon
    text = re.sub(f"(?<![{LETTER}])(ദു|അന്ത|പ്രാത|ബഹി|വയ|അധ|മന): (?=[{LETTER}])", r"\1ഃ", text)
    return text


def syllables(word: str) -> list[tuple[str, str]]:
    """(letters, vowel) of a Malayalam word; the vowel is "" before another consonant and "്" at a final half-u."""
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(word):
        c = word[i]
        if c in CONSONANTS:
            following = word[i + 1] if i + 1 < len(word) else ""
            if following == VIRAMA:
                after = word[i + 2] if i + 2 < len(word) else ""
                out.append((c, "" if after in CONSONANTS and after else VIRAMA))
                i += 2
            elif following in SIGNS and following:
                out.append((c, SIGNS[following]))
                i += 2
            else:
                out.append((c, "a"))
                i += 1
            continue
        out.append((c, VOWELS.get(c, "")))
        i += 1
    return out


def transliterate(text: str, final: str = "") -> str:
    """Malayalam script → the Dravidianist transcription of the DEDR; a final virama is written ``final``.

    Not after y, ḻ and ṟ: Gundert's own romanisation has kāy, kīḻ and attāṟ, but irumbụ with the half-u.
    """
    out = []
    for letter, vowel in syllables(text):
        if letter in CONSONANTS:
            if vowel == VIRAMA:
                vowel = "" if letter in "യഴറ" else final
            out.append(CONSONANTS[letter] + vowel)
        elif letter in VOWELS:
            out.append(vowel)
        else:
            out.append(FINALS.get(letter, letter))
    return "".join(out)
