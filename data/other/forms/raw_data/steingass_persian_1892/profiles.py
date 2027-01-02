"""Write the sound profile conversion/steingass-persian.txt: Steingass's roman letters in the spelling of this project.

The letters of the Arabic script that Persian speaks alike become one sound (ṣ, s̤, s; ẕ, z, ẓ, z̤), as for the Persian and
Arabic words of Platts's Urdu dictionary.  ``e`` and ``o`` are the long majhūl vowels.
"""
from __future__ import annotations

import csv
import unicodedata
from pathlib import Path

PROFILE = Path(__file__).resolve().parents[5] / "conversion/steingass-persian.txt"
VOWELS = {"a": "a", "ā": "ā", "á": "ā", "i": "i", "ī": "ī", "u": "u", "ū": "ū", "e": "ē", "ĕ": "e", "o": "ō", "ai": "ai", "au": "au"}
CONSONANTS = {
    "b": "b", "p": "p", "t": "t", "t̤": "t", "j": "j", "ch": "c", "ḥ": "h", "ḵẖ": "x", "d": "d", "r": "r", "z": "z", "ẕ": "z", "ẓ": "z", "z̤": "z",
    "zh": "ź", "s": "s", "s̤": "s", "ṣ": "s", "sh": "ś", "ʻ": "ʿ", "g̠ẖ": "ɣ", "f": "f", "q": "q", "k": "k", "g": "g", "l": "l", "m": "m", "n": "n",
    "ṃ": "m", "w": "v", "v": "v", "h": "h", "y": "y",
}
OTHERS = {
    "ẉ": "",                                            # ḵẖẉāb: written, not spoken
    "sˌh": "sh", "zˌh": "zh",                           # two letters, where sh and zh are one
    "-": "-", " ": "#",
}


def rules() -> dict[str, str]:
    out = {**VOWELS, **CONSONANTS, **OTHERS, "ʼ": "", "ʼʼ": "ʼʼ", "ʼll": "ll"}         # hamza is silent between vowels
    for letter, sound in CONSONANTS.items():
        out[letter + "ʼ"] = sound + "ʼ"
        out["ʼ" + letter] = "ʼ" + sound
        out["ʼ" + letter + "-"] = sound + "-"           # the article: "bi ʼl-jumla", "baina ʼs-sut̤ūr"
    return {unicodedata.normalize("NFC", letters): sounds for letters, sounds in out.items()}


def write(path: Path = PROFILE) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["Grapheme", "IPA"])
        writer.writerows(sorted(rules().items(), key=lambda rule: (len(rule[0]), rule[0])))


if __name__ == "__main__":
    write()
