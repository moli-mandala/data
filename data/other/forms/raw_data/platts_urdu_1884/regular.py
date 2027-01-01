"""How well a Hindi word fits a Sanskrit one: as its regular descendant, or as a learned loan from it.

``Regular(repository).distance(headword, word)`` runs the repository's own sound changes for Hindi
(``sound_changes/rules/OIA-H.sc``) on a CDIAL headword, with the endings that Hindi words often add, and
gives the share of sounds in which the nearest outcome differs from the word: 0.0 is a regular descendant.

``learned(sanskrit, word)`` does the same for the few changes that a loan from Sanskrit undergoes in Hindi:
the last vowel is lost, clusters are broken up by a vowel, ś becomes s, v becomes b.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


class Regular:
    def __init__(self, repository: Path, chain: str = "H"):
        for folder in (repository, repository / "sound_changes"):
            if str(folder) not in sys.path:
                sys.path.append(str(folder))
        import evaluate
        import sca

        self.ev, self.sca = evaluate, sca
        path = str(repository / f"sound_changes/rules/OIA-{chain}.sc")
        self.rules, _tails = sca.load_rules_full(path)
        self.meta = sca.load_meta(path)
        self.known: dict[tuple[str, bool], list[tuple[str, ...]]] = {}

    def outcomes(self, headword: str, verb: bool) -> list[tuple[str, ...]]:
        """What the sound changes make of a headword, with each ending it may have taken."""
        key = (headword, verb)
        if key not in self.known:
            sca, ev = self.sca, self.ev
            tokens = sca.tokenize(headword)
            out = []
            if tokens:
                word = sca.Word(tokens, ev.word_flags(headword, tokens, ["to do"] if verb else [""]))
                for name, form in ev.menu(word, self.meta.get("ext_menu", ()), self.meta.get("verb_menu", ())):
                    if name.startswith("v:") and not verb:
                        continue
                    out += [sca.canon(sca.deacc_pred(sca.realize(f, "chain"))) for f, _skipped in sca.apply_rules_multi(self.rules, form)]
            self.known[key] = list(dict.fromkeys(out))
        return self.known[key]

    def distance(self, headword: str, word: str, verb: bool = False) -> float:
        gold = self.sca.gold_tokens(word, self.meta["gold_drop"])
        if not gold:
            return 1.0
        return min((self.sca.edit_distance(o, gold) / max(len(o), len(gold), 1) for o in self.outcomes(headword, verb)), default=1.0)


# ------------------------------------------------------------------------------------ learned loans

SOUNDS = re.compile(r"ai|au|(?:kh|gh|ch|jh|ṭh|ḍh|th|dh|ph|bh|ṛh|[kgcjṭḍtdpbṛ]ʰ)|.")
SAME = {("v", "b"), ("ś", "s"), ("ṣ", "s"), ("ṣ", "kʰ"), ("ṇ", "n"), ("y", "j"), ("ḷ", "l"), ("ṅ", "ŋ"), ("ṃ", "n"), ("ṃ", "m"), ("ṃ", "ŋ"),
        ("ṃ", "ñ"), ("ṃ", "ṇ"), ("ṃ", "~"), ("ñ", "~"), ("ṅ", "~"), ("ṇ", "~"), ("n", "~"), ("m", "~"), ("ḥ", "h"), ("i", "ī"), ("u", "ū"),
        ("ī", "i"), ("ū", "u"), ("ṛ", "r"), ("ḍ", "ṛ"), ("ḍʰ", "ṛʰ"), ("a", "i"), ("a", "u"), ("b", "v"), ("ai", "e"), ("au", "o"), ("n", "ṇ"), ("s", "ś"),
        ("l", "r"), ("r", "l"), ("au", "au")}


def sounds(form: str) -> list[str]:
    import unicodedata
    form = unicodedata.normalize("NFC", form)
    form = re.sub("([kgcjṭḍtdpbṛ])h", r"\1ʰ", form)
    form = re.sub("\u0303", "~", unicodedata.normalize("NFD", form))
    form = unicodedata.normalize("NFC", form)
    form = re.sub("[ʿʼ ˘-]", "", form.replace("ĕ", "e").replace("ŏ", "o"))
    return SOUNDS.findall(form)


def learned(sanskrit: str, word: str) -> float:
    """The share of sounds in which ``word`` differs from ``sanskrit`` as Hindi borrows it."""
    a = sounds(re.sub("[ḥ]$", "", sanskrit))
    b = sounds(word)
    if a[-1:] == ["a"] or a[-1:] == ["ṃ"]:
        a = a[:-1] if a[-1] == "a" else a[:-2]
    # kṣ is written ch, cch or kh in such words, jñ gy
    joined = []
    i = 0
    while i < len(a):
        pair = "".join(a[i:i + 2])
        if pair == "kṣ":
            joined.append("kṣ"); i += 2
        elif pair == "jñ":
            joined.append("jñ"); i += 2
        else:
            joined.append(a[i]); i += 1
    a = joined
    vowels = set("aāiīuūeoṛ") | {"ai", "au"}

    def swap(x: str, y: str) -> float:
        if x == y or (x, y) in SAME:
            return 0.0
        if x == "kṣ" and y in ("cʰ", "kʰ", "ṣ"):
            return 0.0
        if x == "jñ" and y == "g":
            return 0.0
        return 1.0

    row = [0.0]
    for j, y in enumerate(b, 1):
        row.append(row[-1] + 1)
    for i, x in enumerate(a, 1):
        new = [row[0] + 1]
        for j, y in enumerate(b, 1):
            broken = y in ("a", "i", "u") and 1 < j < len(b) and i < len(a) and a[i - 1] not in vowels and a[i] not in vowels      # a cluster broken up
            double = j > 1 and b[j - 1] == b[j - 2] or x in ("kṣ",) and y in "ck" or x == "jñ" and y == "y"
            best = min(row[j - 1] + swap(x, y), row[j] + (0.0 if x == "ḥ" else 0.5 if x == "a" else 1.0),
                       new[j - 1] + (0.0 if broken or double else 1.0))
            if x == "ṛ" and j > 1 and y == "r":
                best = min(best, row[j - 1])
            if x == "ṛ" and j > 1 and b[j - 2] == "r" and y in ("i", "u", "a"):
                best = min(best, row[j - 2] if j >= 2 else best)
            if x == "ṛ" and j > 1 and b[j - 2] in ("i", "a", "u") and y == "r":
                best = min(best, row[j - 2])
            new.append(best)
        row = new
    return row[-1] / max(len(a), len(b), 1)
