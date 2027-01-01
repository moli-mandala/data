"""Find the Old Indo-Aryan words that McGregor names among the headwords of Turner's comparative dictionary (CDIAL)."""
from __future__ import annotations

import collections
import csv
import difflib
import re
import unicodedata as U
from dataclasses import dataclass
from pathlib import Path

SUP = dict(zip("¹²³⁴⁵⁶⁷⁸⁹", "123456789"))
SAME = (("ʰ", "h"), ("ē", "e"), ("ō", "o"), ("ṁ", "ṃ"), ("m̐", "ṃ"), ("r̥", "ṛ"), ("r̩", "ṛ"), ("l̥", "ḷ"), ("ŋ", "ṅ"), ("ï", "i"), ("ü", "u"))


@dataclass
class Headword:
    number: str
    form: str
    hom: str
    gloss: str
    star: bool
    main: bool


def skeleton(form: str) -> str:
    """A spelling that Turner and McGregor share: no accents, one nasal sign."""
    form = U.normalize("NFC", form.casefold().strip()).replace("ś", "ʃ")                                    # the accent of ś is a part of the letter
    form = "".join(c for c in U.normalize("NFD", form) if c not in "\u0300\u0301\u0302\u02cb")          # Turner prints kakṣyāˋ
    form = U.normalize("NFC", form).replace("ʃ", "ś")
    for a, b in SAME:
        form = form.replace(a, b)
    for nasal, before in (("ṅ", "[kg]"), ("ñ", "[cj]"), ("ṇ", "[ṭḍ]"), ("n", "[td]"), ("m", "[pb]")):
        form = re.sub(f"ṃ(?={before})", nasal, form)
    return re.sub(r"[^\w]+|[0-9_¹²³⁴⁵⁶⁷⁸⁹⁰]+", "", form)


class Turner:
    def __init__(self, root: Path):
        merged = {}
        for row in csv.reader((root / "cldf/merges.csv").open(encoding="utf-8", newline="")):
            merged[row[0]] = row[1]
        self.words, self.loose, self.hindi = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        self.by_number: dict[str, Headword] = {}
        with (root / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.reader(stream):
                number = row[1].split("-")[0]
                number = merged.get(number, number)
                if row[0] == "Indo-Aryan":
                    self.add(number, row[2], row[6] or "", row[3], not row[8].endswith("@variant"))
                elif row[0] == "H":
                    self.hindi[number].append((row[2], row[3]))
        with (root / "data/cdial/params.csv").open(encoding="utf-8", newline="") as stream:
            for number, name, _, text, *_ in csv.reader(stream):           # 136 entries, among them krṓśa and kāryà, have no headword in cdial.csv
                if number not in self.by_number and number not in merged:
                    before = text.split("[")[0]
                    gloss = re.search(r"'([^']+)'", before)
                    named = re.findall(r"<b>(.*?)</b>([¹²³⁴⁵⁶⁷⁸⁹]?)", before) + [(x, "") for x in re.findall(r"<i>([^<°]+)</i>-", before) if alike(x, name)]
                    for form, raised in named:
                        self.add(number, form.strip(".,- "), raised, gloss[1] if gloss else "", True)

    def add(self, number: str, form: str, raised: str, gloss: str, main: bool) -> None:
        m = re.match(r"\s*([¹²³⁴⁵⁶⁷⁸⁹])", raised) or re.search(r"([¹²³⁴⁵⁶⁷⁸⁹])$", form)
        word = Headword(number, form, SUP[m[1]] if m else "", gloss, form.lstrip().startswith("*"), main)
        self.words[skeleton(form)].append(word)
        self.loose[skeleton(form).replace("ś", "s")].append(word)
        self.by_number.setdefault(number, word)

    def find(self, form: str, star: bool = False, hom: str = "", ends=("", "a")) -> list[Headword]:
        """The headwords with this spelling, one for each number."""
        shapes = [skeleton(form) + e for e in ends]
        hits = next((h for x in shapes if (h := self.words.get(x))), []) or next((h for x in shapes if (h := self.loose.get(x.replace("ś", "s")))), [])       # Sanskrit has both śyāla- and syāla-
        if hom:
            hits = [h for h in hits if h.hom == hom] or hits
        hits = [h for h in hits if h.star == star] or hits
        hits = [h for h in hits if h.main] or hits
        return list({h.number: h for h in hits}.values())

    def lists(self, number: str, tran: str) -> bool:
        """Does Turner give the Hindi word ``tran`` under this number?"""
        return any(rough(form) == rough(tran) for form, _ in self.hindi.get(number, []))


def alike(one: str, two: str) -> bool:
    one, two = skeleton(one), skeleton(two)
    return one[:1] == two[:1] and difflib.SequenceMatcher(None, one, two).ratio() > .7


def rough(form: str) -> str:
    s = skeleton(form).replace("v", "b").replace("ṇ", "n").replace("ṃ", "").replace("ṛh", "ḍh").replace("ṛ", "ḍ")
    return re.sub("[nmṅña]", "", s)
