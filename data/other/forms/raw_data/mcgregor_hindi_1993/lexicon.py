"""The headwords of McGregor's dictionary, to look up the words that he names in Devanagari."""
from __future__ import annotations

import collections
import csv
import re
import unicodedata as U
from pathlib import Path

from latin import Latin

SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def nfc(s: str) -> str:
    return re.sub(r"\s+", " ", U.normalize("NFC", re.sub(r"</?(?:deva|i|shw|sp)>", "", s))).strip()


def key(deva: str) -> str:
    """A spelling without what McGregor writes now one way, now the other: hyphens, dots, ं for a nasal."""
    s = U.normalize("NFD", nfc(deva)).replace("\u093c", "").replace("-", "").replace("\u200d", "").replace("\u200c", "").replace(" ", "")
    s = re.sub(r"[ङञणनम]्(?=[क-म])", "ं", s)
    return s.replace("ँ", "ं").rstrip("्")


def sound(tran: str) -> str:
    """The transliteration without hyphens and without what varies from place to place."""
    s = U.normalize("NFC", re.sub(r"<[^>]*>", "", tran).casefold())
    for a, b in (("ă", "a"), ("â", "ā"), ("ê", "e"), ("ô", "o"), ("î", "ī"), ("û", "ū"), ("ṁ", "ṃ")):
        s = s.replace(a, b)
    for nasal, before in (("ṅ", "[kg]"), ("ñ", "[cj]"), ("ṇ", "[ṭḍ]"), ("n", "[td]"), ("m", "[pb]")):
        s = re.sub(f"ṃ(?={before})", nasal, s)
    return re.sub(r"[-·'\s()]", "", s)


def slips(deva: str, tran: str) -> str:
    """Two mistakes that DSAL makes everywhere in the transliteration, and the raised ring for a missing vowel."""
    n = U.normalize("NFD", deva)
    if "ग़" in n:
        tran = tran.replace("G", "ḡ")
    if "ख़" in n:
        tran = tran.replace("K", "ḵẖ")
    if re.search("ंज|ञ्ज", n):
        tran = re.sub("(?<!j)ñ(?!-?[jc])", "ñj", tran)
    return tran


class Lexicon:
    def __init__(self, articles, repairs):
        """``repairs``: {(page, Devanagari, transliteration): (right Devanagari, right transliteration)}."""
        self.exact, self.loose, used = collections.defaultdict(list), collections.defaultdict(list), set()
        for a in articles:
            a.deva, a.tran = nfc(a.deva), nfc(a.tran)
            fixed = repairs.get((int(a.page), a.deva, a.tran))
            if fixed:
                used.add((int(a.page), a.deva, a.tran))
                a.deva, a.tran = fixed
            a.tran = slips(a.deva, a.tran)
            a.hom = re.sub(r"\D", "", a.hom)
            self.exact[a.deva.strip("-")].append(a)
            self.loose[key(a.deva)].append(a)
        self.unused = set(repairs) - used
        self.sound, self.dull = collections.defaultdict(list), collections.defaultdict(list)
        for a in articles:
            self.sound[sound(a.tran)].append(a)
            self.dull[sound(a.tran).replace("a", "")].append(a)
        self.latin = Latin(self)

    def find(self, deva: str, hom: str = "") -> list:
        """The articles that a word in Devanagari can mean; ``hom`` is the raised number before it."""
        d = nfc(deva).strip("- ")
        found = self.exact.get(d) or self.loose.get(key(d), []) or (self.find(d[:-1]) if d.endswith("ः") else [])        # आयुः
        if hom:
            found = [a for a in found if a.hom == hom] or found
        return found

    def by_roman(self, tran: str, hom: str = "") -> list:
        """The articles that a word in McGregor's transliteration can mean."""
        found = self.sound.get(sound(tran)) or self.dull.get(sound(tran).replace("a", ""), [])
        if hom:
            found = [a for a in found if a.hom == re.sub(r"\D", "", hom)] or found
        return found

    def spell(self, deva: str, first: str = "", first_tran: str = "", origin: str = "") -> str:
        """The transliteration of a word or phrase that the book has in Devanagari only."""
        return self.latin.phrase(deva, first, first_tran, origin)


def read_repairs(path: Path) -> dict[tuple[int, str, str], tuple[str, str]]:
    """headwords.csv: {(page, Devanagari, transliteration): (the right ones)}."""
    with path.open(encoding="utf-8", newline="") as handle:
        return {(int(row["Page"]), row["Native"], row["Roman"]): (row["Right_Native"], row["Right_Roman"]) for row in csv.DictReader(handle)}
