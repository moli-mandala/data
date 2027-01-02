"""The form of each word of a verb article: the root, the root with its preverbs, and their causatives, participles and so on.

The book prints most of them in part: ``KṢIP … pp. {kṣiptá}; cs. {kṣepaya} … {ud,} throw up: pp. raised``. What it leaves out is taken from
the simple verb, utkṣipta, or from another combination of the same article."""
from __future__ import annotations

import csv
import re
from pathlib import Path

from prefix import joined
from spelling import bare, nfc, solid, sounds
from verbs import Unit, VerbArticle, skeleton

SANDHI = {"ud": ("ud", "ut", "uc", "uj", "uṭ", "uḍ", "ul", "un"), "nis": ("nir", "niṣ", "niś", "niḥ", "nis", "nī"), "sam": ("saṃ", "sam", "saṅ", "sañ", "san", "sā"),
          "pra": ("pra", "prā", "pre", "pro", "prai"), "parā": ("parā", "pare"), "ā": ("ā", "e", "o", "ai"), "vi": ("vi", "vy", "vī"), "prati": ("prati", "praty", "pratī"), "anu": ("anu", "anv", "anū"),
          "abhi": ("abhi", "abhy", "abhī"), "adhi": ("adhi", "adhy", "adhī"), "ati": ("ati", "aty", "atī"), "upa": ("upa", "upā", "upe", "upo", "upai"), "apa": ("apa", "apā", "ape", "apo"),
          "ava": ("ava", "avā", "ave", "avo"), "api": ("api", "apy", "apī"), "pari": ("pari", "pary", "parī"), "ni": ("ni", "ny", "nī"), "antar": ("antar",), "pi": ("pi",),
          "tiras": ("tiro", "tiras", "tira"), "puras": ("puro", "puras", "pura"), "āvis": ("āvir", "āviṣ"), "acchā": ("acchā",), "accha": ("accha",), "alam": ("alaṃ", "alam"), "aram": ("araṃ", "aram"),
          "saha": ("saha",), "palā": ("palā",), "pali": ("pali",), "dus": ("dur", "duṣ", "duś", "duḥ", "dus")}


def by_hand() -> dict[tuple[str, str, str, str], str]:
    """Forms that the book leaves out and that no rule gives: of ``KRĪ … pp. bought`` it is krīta. Without preverbs they hold for all
    combinations of the article as well."""
    with open(Path(__file__).with_name("forms.csv"), encoding="utf-8", newline="") as f:
        return {(r["Article"], r["Preverbs"], r["Stem"], r["Kind"]): r["Form"] for r in csv.DictReader(f)}


BY_HAND = by_hand()


def split(forms: list[str]) -> list[str]:
    """‹śrātá, śṛtá›, ‹céki(t)te› one by one and without brackets."""
    return [x for form in forms for part in re.split(r",| or | ", form) if (x := re.sub(r"[()\[\]¹²³*]", "", part).strip(" .;:"))]


class Forms:
    def __init__(self, article: VerbArticle):
        self.article = article
        self.root = re.sub(r"[()]", "", nfc(article.root).lower())
        self.verb = getattr(article, "stem", self.root)                      # varṇaya, of which the participle is varṇ-ita
        self.bare = re.sub(r"[-‿ ]", "", bare(solid(self.root)))
        present = next((f for u in article.units if not u.pre and not u.stem and u.kind == "verb" for f in re.findall(r"[^\s\[\];,()]+a(?=[\];, ]|$)", nfc(" ".join(u.grammar)))), "")
        self.present = present if present and not present.startswith("-") else ""                   # hása in ‹class 1 active hása›
        self.simple: dict[tuple[str, str], list[str]] = {}
        for u in article.units:                        # the simple verb first, then the combinations that print the stem alone
            if not u.pre:
                self.simple.setdefault((u.stem, u.kind), []).extend(self.full(f) for f in split(u.forms) if f.strip("-"))
        for u in article.units:
            if u.pre:
                for f in split(u.forms):
                    alone = f if f.startswith("-") else self.without(u.pre, f)
                    if alone:
                        self.simple.setdefault((u.stem, u.kind), []).append(re.sub("^[-‿]", "", bare(alone)))

    def full(self, form: str) -> str:
        """‹-itá› after the root"""
        if bare(form) == "-māna" and self.present:     # ‹{rejáya}: pr. pt. {-māna}›
            return f"{self.present}-māna"
        if re.fullmatch("-(?:i-?ta|aya|māna|āna)", bare(form)):
            return self.root + form
        if re.fullmatch("i-?ta", bare(form)) and self.verb != self.root:       # ‹surabha-ya, den. perfume: pp. ita›
            return f"{self.root}-{'y-' * self.root.endswith('ā')}ita"
        return re.sub("^[-‿]", "", form)

    def without(self, pre: tuple[str, ...], form: str) -> str:
        """What is left of a printed form when its preverbs are taken away, or nothing."""
        rest = form
        for preverb in pre:
            low = bare(rest)
            cut = next((x for x in sorted(SANDHI.get(preverb, (preverb,)), key=len, reverse=True) if re.sub("[-‿]", "", low).startswith(x)), None)
            if cut is None:
                return ""
            n, left = 0, len(cut)                      # the hyphens between the sounds do not count
            units = re.findall(r"[-‿]|[^-‿]", rest if len(rest) == len(low) else low)
            while left:
                left -= units[n] not in "-‿"
                n += 1
            rest = "".join(units[n:]).lstrip("-‿")
        return rest

    def printed(self, pre: tuple[str, ...], form: str) -> str:
        """A form that the book prints without a hyphen before it, with its preverbs: it holds them, ‹{ud,} pp. {ucchrita}›, or only
        the last ones, or none, ‹{abhi,} pp. {arhita}›."""
        low = re.sub("[-‿]", "", bare(form))
        for i, preverb in enumerate(pre):
            ways = SANDHI.get(preverb, (preverb,))
            if low.startswith(ways) and not (self.bare.startswith(ways) and skeleton(self.without((preverb,), form))[:1] != skeleton(self.bare)[:1]):
                return joined(pre[:i], form) if i else form
        return joined(pre, self.full(form), self.bare)

    def further(self, u: Unit) -> dict[str, str]:
        """The other forms that the book prints beside the first, ‹cs. {rohaya} (V., C.), {ropaya} (C.)›, and each of them in full. An ending
        alone is none, ‹{kṣapaya-ti, -te}›, and what stands beside a whole word is whole itself: ‹{adhiṣṭhita, dhiṣṭhita}›."""
        first, *rest = (split(u.forms) if u.of is None else []) or [""]
        rest = [f for f in rest if len(re.sub(r"\W", "", bare(f))) > 3]
        whole = not first.startswith("-") and self.printed(u.pre, first) == first if rest and u.pre else False
        return {f: self.full(f) if not u.pre else joined(u.pre, self.full(f), self.bare) if f.startswith("-") else f if whole else self.printed(u.pre, f) for f in rest}

    def of(self, u: Unit) -> tuple[str, str]:
        """The form of a unit, and where it is from: printed, joined, simple or missing."""
        if u.of is not None:                           # ‹vyakta: -m›
            base, source = self.of(u.of)
            end = u.forms[0].lstrip("-")
            return f"{base[:-1]}ā" if end == "ā" else f"{base}-{end}", source
        if (hand := BY_HAND.get((self.article.article.number, " ".join(u.pre), u.stem, u.kind))):
            return hand, "by hand"
        if u.pre and (hand := BY_HAND.get((self.article.article.number, "", u.stem, u.kind))) and not split(u.forms):
            return joined(u.pre, hand, self.bare), "by hand"
        printed = split(u.forms)
        if u.kind == "verb" and not u.stem and not printed:
            return joined(u.pre, bare(self.verb)) if u.pre else self.verb, "joined"
        if printed:
            first = printed[0]
            if not u.pre:
                return self.full(first), "printed"
            return joined(u.pre, self.full(first), self.bare) if first.startswith("-") else self.printed(u.pre, first), "printed"
        known = [f for f in self.simple.get((u.stem, u.kind), ()) if not (u.pre and u.kind == "ger" and bare(f).endswith("tvā"))]          # ‹gṛhītvā›, but ‹ava-gṛhya›
        if known:
            return joined(u.pre, bare(known[0]), self.bare) if u.pre else known[0], "simple"
        return "", "missing"
