"""Find the words that a word of the dictionary refers to, is a form of, or is made of."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

from describe import EMPTY_ARTICLE, POINTER, depths, short_meaning
from extract import HERE, read_table
from entries import TARGET, Dictionary, Entry, Relation, clean_roman, words_of
from script import fits, letters

FOLD = [("ḵẖ", "x"), ("g̠ẖ", "ɣ"), ("ch", "c"), ("sh", "ś"), ("zh", "j"), ("t̤", "t"), ("s̤", "s"), ("z̤", "z"), ("ḥ", "h"), ("ṣ", "s"), ("ẓ", "z"), ("ẕ", "z"),
        ("ẉ", ""), ("ṃ", "n"), ("v", "w"), ("á", "ā"), ("aww", "auw"), ("uww", "ūw"), ("ayy", "aiy"), ("iyy", "īy"), ("ʼ", ""), ("ʻ", ""), ("ˌ", ""), ("-", ""), (" ", "")]
FOLD = [(unicodedata.normalize("NFC", a), b) for a, b in FOLD]
PLACES = {**dict.fromkeys("kqgxɣh", "k"), **dict.fromkeys("td", "t"), **dict.fromkeys("pbfw", "p"), **dict.fromkeys("szś", "s"), **dict.fromkeys("cj", "c"),
          **dict.fromkeys("nm", "n"), **dict.fromkeys("rl", "r"), "y": "y"}


# how a word that is formed from another one is marked; "comparative" and "agent" have no tag in Jambu
FORMED_TAG = {"pl f": "pl f", "pl": "pl", "du": "du", "f": "f", "diminutive": "diminutive", "neg impv": "neg impv", "impv": "impv", "caus": "caus", "pass": "pass",
              "participle": "participle", "neg": "neg", "pret": "pret", "inf": "inf", "obl": "obl", "voc": "voc", "aor": "aor", "tr": "tr", "comp": "", "agent": ""}


def foreign(entry: Entry) -> str:
    """The language that the book names for the whole word: "A", "T", "G" …; "" for Persian words and mixed ones."""
    return " ".join(letter for letter in entry.letter.split() if letter.isupper() and letter != "P")


@lru_cache(maxsize=None)
def fold(form: str) -> str:
    """A roman form without the signs that only tell letters of the Arabic script apart."""
    for a, b in FOLD:
        form = form.replace(a, b)
    return re.sub("aw(?![aiuāīūeo])", "au", re.sub("ay(?![aiuāīūeo])", "ai", form))


@lru_cache(maxsize=None)
def skeleton(form: str) -> str:
    return re.sub(r"(.)\1+", r"\1", "".join(PLACES.get(ch, "") for ch in re.sub(r"n(?=[bpw])", "n", fold(form))))


def steps(one: str, other: str) -> int:
    row = list(range(len(other) + 1))
    for i, a in enumerate(one, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(other, 1):
            last, row[j] = row[j], last if a == b else 1 + min(last, row[j], row[j - 1])
    return row[-1]


@lru_cache(maxsize=None)
def alike(one: str, other: str) -> bool:
    """Whether two roman forms can be spellings or pronunciations of one word, rather than two words of one meaning."""
    a, b = fold(one), fold(other)
    if a == b or steps(a, b) <= max(1, .34 * max(len(a), len(b))):
        x, y = skeleton(one), skeleton(other)
        return x == y or bool(x and y) and steps(x, y) <= max(1, .34 * max(len(x), len(y)))
    x, y = skeleton(one), skeleton(other)
    return len(x) > 1 and x == y


def same_word(one: str, other: str) -> bool:
    """Whether two spellings in one article are spellings of one word.  The members of compounds are compared one by one:
    āb-dār and āb-dān, siyāh-ḵẖāna and siyāh-ḵẖaima are two words although they differ in one or two letters."""
    def same(x: str, y: str) -> bool:
        far = steps(fold(x), fold(y))
        return x == y or far <= 1 and min(len(skeleton(x)), len(skeleton(y))) > 2 or bool(skeleton(x)) and skeleton(x) == skeleton(y) and far <= max(1, .34 * max(len(x), len(y)))

    a, b = re.split(r"[\s-]+", one), re.split(r"[\s-]+", other)
    return all(map(same, a, b)) if len(a) == len(b) > 1 else alike(one, other)


@lru_cache(maxsize=None)
def consonants(form: str) -> str:
    """The sounds of a form without its short vowels (but for the sign of one at the beginning) and without doubled letters."""
    form = re.sub("(?<=[aiuāīūeo])ʼ(?=[aiuāīūeo])", "y", form)
    form = re.sub("^[aiu]", "V", fold(form).replace("ai", "E").replace("au", "O"))
    return re.sub(r"(.)\1+", r"\1", re.sub("[aiu]", "", re.sub("at$", "a", form)))


def one_change(roman: str, entry: Entry) -> bool:
    """Whether the forms differ either in their short vowels or in the ending -at, not in both."""
    def bare(form: str) -> str:
        return re.sub("a?t?$", "", fold(form)) if re.search("at?$", form) else fold(form)

    return any(bare(roman) == bare(s.form) or bool(re.search("at?$", roman)) == bool(re.search("at?$", s.form)) for s in entry.spellings)


@lru_cache(maxsize=None)
def kindred(one: str, other: str) -> bool:
    """Whether the consonants of one word are all in the other, in the same order: abruwān and abrū, ḥawādis̤ and ḥādis̤a."""
    a, b = (re.sub("[wyā-ūeo]", "", consonants(re.sub(r"(?:gān|jāt|[āī]n|[āa]t|-?hā)$", "", x))) for x in (one, other))
    short, long = sorted((a, b), key=len)
    rest = iter(long)
    return all(ch in rest for ch in short) and len(long) - len(short) <= 2


class Relator:
    def __init__(self, dictionary: Dictionary):
        self.d = dictionary
        self.words = [frozenset() if EMPTY_ARTICLE.search(entry.text) else words_of(entry.text) for entry in dictionary.entries]
        self.by_consonants: dict[str, list[Entry]] = defaultdict(list)
        self.by_fold: dict[str, list[Entry]] = defaultdict(list)
        for entry in dictionary.entries:
            for key in {fold(spelling.form) for spelling in entry.spellings}:
                self.by_fold[key].append(entry)
            for key in {consonants(spelling.form) for spelling in entry.spellings}:
                self.by_consonants[key].append(entry)
        self.number = {(article.page, article.number): i for i, article in enumerate(dictionary.articles)}
        self.count = Counter(word for words in self.words for word in words)
        self.named: dict[tuple[int, int], str] = {}                 # the form by which a word names another one
        by_place = {entry.place: entry for entry in dictionary.entries}
        self.settled: dict[tuple[str, str], list[Entry]] = {}
        for (page, number), rows in read_table(HERE / "relations.csv").items():
            for row in rows:
                printed = row["Printed"] if re.match(r"[a-zʻā]", row["Printed"]) else letters(row["Printed"])
                self.settled[f"{page}.{number}" + f":{row['Part']}" * bool(row["Part"]), printed] = [by_place[place] for place in row["Leads_To"].split()]

    # ------------------------------------------------------------------------- which word is meant

    def shared(self, one: Entry, other: Entry) -> float:
        """How much two meanings have in common: each shared word counts the more the rarer it is."""
        both = self.words[one.index] & self.words[other.index]
        if all(w[0] == "-" for w in self.words[one.index]):                      # "If", "He, she, it"
            return .01 * len(both)
        return sum(min(1.0, 30 / self.count[w]) + .2 for w in both if w[0] != "-")

    def neighbour(self, entry: Entry, which: str) -> Entry | None:
        """"The preceding" and "the following": the nearest article with a word of the same consonants."""
        step = 1 if which in ("following", "next") else -1
        own = [e for e in self.d.of_article[entry.at] if e.word.kind != "homonym" or e is entry]
        near = own[:own.index(entry)][::-1] if step < 0 else own[own.index(entry) + 1:] if entry.word.kind != "head" else []
        at = self.number[entry.at]
        for i in range(1, 5):
            if 0 <= at + i * step < len(self.d.articles):
                there = self.d.in_article(at + i * step)
                near += sorted(there, key=lambda e: (-self.shared(entry, e), e.word.kind == "homonym", e.index))
        return next((e for e in near if kindred(entry.form, e.form)), None)

    def next_article(self, entry: Entry) -> Entry | None:
        at = self.number[entry.at] + 1
        return self.d.in_article(at)[0] if at < len(self.d.articles) else None

    def find(self, entry: Entry, persian: str, roman: str, apart: bool = True, side: int = 0) -> Entry | None:
        """The word with this spelling; of several the one whose meaning fits best, then the nearest."""
        if (place := (entry.place, roman or letters(persian))) in self.settled:
            return next(iter(self.settled[place]), None)
        if roman == "next article":
            return self.next_article(entry)
        if roman in ("preceding", "previous", "last", "following", "next") and not persian:
            return self.neighbour(entry, roman)
        found: list[Entry] = []
        if roman:
            for form in dict.fromkeys([roman, re.sub("at$", "a", roman), re.sub("(?<=[^a])a$", "at", roman), re.sub("ʼ$", "", roman), re.sub("ī$", "īy", roman), re.sub("īy$", "ī", roman)]):
                found = [e for e in self.d.by_roman.get(form, ()) if e is not entry]
                if persian and found:
                    exact = [e for e in found if any(letters(s.native) == letters(persian) for s in e.spellings if s.native)]
                    found = exact or found
                if found:
                    break
        if not found and persian:
            spelled = letters(persian)
            found = [e for e in self.d.by_letters.get(spelled) or self.d.by_letters.get(spelled[:-1] + {"ه": "ة", "ة": "ه"}.get(spelled[-1:], spelled[-1:]), ()) if e is not entry]
            if roman:
                found = [e for e in found if any(alike(roman, s.form) for s in e.spellings)]
        if apart:
            found = [e for e in found if e.article is not entry.article] or found
        if side:
            found = [e for e in found if (e.index - entry.index) * side > 0] or found
        best = self.best(entry, found, roman)
        if best is None and roman and len(fold(roman)) > 2:                                     # qātiʻ for qāt̤iʻ, bā-hosh for bā-hush, tannūr for tanūr
            same = [e for e in self.by_fold.get(fold(roman), ()) if e is not entry]
            other = self.best(entry, [e for e in same if self.shared(entry, e) > .1 or any(s.form.replace("-", "") == roman.replace("-", "") for s in e.spellings)])
            if other is None:
                near = [e for e in self.by_consonants.get(consonants(roman), ()) if e is not entry and e.article is not entry.article and self.shared(entry, e) > .1]
                other = self.best(entry, [e for e in near if one_change(roman, e)])
            return other
        return best

    def meant(self, entry: Entry, persian: str, roman: str) -> list[Entry]:
        """The word that a remark names, or the several words that relations.csv gives for it."""
        place = entry.place, roman or letters(persian)
        found = self.settled[place] if place in self.settled else [word for word in [self.find(entry, persian, roman)] if word]
        self.named.update({(entry.index, word.index): roman for word in found})
        return found

    def best(self, entry: Entry, found: list[Entry], roman: str = "") -> Entry | None:
        return max(found, key=lambda e: (self.shared(entry, e), bool(e.text) and not POINTER.match(e.text), e.form == roman, e.arabic == entry.arabic, e.word.kind == "head",
                                         -abs(e.index - entry.index)), default=None)

    # ------------------------------------------------------------------------------------- meanings

    def pointer(self, entry: Entry) -> Entry | None:
        """The word that an article without a meaning of its own refers to."""
        if EMPTY_ARTICLE.search(entry.text) and "—" in entry.text:                          # "and —"
            return self.next_article(entry)
        for target in re.finditer(TARGET, entry.text):
            persian, roman = re.search(r"\{p:([^{}]*)\}", target.group()), re.search(r"\{i:([^{}]*)\}", target.group())
            word = re.search(r"preceding|following|previous|next|last", target.group())
            if not persian and not roman and not word:
                continue
            found = self.find(entry, persian.group(1) if persian else "", clean_roman(roman.group(1)) if roman else "" if persian else word.group(),
                              side=next((s for w, s in (("above", -1), ("below", 1)) if re.search(rf"\b{w}\b", entry.text[target.end():])), 0))
            if found:
                return found
        return next((found for relation in entry.relations for _, persian, roman in relation.targets if (found := self.find(entry, persian, roman))), None)

    def in_roman(self, entry: Entry) -> str:
        """The meanings with the roman spelling of words that the book prints in Persian letters alone, outside of brackets."""
        level = depths(entry.sense)

        def roman(match: re.Match) -> str:
            if level[match.start()] or len(letters(match.group(1))) < 2:
                return match.group()
            found = self.find(entry, match.group(1), "")
            return f"{{i:{found.form}}}" if found else match.group()

        return re.sub(r"(?<!P\. )\{p:([^{}]*)\}(?!\s*\{i:)", roman, entry.sense)

    def resolve(self) -> None:
        """Give each word its short meaning, and those without one the meaning of the word they refer to."""
        given = read_table(HERE / "glosses.csv")
        by_place = {entry.place: entry for entry in self.d.entries}
        for entry in self.d.entries:
            row = next((row for row in given.get((entry.article.page, entry.article.number), ()) if row["Part"] == entry.word.part), None)
            if row:
                entry.gloss, entry.meaning_of = row["Gloss"], by_place.get(row["Meaning_Of"])
            else:
                entry.gloss = short_meaning(self.in_roman(entry), self.d.case)
        for entry in self.d.entries:
            if not entry.gloss and not entry.meaning_of:
                entry.meaning_of = self.pointer(entry)
        for entry in self.d.entries:
            seen, at = {entry.index}, entry
            while at and not at.gloss and at.meaning_of and at.meaning_of.index not in seen:
                at = at.meaning_of
                seen.add(at.index)
            if at is not entry and at.gloss:
                entry.gloss = at.gloss

    # ------------------------------------------------------------------- one relation for each word

    def connect(self) -> None:
        """Give each word at most one kind of relation to others: lent from a word, another form of it, or formed from it."""
        for entry in self.d.entries:
            found = []
            for relation in entry.relations:
                found.append((relation, [t for _, persian, roman in relation.targets for t in self.meant(entry, persian, roman) if t is not entry]))
                if relation.kind in FORMED_TAG:
                    entry.tags += FORMED_TAG[relation.kind].split()
            lent = next((t[0] for r, t in found if t and r.kind in ("short", "from") and self.lent(entry, r, t[0])), None)
            formed = next((t for r, t in found if t and r.kind in FORMED_TAG), None)
            whole = next(((r, t) for r, t in found if t and r.kind in ("short", "from")), None)
            same = next((t[0] for r, t in found if t and r.kind == "same"), None)
            if lent:
                entry.borrowed_from = lent
            elif formed:
                entry.derived_from = [max(formed, key=lambda t: self.shared(entry, t))]
            elif whole and (whole[0].joined == "and" or len(whole[1]) > len(whole[0].targets)):                  # "for {i:āq}, white + {i:sarā}"
                entry.derived_from = whole[1]
            elif whole and whole[0].kind == "from":
                entry.derived_from = whole[1][:1]
            elif whole:
                entry.variant_of = whole[1][0]
            elif same and any(alike(a.form, b.form) for a in entry.spellings for b in same.spellings):
                entry.variant_of = same
            elif same:
                entry.notes.append(f"= {same.form}")
            elif entry.word.kind == "formed":
                entry.derived_from = [self.base(entry)]
            elif re.match(r"\s*=", entry.text):
                self.equate(entry)
        self.untangle()

    def equate(self, entry: Entry) -> None:
        """An article that only says "= X, q.v.": X in another form if the two are alike, otherwise a word of the same meaning.
        relations.csv ("variant" in place of a printed word) names the word of which it is a form, or none, where that is wrong."""
        there, known = entry.meaning_of or self.pointer(entry), self.settled.get((entry.place, "variant"))
        if known:
            entry.variant_of = known[0]
        elif there and known is None and fold(entry.form) == fold(there.form) + "ī":                                # inkisārī = inkisār
            entry.derived_from = [there]
        elif there and known is None and any(same_word(a.form, b.form) for a in entry.spellings for b in there.spellings + there.alternates):
            entry.variant_of = there
        elif there:
            entry.notes.append(f"= {there.form}")

    @staticmethod
    def lent(entry: Entry, relation: Relation, source: Entry) -> bool:
        """Whether a word that the book marks as Arabic, Turkish … comes from a word that it marks as another language's."""
        own = foreign(entry)
        if not own or foreign(source) == own:
            return False
        return any(language == "P" for language, _, _ in relation.targets) or own.casefold() not in source.letter.split()

    def base(self, entry: Entry) -> Entry:
        """The word of its article that a word is formed from: bī-adabī from bī-adab."""
        from parse import formed

        before = [e for e in self.d.of_article[entry.at] if e.index < entry.index and e.word.kind != "homonym"]
        return next((e for e in reversed(before) if formed(entry.form, [s.form for s in e.spellings])), before[0])

    def untangle(self) -> None:
        """Hang each variant on the word at the end of its chain, and cut a circle at the word that has a meaning of its own."""
        for entry in self.d.entries:
            chain, at = [entry], entry
            while at.variant_of and at.variant_of not in chain:
                at = at.variant_of
                chain.append(at)
            if at.variant_of:                                                       # a circle
                ring = chain[chain.index(at.variant_of):]
                head = max(ring, key=lambda e: (e.meaning_of is None, len(e.text), -e.index))
                head.variant_of = None
        for entry in self.d.entries:
            while entry.variant_of and entry.variant_of.variant_of:
                entry.variant_of = entry.variant_of.variant_of
