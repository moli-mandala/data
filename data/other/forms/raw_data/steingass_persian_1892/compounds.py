"""Find the words that a compound is made of: gul-āb from gul and āb, ḵẖẉush-āmad-go from ḵẖẉush-āmad and go."""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict

from entries import Entry
from extract import HERE
from parse import plain
from relate import Relator, alike, foreign
from script import letters

LINKS = re.compile("(?<=[^aāiīuū])[iu]$|(?<=[āūoaī])ʼ?[yʼ]?i$|(?<=ʼ)[iu]$")       # the vowel between two words: ābi ḥayāt, nāfaʼi mushk, muʻtamadu ʼd-daula
ARTICLE = re.compile("^ʼ?(?:s̤|t̤|z̤|sh|al|[lnrzṣstdḥ])$")
AND = {"u", "o"}
PREFIXES = {"ba", "bi", "na", "ma", "bā", "bī", "be", "nā", "lā"}                      # always the word that members.csv names
LITTLE = PREFIXES | {"dar", "bar", "az", "wa", "har", "ham", "hama", "tā", "chu"}    # the same between two other words
NOT_ALONE = PREFIXES | {"dar", "bar", "az", "wa", "har", "ham", "kam", "wā", "al", "fī", "mā", "farā", "bad", "bū", "abū", "umm", "ibn"}
# endings that make a further word of a compound, with what stood in their place, in roman and in Persian letters
ENDINGS = [("ʼī", "", "(?:ئ|ی|ء)ی", ""), ("ʼī", "y", "(?:ئ|ی)ی", "ی"), ("agī", "a", "گی", "ه"), ("ī", "", "ی", ""), ("agān", "a", "گان", "ه"), ("ān", "", "ان", ""),
           ("hā", "", "ها", ""), ("āna", "", "انه", ""), ("at-an", "at", "[ةتاً]+", "ت"), ("-an", "", "اً?", "")]
# endings of a last member that is no word of its own: ḵẖirqa-poshān 'mendicants', du-asba 'with two horses', bād-ḵẖẉurak, rah-gushāy
LOOSE = [("jāt", "", "جات", ""), ("gān", "", "گان", ""), ("yān", "", "یان", ""), ("ān", "", "ان", ""), ("hā", "", "ها", ""), ("aʼī", "a", "ه?(?:ئ|ی)+", "ه"), ("a", "", "ه", ""), ("ak", "", "ک", ""), ("y", "", "ی", ""), ("", "an", "", "ن")]
PLAIN = str.maketrans({"آ": "ا", "أ": "ا", "إ": "ا", "ۀ": "ه", "ئ": "ی", "ؤ": "و"})
OFTEN = 8                                                                             # so many compounds begin with a word that is surely a member
CLOSE = .3                                                                            # meanings that have a telling word in common
# one sound in two spellings of the book: e and ī, o and ū, -ah and -a, aw and au, v and w
SAME = [("e", "ī"), ("o", "ū"), ("v", "w"), ("aw", "au"), ("ay", "ai")]


def sounds(form: str) -> str:
    form = re.sub("(?<=.)ah$", "a", re.sub("(?<=ā)ʼ$", "", form))
    for a, b in SAME:
        form = form.replace(a, b)
    return form


def bare(persian: str) -> str:
    return letters(persian).translate(PLAIN)


def written(persian: str) -> set[str]:
    """How a word can be written inside a compound: خدمة as خدمت or خدمه, وفاء as وفا."""
    text = bare(persian)
    return {text.replace("ة", "ه"), text.replace("ة", "ت"), re.sub("(?<=ا)ء$", "", text).replace("ة", "ت")}


class Compounds:
    def __init__(self, relator: Relator):
        self.r, self.d = relator, relator.d
        by_place = {entry.place: entry for entry in self.d.entries}
        with (HERE / "members.csv").open(encoding="utf-8", newline="") as handle:
            self.usual = {(row["Member"], row["Place"]): by_place[row["Leads_To"]] if row["Leads_To"] else None for row in csv.DictReader(handle)}
        self.compounds = [e for e in self.d.entries if e.word.kind != "homonym" and re.search(r"[\s-]", e.form)]
        self.unhyphened: dict[str, list[Entry]] = defaultdict(list)                     # dastgāh inside of a compound is the headword dast-gāh
        for entry in self.compounds:
            for form in {s.form for s in entry.spellings if re.search(r"[\s-]", s.form)}:
                self.unhyphened[re.sub(r"[\s-]", "", form)].append(entry)
        self.by_sound: dict[str, list[Entry]] = defaultdict(list)
        for entry in self.d.entries:
            for form in {sounds(s.form) for s in entry.spellings}:
                self.by_sound[form].append(entry)
        self.begins = Counter(re.split(r"[\s-]+", entry.form)[0] for entry in self.compounds)
        self._vote()

    def _vote(self) -> None:
        """Where a member can be several words, count which of them shares its meaning with the compounds."""
        votes: dict[tuple[str, str], Counter] = defaultdict(Counter)
        for entry in self.compounds:
            persian = self.persian(entry)
            words = [w for w in re.split(r"[\s-]+", entry.form) if w]
            for place, word in (("first", words[:1]), ("last", words[-1:])):
                roman, found = self.spelled(entry, word, persian, place)
                if len(found) > 1:
                    best = max(found, key=lambda e: self.r.shared(entry, e))
                    if self.r.shared(entry, best) > CLOSE:
                        votes[roman, place][best.index] += 1
        for key, counted in votes.items():
            self.usual.setdefault(key, self.d.entries[counted.most_common(1)[0][0]])

    @staticmethod
    def persian(entry: Entry) -> set[str]:
        return written(entry.spellings[0].native) if entry.spellings[0].native else {""}

    # ------------------------------------------------------------------------ one member

    def spelled(self, entry: Entry, words: list[str], persian: set[str], place: str) -> tuple[str, list[Entry]]:
        """The entries with the roman form of one member, whose letters stand at the beginning or the end of the compound's."""
        printed = re.search(r"[\s-]".join(map(re.escape, words)), entry.form)                   # with the spaces and hyphens that it has in the compound
        joined = printed.group() if printed else "-".join(words)
        ending = LINKS.sub("", joined) if place == "first" else joined
        double = re.sub(r"((?:[^\W\d_aiuāīū][\u0300-\u036f]*))$", r"\1\1", ending)               # ḥaq-shinās from ḥaqq
        for roman in dict.fromkeys([joined, ending, ending + "ʼ", ending + "at", re.sub("a$", "at", ending), re.sub("ī$", "īy", ending), double]):
            found = [e for e in self.d.by_roman.get(roman, ()) if e is not entry and self.stands(e, roman, persian, place)]
            if found:
                return roman, found
        if len(words) == 1 and (found := [e for e in self.unhyphened.get(ending, ()) if e is not entry]):
            return ending, found
        return "", []

    @staticmethod
    def stands(other: Entry, roman: str, persian: set[str], place: str) -> bool:
        own = {text for s in other.spellings if s.form == roman and s.native for text in written(s.native)}
        if roman in PREFIXES:                                                                   # به چشم as بچشم
            own |= {re.sub("ه$", "", text) for text in own}
        return "" in persian or any(p.startswith(o) if place == "first" else p.endswith(o) for o in own for p in persian)

    def member(self, entry: Entry, words: list[str], persian: set[str], place: str, inner: bool = False) -> Entry | None:
        joined = "-".join(words)
        if place == "first" and joined in (LITTLE if inner else PREFIXES):
            return self.usual[joined, "first"]
        roman, found = self.spelled(entry, words, persian, place)
        usual, settled = self.usual.get((joined, place)) or self.usual.get((roman, place)), (joined, place) in self.usual
        if not found:
            return usual if settled else self.respelled(entry, words, persian, place)
        best = max(found, key=lambda e: self.r.shared(entry, e))
        if self.r.shared(entry, best) > CLOSE or len(found) == 1 and not settled:
            return best
        if settled and not usual:                                                               # members.csv: not in the dictionary
            return None
        if usual and (usual in found or settled):
            return usual
        return max(found, key=lambda e: (e.form == roman, foreign(e) == foreign(entry), e.word.kind == "head", -abs(e.index - entry.index)))

    def respelled(self, entry: Entry, words: list[str], persian: set[str], place: str) -> Entry | None:
        """A member with other vowels than the word has by itself: one sound in two spellings (giyāh and gīyāh), or a word of
        the same letters whose meaning fits (yaḵẖnī-farosh from firosh)."""
        natives = (entry.spellings[0].native or "").split(" ")
        if len(words) > 1:
            return None
        ending = LINKS.sub("", words[0]) if place == "first" else words[0]
        found = [e for e in self.by_sound.get(sounds(ending), ()) if e is not entry and any(self.stands(e, s.form, persian, place) for s in e.spellings if sounds(s.form) == sounds(ending))]
        if not found and "" not in persian and len(natives) == len(entry.form.replace("-", " ").split()):
            found = [e for e in self.d.by_letters.get(letters(natives[0 if place == "first" else -1]), ())
                     if e is not entry and alike(ending, e.form) and not re.search(r"[\s-]", e.form) and self.r.shared(entry, e) > CLOSE]
        return max(found, key=lambda e: (self.r.shared(entry, e), e.word.kind == "head"), default=None)

    def without(self, entry: Entry, words: list[str], persian: set[str], endings: list[tuple[str, str, str, str]]) -> Entry | None:
        """The last member without an ending."""
        for ending, before, script, letter in endings:
            if words[-1].endswith(ending) and len(words[-1]) > len(ending) + 1:
                shorter = {re.sub(f"{script}$", letter, p) for p in persian} if "" not in persian else persian
                form = words[-1][:len(words[-1]) - len(ending)] + before
                roman, found = self.spelled(entry, [*words[:-1], form], shorter, "last")
                if before == "an":                                                              # zar-baft from baftan
                    found = [e for e in found if re.match("To ", plain(e.text))]
                if found:
                    usual = self.usual.get((roman, "last"))
                    best = max(found, key=lambda e: (self.r.shared(entry, e), e.word.kind == "head"))
                    return best if self.r.shared(entry, best) > CLOSE or usual not in found else usual
        return None

    def last(self, entry: Entry, words: list[str], persian: set[str]) -> Entry | None:
        """The last member, with or without the ending of the whole: bād-sarī 'pride' from bād and sar, where sarī alone is
        'chiefship'.  A word with that ending is taken if its meaning fits, or if members.csv names it."""
        whole = self.member(entry, words, persian, "last")
        if whole and (self.r.shared(entry, whole) > CLOSE or ("-".join(words), "last") in self.usual):
            return whole
        if whole and whole.arabic:                                                              # kāfī 'sufficient' has nothing to do with kāf
            base = self.without(entry, words, persian, ENDINGS[:4])
            return base if base and self.r.shared(entry, base) > CLOSE else whole
        return self.without(entry, words, persian, ENDINGS[:4]) or whole or (self.without(entry, words, persian, LOOSE) if len(words) == 1 else None)

    # ------------------------------------------------------------------------ whole compounds

    def parts(self, entry: Entry) -> list[Entry]:
        """The words that an entry is made of, in their order; a single one if it is formed from another compound, or if only
        its first member is in the dictionary."""
        persian = self.persian(entry)
        for ending, before, *_ in ENDINGS:                                                      # bī-takallufī from bī-takalluf
            if entry.form.endswith(ending):
                form = entry.form[:-len(ending)] + before
                found = [e for e in self.d.by_roman.get(form, ()) if e is not entry and (re.search(r"[\s-]", form) or "-an" in ending) and self.stands(e, form, persian, "first")
                         or before == "a" and re.search(r"[\s-]", form) and e.form == form]
                if found:
                    return [max(found, key=lambda e: (self.r.shared(entry, e), -abs(e.index - entry.index)))]
        words = [w for w in re.split(r"[\s-]+", entry.form) if w and not ARTICLE.match(w)]
        if len(words) < 2:
            return []
        if found := self.split(entry, words, persian):
            return found
        if words[0] in NOT_ALONE:
            return []
        first = self.member(entry, words[:1], persian, "first")                                # only the first is in the dictionary
        return [first] if first and (self.r.shared(entry, first) > CLOSE or self.begins[words[0]] >= OFTEN) else []

    @staticmethod
    def comes_from(word: Entry, source: Entry) -> bool:
        """gīna is a shortened āb-gīna by the book's own remark, and so no member of it."""
        seen, open_ = set(), [word]
        while open_:
            at = open_.pop()
            if at is source:
                return True
            if at.index not in seen:
                seen.add(at.index)
                open_ += [e for e in (at.borrowed_from, at.variant_of, *at.derived_from) if e]
        return False

    def apply(self) -> None:
        """Link the compounds that the book itself does not explain.  A compound that stands in the article of one of its
        members (abjad-ḵẖẉān under abjad) keeps that word if its parts are not found.  relations.csv gives the members
        ("members" in place of a printed word) where the rules find a wrong one."""
        for entry in self.r.d.entries:
            if (entry.place, "members") in self.r.settled:
                entry.variant_of, entry.derived_from, entry.worked_out = None, self.r.settled[entry.place, "members"], True
        for entry in self.compounds:
            if entry.variant_of or entry.borrowed_from or (entry.place, "members") in self.r.settled:
                continue
            if entry.derived_from and entry.word.kind != "formed":
                continue
            found = [e for e in self.parts(entry) if not self.comes_from(e, entry)]
            if entry.word.kind == "formed" and entry.derived_from and not (found and entry.derived_from[0].at in {e.at for e in found}):
                continue
            entry.worked_out = found != entry.derived_from                                     # bī-adabī stands in the article of bī-adab
            entry.derived_from = found

    @staticmethod
    def after(persian: set[str], head: Entry, words: list[str]) -> set[str]:
        """What remains of the Persian spellings behind the first member, or nothing definite."""
        own = {text for s in head.spellings if s.native for text in written(s.native)} | ({"و"} if words[-1] in AND else set())
        rest = {re.sub("^و(?=.)", "", p[len(o):]) for p in persian for o in own if o and p.startswith(o) and len(p) > len(o)} | {p[len(o):] for p in persian for o in own if o and p.startswith(o) and len(p) > len(o)}
        return rest or {""}

    def split(self, entry: Entry, words: list[str], persian: set[str], inner: bool = False) -> list[Entry] | None:
        """As few words of the dictionary as possible."""
        for size in range(len(words) - 1, 0, -1):
            head = self.member(entry, words[:size], persian, "first", inner)
            rest = [w for w in words[size:] if w not in AND]
            if not head or not rest:
                continue
            if tail := self.last(entry, rest, persian):
                return [head, tail]
            if len(rest) > 1 and (more := self.split(entry, rest, self.after(persian, head, words[:size]), True)):
                return [head, *more]
        return None
