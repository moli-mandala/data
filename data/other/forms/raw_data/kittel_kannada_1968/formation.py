"""What the words without an origin of their own are made of.

Kittel divides 20,000 learned words at a hyphen (ಅಂಶ-ಭಾಗ), and says of 400 more from which word they come ("fr. ಕಥೆ"). Most of
them were formed in Sanskrit, so the links of this module say from which words of the dictionary a word is made, and not in
which language that was done. They are given last, to entries that hang on nothing else:

1. ``formed.tsv`` names the word that an entry is formed from, or the two words that it is made of,
2. the source that the book names, if that is an entry,
3. the entries of the parts that the book divides the headword into.

A part often has the spelling of several entries (ಕಾಲ "time", "black"). ``parts.tsv`` says which one is meant, in one word or,
if the column Word is empty, usually; without a line for it a part goes to the entry with the number that the book prints, or to
the only word of this spelling, or to the only one among the loans. A word with a part that no entry fits still hangs on its
other parts, unless only a prefix is left. A line for a word that ``model.py`` has linked to its parts, which it does with native
words and those in a Kannada suffix (ಬಡಿಗೆ-ಕಾಱ "a staff bearer"), corrects that link or takes it away.
"""

from __future__ import annotations

import re
from collections import defaultdict

from model import Dictionary, Word

VOWEL = re.compile("[aāiīuūeēoō]")
# Suffixes that the book prints without a hyphen: vanta "possessing", tara "more", maya "made of", mat, tama "most", manta,
# tas "from", dāra "having", giri "office"
ENDINGS = set("p1453:e55 p735:e4 p1284:e16 p1267:e7 p733:e3 p1280:e43 p743:e16 p829:e30 p577:e32".split())
# Prefixes: a-, ati, adhi, an-, anu, apa-, api, abhi, ava, ā, ud, upa, kad, kā, kiṁ, ku-, duḥ-, dur-, duś-, duṣ-, dus-, ni,
# niḥ-, nir-, niś-, niṣ-, nis-, nī-, parā, pari, pra-, prati, -vi, vī, sa, saṁ, sam, su
PREFIXES = set(
    """p2:e9 p45:e7 p54:e38 p57:e1 p61:e6 p73:e51 p77:e12 p82:e23 p118:e7 p144:e12 p232:e25 p239:e44 p377:e18 p422:e21 p444:e9
    p457:e6 p839:e26 p843:e14 p846:e52 p847:e6 p847:e41 p912:e14 p912:e15 p923:e18 p934:e23 p935:e32 p937:e21 p938:e25 p1000:e36
    p1002:e7 p1093:e20 p1097:e8 p1474:e49 p1500:e8 p1551:e3 p1551:e5 p1581:e23 p1638:e29""".split()
)


class Formation:
    def __init__(self, words: Dictionary, formed: list[dict], parts: list[dict]):
        self.words = words
        words._read_pairs(formed, "formed.tsv")
        self.bases: dict[str, list[str]] = defaultdict(list)
        for row in formed:
            self.bases[row["Entry"]].append(row["Other"])
        self.chosen: dict[tuple[str, str, str], str] = {}        # {(word or "", part, "first" or "last"): entry or ""}
        for row in parts:
            entry = words.by_id.get(row["Entry"])
            if row["Entry"] and (not entry or entry.native != row["Native"]) or row["Word"] and row["Word"] not in words.by_id:
                raise SystemExit(f"parts.tsv: {row['Word'] or 'usually'} {row['Part']}: {row['Entry']} is not {row['Native']}")
            self.chosen[row["Word"], row["Part"], row["Place"]] = row["Entry"]
        self.decided: set[tuple[str, str, str]] = set()          # the lines of parts.tsv that changed a choice
        self.corrected = {word for word, _, _ in self.chosen}

    def check(self) -> None:
        if self.bases:
            raise SystemExit(f"formed.tsv names words that hang on something else: {sorted(self.bases)}")
        if idle := sorted(set(self.chosen) - self.decided):
            raise SystemExit(f"parts.tsv has lines that change nothing: {idle}")

    def link(self, word: Word) -> None:
        if word.link:
            if word.reasons[-1][0] == "division" and word.key in self.corrected:
                before, word.link = word.link, None
                self._link_to_parts(word)
                if word.link != before:
                    self.decided |= {line for line in self.chosen if line[0] == word.key}
            return
        named = [(reference[0], self.words.resolve(word, *reference[:2])) for reference in word.record.get("from", [])]
        named = [(native, other.key) for native, other in named if other and not other.head]
        if bases := self.bases.pop(word.key, []):
            said = set(bases) <= {key for _, key in named}
            evidence = ", ".join(self.words.by_id[key].native for key in bases)
            if not self._hang(word, bases, "fr." if said else "formed from", evidence):
                raise SystemExit(f"formed.tsv: {word.key} cannot hang on {bases}, which hangs on it")
        elif word.is_loan and named:
            self._hang(word, [key for _, key in named], "fr.", named[0][0])
        elif word.is_loan and word.division:
            self._link_to_parts(word)

    def _hang(self, word: Word, keys: list[str], rule: str, evidence: str) -> bool:
        keys = [key for key in dict.fromkeys(keys) if key != word.key]
        last = self.words.by_id[keys[-1]]
        ending = last.key in ENDINGS or last.is_affix and last.native.startswith("-") and last.key not in PREFIXES
        return self.words.hang(word, "derived" if ending or len(keys) == 1 and rule != "division" else "compound", keys, rule, evidence)

    def _link_to_parts(self, word: Word) -> None:
        parts = [(re.sub(r"\s", "", form), number) for form, number in word.division]
        found = [self.entry(word, form, number, "last" if at == len(parts) else "first") for at, (form, number) in enumerate(parts, 1)]
        keys = {entry for entry in found if entry and entry != word.key}
        words = {key for key in keys if key not in PREFIXES and not self.words.by_id[key].is_affix}
        lacks_one = any(not entry and VOWEL.search(form) for entry, (form, _) in zip(found, parts))
        if words or len(keys) > 1 and not lacks_one:
            self._hang(word, [entry for entry in found if entry], "division", " + ".join(form for form, _ in parts))

    def entry(self, word: Word, form: str, number: str, place: str) -> str:
        """The entry that is meant by a part of a headword."""
        form = form.strip("-")
        usual = self._only_entry(word, form, number)
        for line in ((word.key, form, place), ("", form, place)):
            if line in self.chosen:
                if self.chosen[line] != usual or line[0] and self.chosen.get(("", form, place), usual) != usual:
                    self.decided.add(line)
                return self.chosen[line]
        return usual

    def _only_entry(self, word: Word, form: str, number: str) -> str:
        if not VOWEL.search(form):                               # a letter that two words share: ಉ-ಚ್-ಚಾಟನ
            return ""
        families: dict[str, list[Word]] = defaultdict(list)
        for other in self.words.formed.get(form, []):
            families[self.words.root(other)].append(other)
        families = {root: family for root, family in families.items() if family != [word]}
        numbered = [other.key for family in families.values() for other in family if number and other.number == number]
        if numbered:
            return numbered[0]
        if len(families) > 1:
            loans = {root: [other for other in family if other.is_loan] for root, family in families.items()}
            families = {root: family for root, family in loans.items() if family}
        if len(families) != 1:
            return ""
        (root, family), = families.items()
        return root if root in {other.key for other in family} else family[0].key
