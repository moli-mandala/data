"""The dictionary as a whole: which entry a reference names, what an entry without a meaning of its own means, and which
other word each entry hangs on.

The relations are Kittel's: "=" between the forms of one word, "Tbh. of", "fr.", "P. p. of" and the hyphens that divide a
headword. Links to other dictionaries come from ``links.tsv``. rows.py turns the result into Jambu rows.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from collections.abc import Iterator
from functools import cached_property, lru_cache

from kannada import differ_in_ending, distance, have_same_consonants, roman, sounds, spelling
from markup import KANNADA
from parse import BOTANISTS
from references import REFERENCE

SOURCE = "kittel1968"
LANGUAGES = {
    "T": "Tamil", "M": "Malayalam", "Te": "Telugu", "Br": "Telugu", "Tu": "Tulu", "Tuḷu": "Tulu", "Ko": "Kodagu",
    "Mhr": "Marathi", "H": "Hindustani", "Sk": "Sanskrit", "E": "English", "Pers": "Persian", "Arab": "Arabic",
    "Ar": "Arabic", "Port": "Portuguese", "Konk": "Konkani",
}  # fmt: skip
# The suffixes that loans take in Kannada. The book lists other native affixes that are spelled like the last member of a
# Sanskrit compound: "aṅgaja-ari", the enemy of Kāma, is not formed with the affix -ari.
KANNADA_SUFFIXES = set(
    """age aḍiga aṭiga āne āyila āyita āyla āyta āyte gār̤a gār̤ti iga iti itti ittu itu kaḷ kār̤a kār̤ti tana ti uḷiga ul̤iga
    uka vāḍi vaḷa vaṇi vaṇiga""".split()
)
_LANGUAGE = re.compile(r"(?<![^\W\d_])(%s)\.(?=[\s,;:)&]|$)" % "|".join(sorted(LANGUAGES, key=len, reverse=True)))
# DSAL's text has lost the point between a Kannada word and what follows: "ಅಕ್ಕಿ, ಅರಿ Te. ವರಿ", "ಅದಲಾ the first".
_LOST_SEMICOLON = re.compile(rf"(?<={KANNADA})\s+(?=(?:{_LANGUAGE.pattern}|cf\.))")
_LOST_COMMA = re.compile(rf"(?<={KANNADA})\s+(?=(?!(?:also|and|as|cf|for|has|in|is|of|or|q|see|with)\b)[a-z])")
# "T. ಕಡಿ. to grow thick" is a word and its meaning like "T. ಕಡಿ, to grow thick"
_STRAY_STOP = re.compile(rf"(?<={KANNADA})\.\s+(?=(?!(?:cf|q|see|v)\b)[a-z])")
_VERSE = re.compile(r"[\s,]*(?:[IVX]+,\s*)?\d+[a-z]?(?:[\s,.:&–-]+\d+[a-z]?)*\.?(?=\W|$)")


# ----------------------------------------------------------------------------------------------- spelling


def printed_form(native: str, printed: str) -> str:
    """The transliteration of the headword. The sign for r before a consonant stands for r and for r̤ alike, and only
    the printed roman spelling tells them apart (ಆಟಗಾರ್ತಿ āṭagār̤ti)."""
    form = roman(native)
    letters = sounds(re.sub(r"[\s()?-]", "", re.split(r"[.(]", printed.strip("()"))[0]))
    if "r̤" not in letters or [s.replace("r̤", "r") for s in letters] != [
        s.replace("r̤", "r") for s in sounds(re.sub(r"[\s-]", "", form))
    ]:
        return form
    out, rest = [], iter(letters)
    for sound in sounds(form):
        out.append(sound if sound in " -" else next(rest))
    return "".join(out)


def second_reading(printed: str) -> str:
    """ "urbasa (ur̤basa)": the sign for r can be read in both ways."""
    both = re.fullmatch(r"(\S+) \((\S+)\)", printed)
    if both and both[1] != both[2] and both[1].replace("r̤", "r") == both[2].replace("r̤", "r"):
        return both[2]
    return ""


@lru_cache(maxsize=None)
def is_same_word(one: str, other: str, native: bool) -> bool:
    """Whether two words that Kittel equates are spellings of one word, not synonyms.

    Loans change less than native words, and synonyms among them often share a member, an ending or the stem.
    """
    one, other = re.sub(r"[\s-]", "", one), re.sub(r"[\s-]", "", other)
    whole, part = min(distance(one, other), distance(_diphthongs(one), _diphthongs(other)))
    if native:
        return whole <= 0.36
    return (whole <= 0.2 and part <= 0.75 or whole <= 0.34 and part <= 0.7) and not differ_in_ending(one, other)


def _diphthongs(word: str) -> str:
    """ai and ayi, au and avu are two ways to write the same (jayisu, jaisu; cavuka, cauka)."""
    return re.sub(r"ay(?:i|(?=[^aāiīuūeēoōy]))", "ai", re.sub(r"avu", "au", word))


# ----------------------------------------------------------------------------------------------- meaning

_KEEPS_STOP = re.compile(                                        # "etc.", "Lin.", "W. & A.", "Lin. f.", "1604 A. D."
    BOTANISTS.pattern + r"|(?:\betc|\be\. ?g|\bi\. ?e|\bviz|\bcf|\b(?:Bl|Bot|Cham|Desf|Don|Fr|G[aæ]e?rtn|Hk|Link|Miq|Sm|Br|DC|[A-HJ-Z])|\. ?f)$"
)
STOP_WORDS = set(
    """a an the of to or and in on at as for with by from be is are was it its his her their one who which that this any not
    kind sort name plant tree used also i e etc v t s q cf see other same make making being made very much proper""".split()
)


def words_of(meaning: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]{3,}", meaning.lower()) if word not in STOP_WORDS}


def without_stop(sense: str) -> str:
    sense = sense.strip()
    while sense.endswith(".") and not _KEEPS_STOP.search(sense[:-1]):
        sense = sense[:-1].rstrip()
    return sense


def said_once(sense: str) -> str:
    """ "to begin (v. t.); to begin (v. i.)" says one thing twice without its remarks. "civil" is the English word itself."""
    if quoted := re.fullmatch(r'"([^"]+)"', sense):
        return quoted[1]
    return "; ".join(dict.fromkeys(re.split(r"; (?![^(]*\))", sense)))


def definition(senses: list[str]) -> str:
    """The senses in one line, numbered as in the book: "(1) to join; (2) to touch"."""
    texts = {number: said_once(text) for number, sense in enumerate(senses, 1) if (text := without_stop(sense))}
    if len(texts) == 1:
        return next(iter(texts.values()))
    return "; ".join(f"({number}) {text}" for number, text in texts.items())


# ----------------------------------------------------------------------------------------------- what stands beside it


def comparison(printed: str) -> str:
    """ "Te. ಊಚು, to fall off; Mhr., H." gives "Telugu ūcu, to fall off; Marathi, Hindustani"."""
    printed = _LOST_COMMA.sub(", ", _LOST_SEMICOLON.sub("; ", _STRAY_STOP.sub(", ", printed)))
    out, at = "", 0
    while at < len(printed):
        starts = at == 0 or not printed[at - 1].isalpha()
        language = _LANGUAGE.match(printed, at) if starts else None
        reference = REFERENCE.match(printed, at) if starts and not language else None
        if language:
            out += LANGUAGES[language[1]]
            at = language.end()
        elif reference:
            at = reference.end()
            verse = _VERSE.match(printed, at)
            at = verse.end() if verse else at
        else:
            out += printed[at]
            at += 1
    out = re.sub(r"\bTelugu(,? )(?=Telugu\b)", "", roman(re.sub(r"\s+", " ", out)))
    out = re.sub(r"\s+([,;:.)])", r"\1", re.sub(r"\(\s*[,;.&\s]*\)", "", out))
    out = re.sub(r"([,;:])(?:\s*[,;:&])+", r"\1", out).rstrip(" ,;:&")
    out = re.sub(r"^(?:C\.|My\.|[\s,;:.&])+|(?:[\s,]+(?:and|or|also|etc\.?|in|s\.|(?<!\bto )see|&))+$", "", out)
    out = re.sub(r"\s+", " ", out.replace("N. of", "name of").replace("Tbh.", "Tadbhava")).strip(" ,;")
    return out if re.search(r"\b[a-z]\.$", out) else without_stop(out)


def spelled(reference: list) -> str:
    word, number = reference[:2]
    return roman(word).strip(" -.,") + (f" {number}" if number.isdigit() else "")


# ----------------------------------------------------------------------------------------------- the entries


def shares(one: set[str], other: set[str]) -> bool:
    """Whether two meanings have a word in common; "pull" and "pulling" are the same word."""
    if one & other:
        return True
    return any(a.startswith(b) or b.startswith(a) for a in one for b in other if min(len(a), len(b)) > 3)


class Word:
    """An entry, or a compound that runs on inside one; then ``head`` is that entry."""

    def __init__(self, record: dict, key: str, native: str, form: str, is_loan: bool, place: tuple[int, int], head=None):
        self.record, self.key, self.native, self.form = record, key, native, form
        self.is_loan, self.place, self.head = is_loan, place, head
        self.number = record.get("number", "")
        self.senses = record.get("senses", [""])
        self.link: tuple[str, list[str]] | None = None           # what the word hangs on: (kind, keys)
        self.base = ""                                           # the entry at the root of its family of spellings
        self.reasons: list[tuple[str, str]] = []                 # for the audit: (rule, evidence)

    def __getattr__(self, field: str):                           # the fields of the record that are not empty
        if field.startswith("__"):
            raise AttributeError(field)
        return self.record.get(field, {} if field in ("equals_in", "explained_by") else [])

    @cached_property
    def content(self) -> set[str]:
        return words_of(" ".join(self.senses))

    @property
    def source(self) -> str:
        return f"{SOURCE}[p. {self.place[0]}, col. {self.place[1]}]"

    @property
    def is_affix(self) -> bool:
        return self.native.startswith("-") or self.native.endswith("-")


def means_to_do(senses: list[str]) -> bool:
    return bool(re.match(r"(?:\([^)]*\)\s*)?to ", " ".join(senses).strip()))


def is_verb(word: Word) -> bool:
    return bool(word.participles) or means_to_do(word.senses)


def _differ_in_a_member(one: Word, other: Word) -> bool:
    """ "ಮಣ್ಡ-ಪವನ = ಮಣ್ಡಾನಿಲ": two Sanskrit compounds with a synonym in one place."""
    if one.tadbhava_of or one.is_tadbhava or other.tadbhava_of or other.is_tadbhava or len(one.division) != len(other.division):
        return False
    members = [[part.replace("-", "") for part, _ in word.division] for word in (one, other)]
    return any(distance(*pair)[0] > 0.2 and not have_same_consonants(*pair) for pair in zip(*members) if all(pair))


def tight(native: str) -> str:
    """The lookup key of a compound: Kittel writes the same compound with and without a blank."""
    return spelling(re.sub(r"[\s-]", "", native))


def _split_gloss(gloss: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?:^|\s)\d\.\s", gloss) if part.strip()] if gloss[:2] == "1." else [gloss]


class Dictionary:
    def __init__(
        self,
        records: list[dict],
        layout: dict,
        headwords: list[dict],
        compounds: list[dict],
        same: list[dict],
        apart: list[dict],
        anchors: list[dict],
        links: list[dict],
    ):
        corrected = {row["Entry"]: row for row in headwords}
        self.words: list[Word] = []
        self.extra_spelling: dict[str, str] = {}
        for record in records:
            page, column, size = layout[record["id"]]
            fixed = corrected.pop(record["id"], None)
            native = record["native"].strip("* ")
            if fixed:
                if fixed["Typed"] != native:
                    raise SystemExit(f"headwords.tsv: {record['id']} is {native}, not {fixed['Typed']}")
                native = fixed["Native"]
                if fixed["Also"]:
                    self.extra_spelling[record["id"]] = fixed["Also"]
            native = native.rstrip(". ")
            form = fixed["Form"] if fixed and fixed["Form"] else printed_form(native, record.get("roman", ""))
            self.words.append(Word(record, record["id"], native, form, size == "loan", (page, column)))
        if corrected:
            raise SystemExit(f"headwords.tsv names entries that do not exist: {sorted(corrected)}")
        self.by_id = {word.key: word for word in self.words}
        self.compounds: dict[str, list[Word]] = defaultdict(list)
        self.left_out: list[tuple[str, str, str]] = []           # compounds that a correction removes: key, spelling, why
        self._add_compounds(compounds)
        self.by_key = self.by_id | {word.key: word for words in self.compounds.values() for word in words}
        self.other_words = {(row["Entry"], row["Other_Word"]) for row in apart if not row["Other"]}
        apart = [row for row in apart if row["Other"]]
        self.same = self._read_pairs(same, "same.tsv")
        self.apart = self._read_pairs(apart, "apart.tsv")
        if both := self.same & self.apart:
            raise SystemExit(f"same.tsv and apart.tsv both have {sorted(map(sorted, both))}")
        self._decided: set[frozenset] = set()                    # the pairs for which these tables overrule the spelling
        self._read_pairs(anchors, "anchors.tsv")
        self.anchors = {row["Entry"]: row["Other"] for row in anchors}
        self.links = {row["Entry"]: row for row in links}
        if unknown := set(self.links) - set(self.by_id):
            raise SystemExit(f"links.tsv names entries that do not exist: {sorted(unknown)}")
        if twice := set(self.links) & set(self.anchors):
            raise SystemExit(f"links.tsv and anchors.tsv both name {sorted(twice)}")
        self.spelled: dict[str, list[Word]] = defaultdict(list)
        self.formed: dict[str, list[Word]] = defaultdict(list)
        self.spelled_compounds: dict[str, list[Word]] = defaultdict(list)
        self.spelled_beside: dict[str, list[Word]] = defaultdict(list)      # by the other spellings that an entry prints
        for word in self.words:
            for native in {spelling(word.native), tight(word.native)}:
                self.spelled[native].append(word)
            for native in set(map(tight, word.spellings)):
                self.spelled_beside[native].append(word)
            self.formed[word.form.strip("-")].append(word)
            for compound in self.compounds[word.key]:
                others = [native for native in compound.spellings if is_same_word(compound.form, roman(native), not word.is_loan)]
                for native in {tight(compound.native), *map(tight, others)}:
                    self.spelled_compounds[native].append(compound)
        self._meanings: dict[str, list[str]] = {}
        self._sources: set[str] = set()                          # Sanskrit words of which another entry is the Tadbhava

    def _read_pairs(self, table: list[dict], name: str) -> set[frozenset]:
        """Words that Kittel equates. The pairs of same.tsv are one word although they look different, those of apart.tsv
        two words although they look alike. If the other word has no entry, its column in apart.tsv is empty. A compound in
        apart.tsv is another word than the entry of its spelling (ಬೆಳ್ಳಾನೆ "a white elephant" and "whiteness")."""
        for row in table:
            for entry, word in ((row["Entry"], row["Word"]), (row["Other"], row["Other_Word"])):
                if entry not in self.by_key or self.by_key[entry].native != word:
                    raise SystemExit(f"{name}: {entry} is not {word}")
        return {frozenset((row["Entry"], row["Other"])) for row in table}

    def alike(self, one: Word, other: Word) -> bool:
        """Whether two equated words are spellings of one word."""
        native = not (one.is_loan or other.is_loan)
        alike = is_same_word(one.form.strip("-"), other.form.strip("-"), native) and (native or not _differ_in_a_member(one, other))
        pair = frozenset((one.key, other.key))
        if pair in self.same if not alike else pair in self.apart:
            self._decided.add(pair)
            return not alike
        return alike

    def is_kept_apart(self, compound: Word, entry: Word) -> bool:
        """Whether apart.tsv says that a compound is not the entry that is spelled like it."""
        pair = frozenset((compound.key, entry.key))
        if pair in self.apart:
            self._decided.add(pair)
        return pair in self.apart

    def idle_pairs(self) -> list[tuple[str, ...]]:
        """The lines of same.tsv and apart.tsv that say what the rule says, or that name words that Kittel does not equate."""
        pairs = (self.same | self.apart) - self._decided
        return sorted(tuple(sorted(pair)) for pair in pairs)

    def _add_compounds(self, corrections: list[dict]) -> None:
        """The compounds of every entry, with the corrections of compounds.tsv."""
        fixed = {(row["Entry"], row["Number"]): row for row in corrections if row["Number"]}
        added = defaultdict(list)
        for row in corrections:
            if not row["Number"]:
                added[row["Entry"]].append(row)
        for head in self.words:
            number = 0
            for number, record in enumerate(head.compounds, 1):
                key, record = f"{head.key}:sub:{number}", dict(record)
                record["derived"] = [
                    self._corrected_form(form, fixed.pop((head.key, f"{number}.{at}"), None))
                    for at, form in enumerate(record.get("derived", []), 1)
                ]
                record["derived"] = [form for form in record["derived"] if form[0]]
                row = fixed.pop((head.key, str(number)), None)
                if row:
                    self._check(row, record["native"])
                    if not row["Native"]:
                        self.left_out.append((key, row["Typed"], row["Basis"]))
                        continue
                    if row["Native"] != record["native"]:
                        native, *others = re.split(" ?/ ?", row["Native"])
                        parts = record.get("parts", []) if native == record["native"] else []
                        record |= {"native": native, "spellings": [other for other in others if other], "parts": parts}
                    if row["Gloss"]:
                        record["senses"] = [""] if row["Gloss"] == "-" else _split_gloss(row["Gloss"])
                self._add_compound(head, key, record)
            for row in added.pop(head.key, []):
                number += 1
                native, *others = row["Native"].split(" / ")
                record = {"native": native, "spellings": others, "senses": _split_gloss(row["Gloss"])}
                self._add_compound(head, f"{head.key}:sub:{number}", record)
                for other in self.compounds[head.key][:-1]:      # it had been taken for a second spelling
                    if native in other.spellings:
                        other.record["spellings"] = [word for word in other.spellings if word != native]
        if fixed or added:
            raise SystemExit(f"compounds.tsv names compounds that do not exist: {[*fixed, *added]}")

    @staticmethod
    def _check(row: dict, typed: str) -> None:
        if row["Typed"] != typed:
            raise SystemExit(f"compounds.tsv: {row['Entry']} {row['Number']} is {typed}, not {row['Typed']}")

    def _corrected_form(self, form: list, row: dict | None) -> list:
        if not row:
            return form
        self._check(row, form[0])
        return [row["Native"], row["Gloss"] or form[1], form[2]]

    def _add_compound(self, head: Word, key: str, record: dict) -> None:
        native = record["native"]
        form = roman(native)
        start, bare = head.native.strip("-"), head.form.strip("-")
        if native.startswith(start) and form.startswith(roman(start)) and bare != roman(start):
            form = bare + form[len(roman(start)) :]              # the r̤ of the headword stays (ಆಟಗಾರ್ತಿ āṭagār̤ti)
        self.compounds[head.key].append(Word(record, key, native, form, head.is_loan, head.place, head))

    # ------------------------------------------------------------------ references

    @staticmethod
    def _points_back(word: Word, other: Word) -> bool:
        key = spelling(word.native)
        return any(spelling(ref[0]) == key and ref[1] in ("", word.number) for ref in other.equals)

    def _has_homonyms(self, word: Word) -> bool:
        return len(self.spelled[spelling(word.native)]) > 1

    def _close(self, word: Word, other: Word) -> bool:
        return self._points_back(word, other) or shares(word.content, other.content)

    def _mean_the_same(self, word: Word, other: Word) -> bool:
        one, two = self.meaning(word), self.meaning(other)
        return means_to_do(one) == means_to_do(two) and shares(words_of(" ".join(one)), words_of(" ".join(two)))

    def resolve(self, word: Word, native: str, number: str = "") -> Word | None:
        """The entry or compound that a reference names: an entry of this spelling, else a compound, else an entry that prints
        the spelling after its headword.

        Native words and loans are numbered separately, so a number can belong to two homonyms. The one is taken that
        points back and is printed in the same type or shares the meaning. If several are left, an affix goes with an
        affix, then a word with one in the same type, with one that points back, with one that shares the meaning, a verb
        with a verb. There is no answer if several with different meanings remain. Where these rules take the wrong one,
        same.tsv names the right one.
        """
        key = spelling(native)
        if not key:
            return None
        if word.head:
            for other in self.compounds[word.head.key]:
                if other is not word and tight(native) in map(tight, [other.native, *other.spellings]):
                    return other
            if spelling(word.head.native) == key and number in ("", word.head.number):
                return word.head
        found = self.spelled.get(key) or self.spelled.get(tight(native)) or self._other_ending(key)
        found = [other for other in found if other is not word]
        chosen = [other for other in found if frozenset((word.key, other.key)) in self.same]
        if len(chosen) == 1:
            if len(found) > 1:                                   # the table tells which of the homonyms is meant
                self._decided.add(frozenset((word.key, chosen[0].key)))
            return chosen[0]
        if word.is_affix and native.startswith("-"):
            found = [other for other in found if other.is_affix]
            if not found:
                return None
        elif not found:
            compounds = [other for other in self.spelled_compounds.get(tight(native), []) if other is not word]
            found = [other for other in compounds if self._close(word, other)] or compounds
            if tight(native) not in map(tight, word.spellings):
                found = found or [other for other in self.spelled_beside.get(tight(native), []) if other is not word]
            return found[0] if len(found) == 1 else None
        if number.isdigit():
            numbered = [other for other in found if other.number == number]
            differ = [other for other in numbered or found if word.content and other.content and not self._close(word, other)]
            if len(differ) == len(numbered or found):            # the homonyms were numbered anew after the reference
                numbered = [other for other in found if self._points_back(word, other) and shares(word.content, other.content)]
                if len(numbered) != 1:
                    numbered = differ if differ[0].number == number else []
            elif not numbered:
                numbered = [other for other in found if self._close(word, other)] or (found if len(found) == 1 else [])
            found = numbered
        for closer in (
            lambda other: self._points_back(word, other)
            and (other.is_loan == word.is_loan or shares(word.content, other.content)),
            lambda other: other.is_affix == native.strip().startswith("-"),
            lambda other: other.is_loan == word.is_loan,
            lambda other: self._points_back(word, other),
            lambda other: shares(word.content, other.content),
            lambda other: not (word.content or word.participles) or is_verb(other) == is_verb(word),
        ):
            if len(found) > 1:
                found = [other for other in found if closer(other)] or found
        first = found[0] if found else None
        if len(found) > 1 and all(
            shares(first.content, other.content) and is_verb(first) == is_verb(other) for other in found[1:]
        ):
            return first
        return found[0] if len(found) == 1 else None

    def _other_ending(self, key: str) -> list[Word]:
        """A loan in -ā stands under -e, one in -ī under -i, one in -ū under -u."""
        for long, short in (("ಾ", "ೆ"), ("ೀ", "ಿ"), ("ೂ", "ು")):
            if key.endswith((long, short)):
                return self.spelled.get(key[:-1] + (short if key.endswith(long) else long), [])
        return []

    def _part(self, form: str, number: str, last: bool, word: Word) -> Word | None:
        """The entry of a member of a divided headword. A last member can be a suffix with an entry of its own."""
        found = [other for other in self.formed.get(form.strip("-"), []) if other is not word]
        if number and len(found) > 1:
            found = [other for other in found if other.number == number] or found
        if len(found) > 1:
            found = [other for other in found if other.native.startswith("-") == last] or found
        if len(found) > 1:
            found = [other for other in found if other.is_loan == word.is_loan] or found
        return found[0] if len(found) == 1 else None

    # ------------------------------------------------------------------ meanings

    def meaning(self, word: Word, asked: frozenset = frozenset()) -> list[str]:
        """The senses of a word. A sense that is only "= X" is X's meaning; a later one stays empty if X has several."""
        if word.key in self._meanings:
            return self._meanings[word.key]
        asked |= {word.key}
        out = self._in_full(word, asked) if len(word.senses) == 1 and word.senses[0] else list(word.senses)
        empty = [at for at, sense in enumerate(out) if not sense]
        for at in empty:
            taken = self._taken(word, word.equals if at == 0 else word.equals_in.get(str(at + 1), []), asked)
            if at == 0 and len(out) > 1 and not taken:           # "Tbh. of X. 2, a flower"
                taken = self._taken(word, word.tadbhava_of, asked)
            under = self.printed_under(word) if len(out) == 1 else None
            if under and under.key not in asked and (under.repeated or any(self.meaning(under, asked))):
                out = list(self.meaning(under, asked)) or [""]
            elif len(out) == 1:
                others = [taken] + [self._taken(word, named, asked) for named in pointers(word)]
                if word.participle_of:                           # "= ಕಡಿದು. P. p. of ಕಡಿ": what the verb means
                    others = [others[1], taken, *others[2:]]
                out = self._explained(word, [senses for senses in others if senses], asked) or self._taken(word, synonym(word), asked, only_explains=True)
                out = out or [""]
            elif len(taken) == 1:
                out[at] = taken[0]
            elif at == empty[0] == 0 and len(taken) == len(empty) and not any(word.equals_in.values()):
                for place, sense in zip(empty, taken):           # "1. 2. = X 1. 2"
                    out[place] = sense
                break
            elif at == 0:                                        # "= X. 2, a copy": the first meaning is all that X means
                out[0] = "; ".join(without_stop(sense) for sense in taken if sense)
        if len(asked) == 1:
            self._meanings[word.key] = out
        return out

    def meaning_of_family(self, word: Word) -> list[str]:
        """The meaning of an entry or, if it has none, of the word that it is another spelling of. A plural, a participle and
        the like stay without one: their note says what they are."""
        senses = self.meaning(word)
        while not any(senses) and word.link and word.link[0] == "variant" and not word.participle_of and not forms_of(word):
            word = self.by_id.get(word.link[1][0])
            if not word:
                break
            senses = self.meaning(word)
        return senses

    def printed_under(self, word: Word) -> Word | None:
        """ "ಅಱಗುಲಿ. see s. ಅಱ 2": the word is explained among the compounds of that entry."""
        return None if word.head or any(word.senses) or word.equals else next(self._compounds_named(word), None)

    def _compounds_named(self, word: Word) -> Iterator[Word]:
        """The compounds of this spelling in the entries to which "see s. X" leads."""
        named = [name for text in word.see for name in re.findall(rf"({KANNADA}+)-?(?: (\d+))?", text)]
        for other in self.spelled_compounds.get(tight(word.native), []) if named else []:
            head = spelling(other.head.native)
            if any(spelling(native) == head and number in ("", other.head.number) for native, number in named):
                yield other

    def _in_full(self, word: Word, asked: frozenset) -> list[str]:
        """ "ಕಳವಳ. anxiety, etc. see s. ಕಳ 3": the entry repeats a part of what stands among the compounds of ಕಳ."""
        for other in [] if word.head else self._compounds_named(word):
            senses = [] if other.key in asked else self.meaning(other, asked)
            if words_of(word.senses[0]) and words_of(word.senses[0]) <= words_of(" ".join(senses)):
                return list(senses)
        return list(word.senses)

    def _taken(self, word: Word, named: list, asked: frozenset, only_explains: bool = False) -> list[str]:
        for reference in sorted(named, key=lambda ref: not (len(ref) > 2 and ref[2])):      # "= X, etc." first
            other = self.resolve(word, *reference[:2])
            if not other or other.key in asked or named == see_only(word) and not self.alike(word, other):
                continue
            if forms_of(word) and frozenset((word.key, other.key)) in self.apart:
                continue                                         # ಕಾವ, a participle of ಕಾ "to guard", "= ಕಾಬ" of ಕಾಣ್ "to see"
            senses = self.meaning(other, asked)
            if len(reference) > 3:                               # "= X No. 2": only that meaning
                senses = [senses[number - 1] for number in reference[3] if number <= len(senses)]
            if any(senses) and not (only_explains and len(senses) > 1):
                return senses                                    # a synonym that means several things explains nothing
        return self._taken_from_variant(word, named, asked) if word.head else []

    def _explained(self, word: Word, others: list[list[str]], asked: frozenset) -> list[str]:
        """ "Tbh. of ದನ್ತ (ಪಲ್)": of the meanings of danta only the one that pal "tooth" has."""
        listed = re.match(rf"{KANNADA}+(?:, {KANNADA}+)*(?=[ .,;]*(?:[A-Z].*)?$)", (word.explained_by.get("1") or [""])[0])
        known = [self.resolve(word, name) for name in listed[0].split(", ")[:3]] if listed and others else []
        content = [words_of(" ".join(self.meaning(other, asked))) for other in known if other and other.key not in asked]
        for senses in others:
            if meant := [sense for sense in senses if any(words_of(sense) & words for words in content)]:
                return meant
        return others[0] if others else []

    def _taken_from_variant(self, word: Word, named: list, asked: frozenset) -> list[str]:
        """In the compounds of ಅಡ್ಡ "= ಅಡ-" stands for the same compound of ಅಡ."""
        start = spelling(word.head.native)
        if not spelling(word.native).startswith(start):
            return []
        rest = spelling(word.native)[len(start) :]
        for name, number, *_ in named:
            if spelling(name) not in {spelling(ref[0]) for ref in word.head.equals}:
                continue
            for other in self.spelled_compounds.get(tight(spelling(name) + rest), []):
                if other.key not in asked and any(senses := self.meaning(other, asked)):
                    return senses
        return []

    # ------------------------------------------------------------------ what each entry hangs on

    def connect(self) -> None:
        """Give every entry at most one link. Its own origin comes first; the other spellings of a word hang on the one
        that has an origin, or on the one that the others point to. A word of anchors.tsv hangs on the entry or compound
        named there, and does not join the families of the other words that it is equated with."""
        for word in self.words:
            self._link_to_origin(word)
        near = self._equations()
        free = defaultdict(dict)
        for key, others in near.items():
            if key not in self.anchors:
                free[key] = {other: name for other, name in others.items() if other not in self.anchors}
        for family in self._families(free):
            self._connect_family(family, free)
        for key in self.anchors:
            self._connect_beside(self.by_id[key], near[key])
        for word in self.words:
            if not word.link and not near[word.key]:
                self._link_to_compound(word)

    def _link_to_compound(self, word: Word) -> None:
        """The word itself, its other spelling, or the word that it is an abbreviation of, stands among the compounds of an
        entry."""
        if under := self.printed_under(word):
            self.hang(word, "variant", [under.key], "see s.", under.head.native)
            return
        named = [('"=" a compound', reference) for reference in word.equals]
        for rule, reference in named + [("form of", reference) for reference in related(word)]:
            other = self.resolve(word, *reference[:2])
            if (word.key, reference[0]) in self.other_words:
                continue
            if other and other.head and (rule == "form of" or self.alike(word, other)):
                if any(self.resolve(other, *source[:2]) is word for source in other.tadbhava_of):
                    return                                   # ಸಿರಿಕಣ್ಡ, "Tbh. of ಶ್ರೀಖಣ್ಡ", is the younger form
                if not any(self.meaning(other)):
                    self._meanings[other.key] = self.meaning(word)
                if any(self.meaning(other)):
                    self.hang(word, "variant", [other.key], rule, reference[0])
                return

    def _connect_family(self, family: list[Word], near: dict) -> None:
        inside = {word.key for word in family}
        origins = [word for word in family if word.link]
        pointed_to = [self.by_id[key] for word in origins for key in word.link[1] if key in inside and not self.by_id[key].link]
        pointed_to += [word for word in family if word.key in self._sources and not word.link]
        roots = [word for word in origins if not inside & set(word.link[1])]
        roots = roots and roots + list(dict.fromkeys(pointed_to)) or [
            max(pointed_to or family, key=lambda word: self._weight(word, near))
        ]
        for word in roots:
            word.base = word.key
        queue = deque(roots)
        while queue:
            word = queue.popleft()
            base = self.by_id[word.base]
            for key in near[word.key]:
                other = self.by_id[key]
                if other.base:
                    continue
                other.base = base.key
                if not other.link:
                    same_meaning = not other.content or not base.content or shares(other.content, base.content)
                    on = base if word is base or same_meaning and self.alike(other, base) else word
                    self.hang(other, "variant", [on.key], '"="', near[word.key][key])
                queue.append(other)

    def _connect_beside(self, word: Word, near: dict[str, str]) -> None:
        """What is equated with a word of anchors.tsv and has no origin hangs on that word."""
        base = self.by_id[self.root(word)]
        for key, name in near.items():
            other = self.by_id[self.root(self.by_id[key])]
            if other is not base and not other.link:
                same_meaning = not other.content or not base.content or shares(other.content, base.content)
                on = base if same_meaning and self.alike(other, base) else word
                self.hang(other, "variant", [on.key], '"="', name)

    def hang(self, word: Word, kind: str, keys: list[str], rule: str, evidence: str) -> bool:
        """Set the link of a word unless that would close a circle."""
        if any(self._leads_to(key, word.key) for key in keys):
            word.reasons.append((f"{rule}: circle", evidence))
            return False
        word.link = (kind, keys)
        word.reasons.append((rule, evidence))
        return True

    def root(self, word: Word) -> str:
        """The entry that a spelling, a participle or another form goes back to."""
        while word.link and word.link[0] in ("variant", "participle", "form") and word.link[1][0] in self.by_id:
            word = self.by_id[word.link[1][0]]
        return word.key

    def _leads_to(self, start: str, goal: str) -> bool:
        waiting, seen = [start], set()
        while waiting:
            key = waiting.pop()
            if key == goal:
                return True
            if key in seen:
                continue
            seen.add(key)
            entry = key.split(":sub:")[0]
            if entry != key:
                waiting.append(entry)
            elif (link := self.by_id[key].link) and link[0] in ("variant", "participle", "form", "derived", "compound"):
                waiting += link[1]
        return False

    def _link_to_origin(self, word: Word) -> None:
        listed = self.links.get(word.key)
        if listed and listed["Target"]:                          # without a target: a match that was looked at and refused
            kind = "dedr" if listed["Target"].startswith(("d", "j")) else "borrowed"       # a loan from a set of Jambu's: id:j15
            word.link = (kind, [listed["Target"]])
            word.reasons.append((listed["Rule"], listed["Evidence"]))
            if word.is_loan and word.tadbhava_of and (source := self.resolve(word, *word.tadbhava_of[0][:2])):
                self._sources.add(source.key)
            return
        if anchor := self.anchors.get(word.key):
            other = self.by_key[anchor]
            rule = '"=", the entry by hand' if self._names(word, other) or self._names(other, word) else "by hand"
            self.hang(word, "variant", [anchor], rule, other.native)
            return
        for reference in word.participle_of:
            other = self.resolve(word, *reference[:2])
            if other and not other.head and self.hang(word, "participle", [other.key], "P. p. of", reference[0]):
                return
        forms = [("form", ref) for _, references in forms_of(word) for ref in references]
        for kind, reference in forms + [("variant", ref) for ref in related(word)]:
            other = self.resolve(word, *reference[:2])
            if other and not other.head and self.hang(word, kind, [other.key], "form of", reference[0]):
                return
        members = [] if word.is_loan and word.tadbhava_of else self._members_of_headword(word)
        if members:
            kind = "derived" if members[-1].is_affix else "compound"
            if self.hang(word, kind, [member.key for member in members], "division", " + ".join(p[0] for p in word.division)):
                return
        if word.is_loan == bool(word.tadbhava_of):               # "fr." among the loans is a derivation in Sanskrit
            named, kind, rule = (word.tadbhava_of, "variant", "Tbh. of") if word.is_loan else (word.__getattr__("from"), "derived", "fr.")
            found = [(ref, self.resolve(word, *ref[:2])) for ref in named]
            found = [(ref, other) for ref, other in found if other and not other.head]
            if found and (word.is_loan or not word.doubts):
                chosen = found[:1] if word.is_loan else found
                self.hang(word, kind, [other.key for _, other in chosen], rule, chosen[0][0][0])

    @staticmethod
    def _names(word: Word, other: Word) -> bool:
        """Whether the book gives the other word, or one that is spelled like it, as the same as this one."""
        references = [*word.equals, *see_only(word), *related(word), *word.tadbhava_of, *([native] for native in word.spellings)]
        return spelling(other.native) in {spelling(reference[0]) for reference in references}

    def _members_of_headword(self, word: Word) -> list[Word]:
        """The entries of the parts of a native headword. A loan was divided in Sanskrit, not in Kannada, unless its last
        part is a Kannada suffix."""
        parts = word.division
        if len({form for form, _ in parts}) < len(parts):            # ಳಳ "to move about" is not made of two letters ಳ
            return []
        members = [self._part(form, number, at == len(parts), word) for at, (form, number) in enumerate(parts, 1)]
        if word.is_loan:
            suffix = len(parts) == 2 and members[1] and members[1].is_affix and members[1].form.strip("-")
            return members if suffix in KANNADA_SUFFIXES and members[0] else []
        return [member for member in members if member]

    def _equations(self) -> dict[str, dict[str, str]]:
        """The entries that are equated and are spellings of one word."""
        near: dict[str, dict[str, str]] = defaultdict(dict)
        for word in self.words:
            beside = [[native, ""] for native in word.spellings]     # "ಗೃಹ, ಗೇಹ"
            for reference in (word.equals or ([] if self.printed_under(word) else see_only(word))) + beside:
                other = self.resolve(word, *reference[:2])
                if not other or other.head or not self.alike(word, other):
                    continue
                says_more = any(other.senses) or other.equals or other.see or other.compounds or self._has_homonyms(other)
                beside_it = reference in beside and says_more
                unsure = word.is_loan != other.is_loan or beside_it
                if "equals" in word.doubts and spelling(word.native) == spelling(other.native):
                    unsure = bool(word.content and other.content)       # "ಚುಂಚು 3 = ಚುಂಚು 1 ?"
                if unsure and not self._close(word, other) and not (beside_it and self._mean_the_same(word, other)):
                    continue
                near[word.key].setdefault(other.key, reference[0])
                near[other.key].setdefault(word.key, reference[0])
        return near

    def _families(self, near: dict) -> list[list[Word]]:
        out, seen = [], set()
        for word in self.words:
            if word.key in seen or not near[word.key]:
                continue
            family, waiting = [], [word.key]
            seen.add(word.key)
            while waiting:
                key = waiting.pop()
                family.append(self.by_id[key])
                for other in near[key]:
                    if other not in seen:
                        seen.add(other)
                        waiting.append(other)
            out.append(family)
        return out

    def _weight(self, word: Word, near: dict) -> tuple:
        """The spelling on which the others hang. "= X, etc." points to the one that has the full list; otherwise a loan with
        the sounds of Sanskrit goes before one that has lost them (ಪುಷ್ಪವತಿ, ಪುಱ್ಪವತಿ)."""
        key = spelling(word.native)
        named = [ref for other in near[word.key] for ref in self.by_id[other].equals if spelling(ref[0]) == key]
        full = any(sense and not re.search(r"\betc\.?$", sense) for sense in word.senses)
        learned = len(re.findall("[kgcjṭḍtdpb]h|[śṣṛḥ]", word.form)) if word.is_loan else 0
        page, entry = map(int, re.findall(r"\d+", word.key))
        pointed_to = sum(len(ref) > 2 and ref[2] for ref in named)
        return not word.is_affix, pointed_to, learned, full, any(word.senses), len(named), -page, -entry


def pointers(word: Word) -> list[list]:
    """Where the meaning of an entry without one can stand, besides the words that it equals."""
    seen = [] if word.head else see_only(word)                   # a compound only says where its proverb is printed again
    return [named for named in (word.participle_of, word.tadbhava_of, related(word), seen) if named]


_FORM_OF = re.compile(r"(?!its |.*(?:suffix|verbal noun|same as)).* of(?: -)?$")


def forms_of(word: Word) -> list[tuple[str, list[list]]]:
    """What the entry is a form of: [("the plural of", [["ಆ", ""]])]."""
    out = []
    for label, text in word.forms:
        named = re.match(rf"-?{KANNADA}+(?: \d)?(?:, {KANNADA}+(?: \d)?)*", text.strip())
        if named and _FORM_OF.match(label):
            out.append((label, [_numbered(native) for native in named[0].split(", ")]))
    return out


def related(word: Word) -> list[list]:
    """The word that the entry is an abbreviation, another reading, a colloquial form or a misspelling of."""
    named = [relation[1] for relation in word.relations if len(relation) > 1]
    return [_numbered(name) for name in named if re.fullmatch(rf"{KANNADA}+(?: \d)?", name)]


def _numbered(name: str) -> list:
    """ "ಅಯ್ದು 1" → [ಅಯ್ದು, 1]."""
    return [*name.split(" "), ""][:2]


def see_only(word: Word) -> list[list]:
    """An entry that has nothing but "see X" or "cf. X"."""
    if any(word.senses) or word.equals or word.participle_of or word.tadbhava_of or len(word.see) != 1:
        return []
    named = re.fullmatch(rf"(?:see|cf\.|=)\s+(-?{KANNADA}+)(?!-)(?:\s*(\d+))?(?:,?\s*(etc)?[^\w?]*)", word.see[0].strip())
    return [[named[1], named[2] or "", bool(named[3])]] if named else []


def synonym(word: Word) -> list[list]:
    """The Kannada word that explains an entry without an English meaning, if it is only one."""
    texts = [re.sub(r"[\s.,;?]+$", "", text) for text in word.explained_by.get("1", [])]
    return [[text, ""] for text in texts[:1] if re.fullmatch(f"{KANNADA}+", text)]
