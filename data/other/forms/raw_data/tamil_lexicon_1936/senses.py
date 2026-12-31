"""The meanings of every article as they are installed: worded, labelled, and with "See X" replaced by the meaning of X."""

from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import english
import parse
from book import Article, Book, skeleton
from origin import Claim, read

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------- labels

PLACES = {
    "Loc": "local", "Madr": "Madras", "Madu": "Madura", "Tinn": "Tinnevelly", "Tj": "Tanjore", "Tp": "Trichinopoly", "Coim": "Coimbatore",
    "Sm": "Salem", "Rd": "Ramnad", "Pudu": "Pudukkottai", "C. N": "Cheṭṭi Nāṭu", "N. A": "North Arcot", "S. A": "South Arcot",
    "Cg": "Chingleput", "Ct": "Chittoor", "Cd": "Cuddapah", "Nāñ": "Nāñcil Nāṭu", "Kodai": "Kodaikanal", "Āṉaimalai": "Āṉaimalai Hills",
    "Tranquebar": "Tranquebar", "Pond": "Pondicherry", "Fr. In": "French India", "Trav": "Travancore", "Ceylon": "Ceylon", "J": "Jaffna",
    "Mahārāṣṭra": "Mahārāṣṭra", "North": "North", "South": "South",
}
SPEAKERS = {
    "Brāh": "Brahmins", "Smārta": "Smārta Brahmins", "Vaiṣṇ": "Vaiṣṇavas", "Šaiva": "Šaivas", "Chr": "Christians", "R. C": "Roman Catholics",
    "Muham": "Muslims", "Mercant": "merchants", "Weav": "weavers", "Oilmonger": "oilmongers", "Parav": "Paravar", "Paṟaiya": "Paṟaiyar",
    "Vaḷḷuva": "Vaḷḷuvar", "Villi": "Villiyar", "Kaḷḷar": "Kaḷḷar", "Maṟavar": "Maṟavar", "Kuṟava": "Kuṟavar", "Kāṭar": "Kāṭar",
    "Iruḷar": "Iruḷar", "Pulaiya": "Pulaiyar", "Kōmuṭṭi": "Kōmuṭṭi", "Cempaṭava": "Cempaṭavar", "Nāṭ. Cheṭṭi": "Nāṭṭukkōṭṭai Cheṭṭis",
}
STYLES = {
    "Colloq": "colloquial", "Mod": "modern", "Vul": "vulgar", "Slang": "slang", "Cant": "cant", "Prov": "proverb", "Nurs": "nursery",
    "Obs": "obsolete", "Bible": "Bible", "Mil": "military", "Naut": "nautical",
}
CLASSES = {
    "tr": "transitive", "intr": "intransitive", "n": "noun", "v": "verb", "adj": "adjective", "adv": "adverb", "int": "interjection",
    "part": "particle", "pron": "pronoun", "conj": "conjunction", "prep": "preposition", "aux": "auxiliary verb", "caus": "causative",
    "ind": "indeclinable", "pple": "participle",
}


def label(usage: str) -> str:
    """How a label of usage reads before a meaning."""
    if usage in SPEAKERS:
        return f"among {SPEAKERS[usage]}"
    return STYLES.get(usage) or PLACES[usage]


def class_label(printed: str) -> str:
    """"v. tr" -> transitive; "tr. & intr" -> transitive and intransitive."""
    names = [CLASSES[word] for word in re.findall("[a-z]+", printed) if word in CLASSES]
    if len(names) > 1 and "verb" in names:
        names.remove("verb")
    return " and ".join(dict.fromkeys(names))


# ---------------------------------------------------------------- capitals

_KEEP = set(unicodedata.normalize("NFC", (HERE / "capitals.txt").read_text(encoding="utf-8")).split())
_NEXT = {  # these keep their capital only before a capitalised word ("Mount Mēru")
    "South", "North", "West", "East", "Southern", "Northern", "Western", "Eastern", "Mount", "Lord", "Goddess", "Tiru", "Supreme", "Milky",
    "Prophet", "Bay", "Saint", "Sage", "King", "Cape", "St", "Lake", "River", "New", "Old", "Great", "Sir", "Emperor", "Prince", "Queen",
}
_FIRST = re.compile(r"(?P<before>[^\w]*)(?P<word>[^\W\d_]+(?:['’][^\W\d_]+)?)(?P<after>.?\s?[^\W\d_]?)")


def lower(text: str, definition: str = "") -> str:
    """``text`` with a small first letter, unless its first word is a name. ``definition`` is the Tamil one."""
    if english.NEW in text:
        return "".join(lower(part, definition) for part in text.split(english.NEW))
    if remark := re.match(r"\([^()]*\)\s*(?=[A-ZŠ])", text):  # "(with negative verb) Even a day"
        return lower(remark[0]) + lower(text[remark.end():], definition)
    found = _FIRST.match(text)
    if not found or not found["word"][0].isupper():
        return text
    word, after = found["word"], found["after"]
    if word in _KEEP or len(word) > 1 and word.isupper() or len(word) == 1 and after[:1] == ".":
        return text
    if word in _NEXT and re.match(r"[ -]", after) and after[-1:].isupper():
        return text
    if word == "Mercury" and "புத" in definition or word == "Cancer" and re.search("கர்க்|கடக|நண்டு", definition):
        return text
    i = found.start("word")
    return text[:i] + text[i].lower() + text[i + 1:]


# ---------------------------------------------------------------- senses

Named = tuple[str, str, list[Article]]  # (see | also | cf | corr …, word, the articles it fits)


@dataclass
class Sense:
    number: int  # as printed; 0 = the article has only one
    section: int
    text: str = ""
    literal: str = ""
    labels: list[str] = field(default_factory=list)  # word class of a later section, subjects
    usage: list[str] = field(default_factory=list)  # canonical labels of usage
    claims: list[Claim] = field(default_factory=list)  # origin of this meaning alone
    origin: str = ""  # its note as printed
    cognates: list[str] = field(default_factory=list)
    target: Article | None = None  # the article that "See X" names
    wanted: str = ""  # numbers of the meanings that are meant ("See X, 2")
    source: Article | None = None  # where a meaning was taken over from
    supplied: bool = False  # the meaning of a word that the book has no entry for, from references.csv
    references: list[Named] = field(default_factory=list)

    def say(self, skip: tuple[str, ...] = ()) -> str:
        labels = [*self.labels, *(label(u) for u in self.usage if u not in skip)]
        return (f"({'; '.join(dict.fromkeys(labels))}) " if labels else "") + self.text


@dataclass
class Reading:
    """What is said about an article as a whole."""

    senses: list[Sense] = field(default_factory=list)
    usage: list[str] = field(default_factory=list)  # labels that hold for every meaning
    references: list[Named] = field(default_factory=list)
    authorities: list[str] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)  # said before the first meaning: "āṭṭai in compounds"
    unclear: list[str] = field(default_factory=list)  # references without exactly one article


_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
# "Corr. of ‹X›" and its kind: without a meaning of its own the word has that of X.
VARIANT = {"corr", "a corr", "dial. var", "var", "colloq", "vul", "contr", "abbr", "metath"}
FORM = {"caus", "fem", "redupl", "neg", "pl", "sing", "imp", "dim", "hon", "pple", "masc", "voc", "obl", "intens"}


def numbers(printed: str) -> set[int]:
    """"1, 2, 6-12" -> the numbers meant"""
    out: set[int] = set()
    for first, last in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", printed):
        out |= set(range(int(first), int(last or first) + 1))
    return out


def name(word: str) -> tuple[int, bool, str]:
    """A word as the book cites it: "ஆ⁶-" is the sixth homonym, a verb, spelled ஆ."""
    word = unicodedata.normalize("NFC", word)
    digits = re.search("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", word)
    spelling = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", "", word).strip()
    return (int(digits[0].translate(_SUPERSCRIPT)) if digits else 0, spelling.endswith("-"),
            re.sub(r"\[[^\]]*\]|\([^)]*\)|[\s.-]", "", spelling))


def _letters(word: str) -> str:
    return re.sub(r"[\s.-]", "", unicodedata.normalize("NFC", word))


def _decided() -> dict[tuple[int, int, str], dict[str, str]]:
    """references.csv: what a reference means that fits several articles or none."""
    with (HERE / "references.csv").open(encoding="utf-8", newline="") as file:
        return {(int(r["page"]), int(r["entry"]), _letters(r["word"])): r for r in csv.DictReader(file)}


class Senses:
    def __init__(self, book: Book):
        self.book = book
        self.decided = _decided()
        self.used: set[tuple[int, int, str]] = set()
        self.own = {a.place: self._own(a) for a in book.articles}
        self._full: dict[tuple[int, int], list[Sense]] = {}

    # ------------------------------------------------------------ finding a word of the book

    def find(self, word: str, article: Article) -> list[Article]:
        """The articles that a word in Tamil script names."""
        number, verb, spelling = name(word)
        found = self._spelled(spelling, number, verb, article)
        if not found and (noun := re.fullmatch("(.+?)(?:த்)?தல்", spelling)):  # the verbal noun stands for the verb
            found = [a for a in self._spelled(noun[1], number, True, article) if a.verb]
        return found

    def _spelled(self, spelling: str, number: int, verb: bool, article: Article) -> list[Article]:
        parts = (True, False) if article.supplement else (False, True)  # each part numbers its homonyms anew
        for script in dict.fromkeys((spelling, spelling.replace("ெள", "ௌ"))):
            every = {part: [a for a in self.book.by_tamil.get((part, script), ()) if a is not article] for part in parts}
            for found in (
                [a for a in every[parts[0]] if not number or a.head.number == number],
                every[False] if len(every[False]) == 1 and not every[False][0].head.number else [],  # printed without its number
                [a for a in every[parts[1]] if not number or a.head.number == number],
            ):
                if len(found) > 1:
                    found = [a for a in found if a.verb == verb] or found
                if found:
                    return found
        return []

    def _one(self, word: str, article: Article, sense: str = "") -> tuple[Article | None, list[Article], str]:
        """The article that is meant, all that fit, and the numbers of the meanings.

        Where the book does not give the number of a homonym, it is the one with the meaning of that number, of the same
        word class and conjugation, from the same foreign word; what this leaves open is decided in references.csv.
        """
        key = (*article.place, _letters(word))
        if key in self.decided:
            self.used.add(key)
            row = self.decided[key]
            one = self.book.by_place[int(row["to_page"]), int(row["to_entry"])] if row["to_page"] else None
            return one, [one] if one else [], row["meanings"] or sense
        found = left = self.find(word, article)
        wanted = max(numbers(sense), default=0)
        for test in (
            lambda a: not wanted or len(a.sections[0].meanings) >= max(wanted, 2),
            lambda a: any(m.text and not re.match("See ", m.text) for s in a.sections for m in s.meanings),
            lambda a: _class(a) == _class(article),
            lambda a: _conjugation(a) == _conjugation(article),
            lambda a: _source(a) & _source(article),
        ):
            if len(left) > 1:
                left = [a for a in left if test(a)] or left
        return (left[0] if len(left) == 1 else None), found, sense

    # ------------------------------------------------------------ what the article itself says

    def _own(self, a: Article) -> Reading:
        out = Reading()
        for i, section in enumerate(a.sections):
            lead = english.word(section.lead) if section.lead else english.English()
            said = re.sub(r"^(?:\((?:‹[^›]*›|\^[^^]*\^)\.?\)\s*\.?\s*)+", "", section.lead) + " Aa"
            literal = parse._LITERAL.match(said) or parse._LITERAL_ONLY.match(said)
            if re.search(r"[^\W\d_]{2}", lead.text) and not literal and not section.lead.startswith("^"):
                out.remarks.append(re.sub(r"^\((.*)\)$", r"\1", lead.text))
            out.authorities += lead.authorities
            shared = list(section.head.usage) + (["J"] if "J" in lead.authorities else [])
            shared += re.findall("Loc|Colloq|Tinn|Vul", " ".join(section.head.classes))  # "_n. Loc_."
            named = class_label(section.label) if i else ""
            if not i:
                out.usage += [u for u in shared if len(a.sections) == 1]
            for m in section.meanings:
                told = english.word(m.text)
                usage = usage_of(m)
                usage += [u for u in shared if u not in usage and not (not i and len(a.sections) == 1)]
                if "J" in told.authorities or any(re.search(r"\^J\^", s) for s in m.sources):
                    usage.append("J")
                out.authorities += told.authorities
                sense = Sense(m.number, i, lower(told.text, " ".join(m.tamil[:1])), english.word(m.literal).text or (
                    english.word(literal["english"]).text if literal and m is section.meanings[0] else ""))
                sense.labels = [x for x in (named, class_label(" ".join(m.head.classes)), *lead.subjects, *told.subjects) if x]
                sense.usage = list(dict.fromkeys(usage + m.head.usage))
                sense.origin, sense.cognates = m.head.origin, m.head.cognates
                if m.head.origin and (section.head.origin or i or m is not section.meanings[0]):
                    sense.claims = read(m.head.origin)
                self._refer(a, out, sense, told, m)
                out.senses.append(sense)
            if lead.references and not any(s.text or s.target for s in out.senses):  # "See ‹X›. 1. (source.) 2. (source.)"
                one, found, wanted = self._one(lead.references[0].word, a, lead.references[0].sense)
                out.references.append(("see", lead.references[0].word, found))
                out.senses[-1].references.append(out.references[-1])
                out.senses[-1].target, out.senses[-1].wanted = one, wanted
        return out

    def _refer(self, a: Article, out: Reading, sense: Sense, told: english.English, m: parse.Meaning) -> None:
        for r in told.references:
            one, found, wanted = self._one(r.word, a, r.sense)
            out.references.append((r.how, r.word + (f", {r.sense}" if r.sense else ""), found))
            sense.references.append(out.references[-1])
            if sense.text:
                continue
            row = self.decided.get((*a.place, _letters(r.word)), {})
            if row.get("gloss"):
                sense.text, sense.supplied = row["gloss"], True
            elif one and not sense.target:
                sense.target, sense.wanted = one, wanted
            elif not one:
                out.unclear.append(r.word)
        if sense.text or sense.target:
            return
        for claim in sense.claims or (a.claims if len(out.senses) == 0 else []):  # "Corr. of ‹X›."
            if claim.sign in VARIANT | FORM and claim.terms and claim.terms[0].kind == "tamil":
                word = claim.terms[0].text
                one, found, wanted = self._one(word, a)
                out.references.append((claim.sign, word, found))
                gloss = self.decided.get((*a.place, _letters(word)), {}).get("gloss")
                if gloss:
                    sense.text, sense.supplied = gloss, True
                    return
                if one:
                    sense.target, sense.wanted = one, wanted
                    return
                out.unclear.append(word)
        if m.tamil and not told.references:  # only a Tamil synonym is given
            word = english.reference(m.tamil[0])
            one, found, wanted = self._one(word, a) if word and " " not in word else (None, [], "")
            if one:
                out.references.append(("see", word, found))
                sense.references.append(out.references[-1])
                sense.target, sense.wanted = one, wanted

    # ------------------------------------------------------------ the full list of meanings

    def full(self, a: Article, seen: tuple = ()) -> list[Sense]:
        """The meanings of an article, those of other articles taken over where it only refers to them."""
        if a.place in self._full:
            return self._full[a.place]
        if a.place in seen:
            return []
        out: list[Sense] = []
        for sense in self.own[a.place].senses:
            if sense.text or not sense.target:
                out.append(sense)
                continue
            taken = self.full(sense.target, (*seen, a.place))
            wanted = numbers(sense.wanted)
            picked = [s for s in taken if s.number in wanted and not s.section] if wanted else []
            for s in picked or taken:
                out.append(replace(
                    s, number=sense.number, section=sense.section, claims=[], origin="", cognates=[], target=sense.target,
                    source=s.source or sense.target, labels=[*sense.labels, *(x for x in s.labels if x not in sense.labels)],
                    usage=list(dict.fromkeys(sense.usage + s.usage)), references=sense.references))
        told: list[Sense] = []
        for sense in out:
            twin = next((i for i, s in enumerate(told) if s.text.lower() == sense.text.lower() and s.labels == sense.labels), None)
            if not sense.text:
                continue
            if twin is None or sense.claims or sense.cognates:
                told.append(sense)
            elif sense.references:
                told[twin] = replace(told[twin], references=told[twin].references + [r for r in sense.references if r not in told[twin].references])
        if not seen:
            self._full[a.place] = told
        return told

    def everywhere(self, a: Article) -> list[str]:
        """Labels of usage that hold for all meanings."""
        senses = self.full(a)
        shared = [u for u in (senses[0].usage if senses else []) if all(u in s.usage for s in senses)]
        return list(dict.fromkeys(self.own[a.place].usage + shared))

    def gloss(self, a: Article) -> str:
        senses, skip = self.full(a), tuple(self.everywhere(a))
        if len(senses) == 1:
            return senses[0].say(skip)
        return "; ".join(f"({i}) {s.say(skip)}" for i, s in enumerate(senses, 1))


def usage_of(m: parse.Meaning) -> list[str]:
    out = []
    for printed in m.usage:
        if printed in parse.LABELS.values():
            out.append(printed)
        elif found := parse.labels(printed):
            out += found[0]
    return out


def _source(a: Article) -> set[str]:
    """The foreign words that an article is derived from, roughly spelled."""
    return {skeleton(t.text) for c in a.claims[:1] for t in c.terms[:1] if t.kind == "foreign"}


def _conjugation(a: Article) -> str:
    """"11 v. intr" -> 11"""
    return (re.findall(r"^\d+", " ".join(a.sections[0].head.classes).strip()) or [""])[0]


def _class(a: Article) -> str:
    words = " ".join(a.sections[0].head.classes)
    return "verb" if a.verb or re.search(r"\bv\b", words) else (re.findall("[a-z]+", words) or [""])[0]
