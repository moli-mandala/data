#!/usr/bin/env python3
"""Test what the two tables of decisions say about Turner's dictionary and the DEDR (``build_links.py --claims``).

The compiled tables in ``cldf/`` have Turner's entries and the words that he cites in them.  His text, in
``data/cdial/cdial.pickle``, also has the words that he only names: beside another word of the entry, in
the note in square brackets, or where he refers from one word to another ("kārita- see karṓti").  A
decision says where the word stands, so this reads the entry and looks there, and it also looks whether
a word that Turner is said not to cite is there after all.

Words that Turner lacks and that came from Dravidian are linked to the Dravidian Etymological Dictionary (DEDR).
Its entries are in the same tables, and so is the line at their end where it compares words of other languages.
"""

from __future__ import annotations

import csv
import functools
import html
import pickle
import re
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "data/other/forms/raw_data"))

from sheth_segment import romanize  # noqa: E402

CITED = re.compile(r"(?P<word>(?P<language>Pk|Ap)\. (?P<form>\S+(?: [^\s'(]+)?)(?: '.*?')?)(?: \((?P<place>note|text|\d\S*)\))?")
# A word of the DEDR, and a Prakrit word that it compares
DRAVIDIAN = re.compile(r"(?P<language>\S+) (?P<form>.+?) '(?P<gloss>.+)'")
COMPARED = re.compile(r"Pkt\. (?P<form>\S+)(?: '(?P<gloss>.+)')?")
WORD = re.compile(r"(°?)([a-zāīūṛṝḷēōïüṁḥṅñṭḍṇśṣ]+)", re.I)
# Turner's abbreviations of the later languages.  What stands before the first of them is Sanskrit.
LATER = (
    "(?:Pa|Pk|Ap|NiDoc|Dhp|Gy|Ḍ|Ash|Wg|Kt|Kaf|Pr|Gmb|Niṅg|Shum|Woṭ|Gaw|Kal|Kho|Bshk|Tor|Kand|Mai|Sv|Phal|Sh|K|Ḍoḍ|"
    "Kash|S|L|P|WPah|Ku|N|A|MB|OB|B|OOr|Or|OMth|Mth|Bhoj|Bi|Mag|OAw|Aw|Brj|OH|H|OG|G|OM|M|Ko|OSi|Si|Md|Dm|Paš|Par|Savi|"
    "Ḍum|Deog|Marw|Kat|Tir|Chil|Aś|KharI|Khot|Saur)"
)
LATER_WORD = re.compile(
    r"(?:(?<=[\]\.\)—;:] )|(?<=^))(?:\d+[a-z]?\. )?(?:[—(] ?)?(?:→ ?)?(?:Early |late |Old |inscr\. )?"
    + LATER + r"\.[a-zāīūṛḍṭṇśṣ]*\.? (?=[^\s\dA-Z])")
# Texts and dictionaries that he names behind a Sanskrit word
TEXTS = (
    "lex|MBh|ŚBr|SBr|RV|AV|TS|VS|Kāv|Mn|Pāṇ|Suśr|R|BhP|Kauṭ|Car|GṛS|ŚrS|Pañcat|Kathās|Hariv|Yājñ|Kālid|VarBṛS|Hcat|"
    "KātyŚr|Bhpr|TBr|Dhātup|Apte|MW|Pat|Rājat|Hit|Sāh|Up|ĀpŚr|Gobh|Kāś|BHSk"
)


@functools.cache
def letters(text: str) -> str:
    """Turner's and Sheth's transcription in one alphabet, without the accents that only Turner writes.

    A nasal before another consonant is written in both books now with the dot, now with its own letter."""
    text = unicodedata.normalize("NFD", unicodedata.normalize("NFC", text).replace("ś", "\ue000"))
    text = re.sub("[\u0300\u0301\u0306¹²³⁴⁵⁶⁷⁸⁹ˋ]", "", text).replace("\ue000", "ś")
    for theirs, ours in (("r̥", "ṛ"), ("r̩", "ṛ"), ("l̥", "ḷ"), ("l̩", "ḷ")):
        text = text.replace(theirs, ours)
    text = unicodedata.normalize("NFC", text).translate(str.maketrans("ʰŋṃḣ", "hṅṁḥ"))
    for nasal, before in (("ṅ", "kg"), ("ñ", "cj"), ("ṇ", "ṭḍ"), ("n", "td"), ("m", "pb")):
        text = re.sub(f"ṁ(?=[{before}])", nasal, text)
    return text.strip()


@functools.cache
def sounds(prakrit: str) -> str:
    """A Prakrit word without what the two books only spell differently.

    A final ṁ is an m in the files of Sheth, and he has n and nn as well where Turner writes ṇ and ṇṇ."""
    text = letters(re.sub("m$", "ṁ", re.sub("[° -]", "", prakrit).replace("m̐", "ṁ")))
    return text.translate(str.maketrans("ēōïün", "eoiuṇ"))


def glideless(prakrit: str) -> str:
    """Without the y that may stand between vowels, and without the ending of "tīsaṁ"."""
    return re.sub("(?<=[aāiīuūeoṛ])y(?=[aāiīuūeo])", "", prakrit).removesuffix("ṁ")


def stem(verb: str) -> str:
    return re.sub("e$", "a", verb) if len(verb) > 3 else verb


def same(word: str, cited: str, verb: bool) -> bool:
    """Whether Turner's Prakrit word is Sheth's.  Sheth gives verbs as a stem, Turner mostly in the third person."""
    ours, his = sounds(word), sounds(cited)
    if ours.rstrip("ā") == his.rstrip("ā") or glideless(ours) == glideless(his):
        return True
    return verb and re.search("[aāīeou]i$", his) is not None and glideless(stem(his[:-1])) == glideless(stem(ours))


def verbal(cited: str) -> bool:
    """Whether Turner's word is a verb in the third person ("dīsaï"), which is how he cites most verbs."""
    return re.search("[aāīeou]i$", sounds(cited)) is not None


def joined(headword: str, first: str, brackets: str) -> bool:
    """Whether a Sanskrit compound begins like its first word and ends in what Sheth's bracket adds to that.

    Where the two meet, a vowel changes: ēka and °ūna are ēkōna.  Turner writes numerals without Sheth's final n."""
    ends = (re.sub(r"^(?:[aāiīuūṛeēoō]|\W)", "", letters(romanize(part)).strip("° ")) for part in brackets.split(","))
    return headword.startswith(first[:max(1, len(first) // 2)]) and any(
        headword.endswith((end, end.removesuffix("n"))) for end in ends)


def stands(word: str, text: str, others: set[str] = frozenset()) -> bool:
    """Whether a text has the word, in full or shortened: "cēṭa- m., °ṭikā- f." has cēṭikā."""
    words = WORD.findall(text)
    if ("", word) in words:
        return True
    others = others | {other for mark, other in words if not mark}
    return any(mark and word != end and word.endswith(end)
               and any(other.startswith(word.removesuffix(end)) for other in others) for mark, end in words)


def brackets(text: str) -> tuple[str, str]:
    """A text without what stands in square brackets, and that."""
    outside, inside, depth = [], [], 0
    for letter in text:
        if letter == "[":
            depth += 1
            (outside if depth == 1 else inside).append(". " if depth == 1 else letter)
        elif letter == "]" and depth:
            depth -= 1
            (outside if not depth else inside).append(" ")
        else:
            (inside if depth else outside).append(letter)
    return re.sub(" +", " ", "".join(outside)), re.sub(" +", " ", "".join(inside))


class Turner:
    def __init__(self) -> None:
        self.entries: dict[str, dict[str, str]] = {}
        words: dict[str, tuple[str, str, str]] = {}
        dravidian: dict[str, tuple[str, str, str]] = {}
        with (ROOT / "cldf/forms.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["Language_ID"] == "Indo-Aryan" and re.fullmatch(r"\d+[a-z]?(?:-\d+x?)?", row["ID"]):
                    self.entries[row["ID"]] = row
                elif row["Language_ID"] in ("Pk", "Ap") and row["Source"].startswith("CDIAL"):
                    words[row["ID"]] = (row["Language_ID"], row["Original"] or row["Form"], row["Gloss"])
                elif row["Source"].startswith("dedr"):  # "kuyil (kuyilv-, kuyiṉṟ-)": without the stems
                    form = re.sub(r" ?\(.*?\)", "", row["Original"] or row["Form"])
                    dravidian[row["ID"]] = (row["Language_ID"], form, plain(row["Gloss"]))
        # A number that Jambu had by mistake (12642-2) keeps the place of the right one until the tables are built again
        with (ROOT / "data/editorial-changes.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["ID"] in self.entries and row["Into"] and row["Into"] not in self.entries:
                    self.entries[row["Into"]] = self.entries.pop(row["ID"])
        self.cited: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        self.dravidian: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        with (ROOT / "cldf/edges.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["Rank"] == "1" and row["Child_ID"] in words:
                    self.cited[row["Parent_ID"]].add(words[row["Child_ID"]])
                elif row["Child_ID"] in dravidian and re.fullmatch(r"d\d+[A-Z]?", row["Parent_ID"]):
                    self.dravidian[row["Parent_ID"]].add(dravidian[row["Child_ID"]])
        # What the DEDR compares with the words of an entry: "Cf. Pkt. ( DNM ) pulli- tiger."
        self.compared: dict[str, str] = defaultdict(str)
        with (ROOT / "cldf/entry-texts.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["Form_ID"] in self.dravidian:
                    self.compared[row["Form_ID"]] += " " + row["Content"]
        # The same words in the table made from his text, which has them under the entry, not under its sections
        self.own: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
        with (ROOT / "data/cdial/cdial.csv").open(encoding="utf-8", newline="") as handle:
            for language, number, form, gloss, *_ in csv.reader(handle):
                if language in ("Pk", "Ap"):
                    self.own[number].add((language, form, gloss))

        self.sections: dict[str, list[str]] = defaultdict(list)
        for number in self.entries:
            self.sections[number.split("-")[0]].append(number)
        with (ROOT / "cldf/merges.csv").open(encoding="utf-8", newline="") as handle:
            addenda = defaultdict(list)
            for row in csv.DictReader(handle):
                addenda[row["Main_ID"]].append(row["Addendum_ID"])
        self.merged = {number for numbers in addenda.values() for number in numbers}
        pages = "".join(pickle.loads((ROOT / "data/cdial/cdial.pickle").read_bytes()))
        parts = re.split(r"<number>(.*?)</number>", pages)
        printed = {number.strip(): plain(text) for number, text in zip(parts[1::2], parts[2::2])}
        # An entry with the words of the Addenda that belong to it
        self.text = {number: re.sub(r"\s+", " ", " ".join(printed.get(part, "") for part in [number, *addenda[number]]))
                     for number in printed.keys() | addenda.keys()}

    def cites(self, cited: str, number: str) -> bool:
        """Whether Turner has a Prakrit word with its meaning ("Pk. kaccha 'armpit, side'") in this section.

        Jambu gives a few of his words another origin than he does.  Such a word is in none of the sections in
        the compiled tables, and then his own table decides."""
        def found(words: set[tuple[str, str, str]]) -> bool:
            return any(cited == f"{language}. {form}{quoted(gloss)}" for language, form, gloss in words)

        main = number.split("-")[0]
        return found(self.cited[number]) or found(self.own[main]) and not any(
            found(self.cited[section]) for section in self.sections[main])

    def headword(self, number: str) -> str:
        row = self.entries[number]
        return row["Original"] or row["Form"]

    def shown(self, number: str) -> str:
        return self.headword(number) + quoted(self.entries[number]["Gloss"])

    def bare(self, number: str) -> str:
        return letters(self.headword(number)).strip("*-")

    @functools.cached_property
    def references(self) -> dict[str, set[str]]:
        """Word → the headwords that Turner refers it to: "kārita- see karṓti", "pārita- s.v. pārayati"."""
        found = defaultdict(set)
        for text in self.text.values():
            for sentence in re.split(r"(?<=[^\W\d_]{3})\. ", letters(text)):
                for place in re.finditer(r"\b(?:see|s\.v\.) [*†]?([^\W\d_]+)", sentence):
                    for word in re.findall(r"(?<![\w°])([^\W\d_]+)-", sentence[max(0, place.start() - 90):place.start()]):
                        found[word].add(place[1])
        return found

    @functools.cache
    def sanskrit(self, main: str) -> tuple[str, str]:
        """The Sanskrit part of an entry, before the first word of a later language; and its notes."""
        own, notes = brackets(letters(self.text.get(main, "")))
        later = LATER_WORD.search(own)
        return own[:later.start()] if later else own, notes

    def ground(self, equivalent: str, number: str) -> str:
        """Where Turner has the Sanskrit equivalent of a word that is linked to this entry; empty: nowhere."""
        word, main = letters(equivalent).strip("°"), number.split("-")[0]
        spellings = {word, word.removesuffix("ḥ")}
        if self.bare(number) in spellings:
            return "headword"
        heads = {self.bare(section) for section in self.sections[main]}
        own, notes = self.sanskrit(main)
        known = heads | {text for part in (own, notes) for mark, text in WORD.findall(part) if not mark}
        if any(spelling in heads or stands(spelling, own, known) for spelling in spellings):
            return "printed"
        if any(stands(spelling, notes, known) for spelling in spellings):
            return "note"
        whole = letters(self.text.get(main, ""))
        for spelling in map(re.escape, spellings):
            # as the source of a later word, "khui- < kṣuti-", or with the text that has it, "kṣuti- f. Vop."
            if re.search(rf"(?<![\w°*]){spelling}- (?:[mfn]+\.)*(?<=.) ?(?:{TEXTS})\b", whole) or (
                    re.search(rf"(?:<|=|~|Sk\.|from|cf\.|replacing|Addenda:|also) ?[*†]*{spelling}(?!\w)", whole)
                    and not re.search(rf"{LATER}\. {spelling}(?!\w)", whole)):
                return "printed"
        # or shortened behind such a word, "kṛta- 'done' RV., °aka- 'made' MBh."
        for group in re.finditer(rf"(?<![\w°*])[^\W\d_]+- (?:[mfn]+\.)* ?(?:'[^']*' )?(?:{TEXTS})\b[^°;:]*, °[^\W\d_]+-", whole):
            if any(stands(spelling, group[0]) for spelling in spellings):
                return "printed"
        if any(heads & self.references[spelling] for spelling in stems(word) if spelling in self.references):
            return "reference"
        return ""


def stems(word: str) -> list[str]:
    """Spellings of a Sanskrit stem: Sheth has mahat, bhāvitavat and dhanuṣ, Turner mahánt, -vant and dhánuḥ."""
    found = [word, word.removesuffix("ḥ")]
    if word.endswith("at"):
        found.append(word[:-1] + "nt")
    if word.endswith(("r", "s")):
        found.append(word[:-1] + "ḥ")
    return found


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def quoted(gloss: str) -> str:
    return f" '{plain(gloss)}'" if gloss else ""


def wrong_dravidian(line: dict[str, str], verb: bool | None, equivalent: str, turner: Turner) -> Iterator[str]:
    """What a line says of the DEDR and is not so there."""
    number, basis = line["Etymon"].rstrip("?"), line["Basis"]
    if number not in turner.dravidian:
        yield f"{number} is no entry of the DEDR"
        return
    match = DRAVIDIAN.fullmatch(line["Headword"])
    if not any((language, form) == (match["language"], match["form"]) and match["gloss"] in gloss
               for language, form, gloss in turner.dravidian[number]):
        yield f"{line['Headword']} is not in {number}"

    def named(abbreviation: str) -> list[str]:
        text = turner.compared[number].partition(abbreviation)[2]
        return re.findall(r"[^\W\d_][^\s,;=]*(?=-(?:[\s,;.]|$))|[^\W\d_]\S*[aeē]ï", text)

    there = [word for word in named("Pkt.") if same(line["Word"], re.sub("[()]", "", word), verb is not False)]
    form = ""
    if line["Cited"]:
        match = COMPARED.fullmatch(line["Cited"])
        form = match["form"]
        if form not in named("Pkt.") or (match["gloss"] or "") not in turner.compared[number].partition("Pkt.")[2]:
            yield f"{line['Cited']} is not compared in {number}"
    if basis != ("word" if form in there else "form" if form else "reading") or there and form not in there:
        yield f"{line['Word']} in {number}: {there or 'not compared'}, but the line rests on {basis}"
    if line["Equivalent_Etymon"] not in ("", "-"):
        if (line["Equivalent_Etymon"], line["Equivalent_Headword"], line["Equivalent_Basis"]) != (
                line["Etymon"], line["Headword"], "printed") or not any(
                same(equivalent, letters(word), False) for word in named("Skt.")):
            yield f"Sanskrit {equivalent} is not compared in {number}"


def wrong(line: dict[str, str], verb: bool | None, equivalent: str, turner: Turner) -> Iterator[str]:
    """What one line of a table says of Turner's dictionary, or of the DEDR, and is not so there.

    ``verb`` is None where Sheth's article does not say whether its word is one."""
    if line["Etymon"].startswith("d"):
        yield from wrong_dravidian(line, verb, equivalent, turner)
        return
    for number, text in ((line["Etymon"], line["Headword"]), (line["Equivalent_Etymon"], line["Equivalent_Headword"])):
        entry = number.rstrip("?")
        if entry in ("", "-"):
            continue
        if entry not in turner.entries or entry in turner.merged:
            yield f"{entry} is no entry"
            return
        if turner.shown(entry) != text:
            yield f"{entry} is {turner.shown(entry)}, not {text}"

    etymon, basis = line["Etymon"].rstrip("?"), line["Basis"]
    main = etymon.split("-")[0]
    if line["Cited"]:
        match = CITED.fullmatch(line["Cited"])
        place = match["place"] or etymon
        if place in ("note", "text"):
            text = letters(turner.text[main])
            part, form = brackets(text)[1] if place == "note" else text, letters(match["form"])
            there = form in part or stands(form, part)
        else:
            there = turner.cites(match["word"], place)
            if leads_to := turner.entries[etymon]["Redirect"]:  # Jambu has joined the entry with another one
                there = there or turner.cites(match["word"], leads_to)
        if not there:
            yield f"{match['word']} is not in {place} of {etymon}"
    if basis in ("word", "headword+word", "reference+word"):
        if not line["Cited"] or not same(line["Word"], match["form"], verb is not False):
            yield f"{line['Word']} is not {line['Cited'] or 'cited'}"
        elif verb and not verbal(match["form"]):
            yield f"{line['Word']} is a verb, and {match['word']} is none"
    elif etymon != "-":  # the note says that Turner does not cite the word, or only another form of it
        for section in turner.sections[main]:
            for language, form, _ in turner.cited[section]:
                if same(line["Word"], form, verb is not False) and (not verb or verbal(form)):
                    yield f"{section} cites {language}. {form}, but the line rests on {basis}"
    if basis == "compound" and not joined(turner.bare(etymon), equivalent, line["Equivalent"]):
        yield f"{turner.bare(etymon)} is not {equivalent} with {line['Equivalent']}"
    if basis in ("headword", "headword+word") and turner.bare(etymon) not in (equivalent, equivalent.rstrip("ḥ")):
        yield f"{equivalent} is not the headword of {etymon}"

    if basis == "equivalent" and line["Equivalent_Etymon"].split("-")[0] != main:
        yield f"the link rests on the equivalent, which stands under {line['Equivalent_Etymon'] or 'no entry'}"

    if line["Equivalent_Basis"]:
        ground = turner.ground(equivalent, line["Equivalent_Etymon"])
        if line["Equivalent_Basis"] != ground and (ground or line["Equivalent_Basis"] not in ("variant", "form")):
            yield f"{equivalent} in {line['Equivalent_Etymon']}: {ground or 'not printed'}, not {line['Equivalent_Basis']}"
