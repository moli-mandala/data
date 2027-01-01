"""The words of one printed entry: which blocks belong together, what their brackets say, and the English of their senses."""

from __future__ import annotations

import csv
import functools
import re
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

import english
import labels
from headwords import letters
from odia import fold_printed, printed
from origins import Sorted, sort_brackets
from parse import Block, Entry, Reference, Sense, source_words, split_top

if TYPE_CHECKING:
    from book import Article

OWN = {"sanskrit": "Sanskrit", "foreign": "foreign"}
Text = tuple[str, str, list[tuple[Reference, str]]]                # sense number, English, references with their romanisation
NUMBERED = re.compile(r"([^\W\da-z]\w[\w\u0300-\u036f̄]*(?: [\w\u0300-\u036f]+){0,2})\.? \(?(\d+(?:\+\d+)*)[\d.,]*(?:(?: |and)+\d+)*\)?")        # a headword and one of its senses
GENERIC = re.compile(r"(?:an?|the) (?:(?:kind|species|sort|variety) of )?(?:[a-z]+ )?(?:tree|plant|bird|fish|flower|creeper|shrub|herb|fruit|insect|grass|animal|snake)s?(?: and (?:its )?(?:flower|fruit|tree)s?)?", re.I)
WORD_CLASSES = {"noun", "adj", "verb", "adv", "indecl", "pron", "num", "interj", "prefix", "suffix"}
PLACE_FIRST = re.compile(r"\s*\(([^()]+)\)\s*(?:(" + "|".join(sorted(map(re.escape, labels.CLASSES), key=len, reverse=True)) + r")\s*(?=[.—–-]))?[\s.—–-]*")
WEAK = set("the and for with from which that this these those who whose one any some being made used kind sort name called person thing things state act having very not into other "
           "same man woman part his her its their made also etc apte haines particular relating certain".split())
ONLY = re.compile(r"[\W\d]*(?:etc|&c|[A-Za-z])?[\W\d]*")             # nothing left but numbers, marks and a stray letter


@dataclass(slots=True, eq=False)
class Word:
    """One word of an article: its blocks share an origin."""

    nth: int                                                       # 0 for the first
    blocks: list[Block]
    origin: str = ""
    found: Sorted = field(default_factory=Sorted)                  # what the brackets say
    texts: list[Text] = field(default_factory=list)
    classed: list[set[str]] = field(default_factory=list)          # the word classes of each of the texts, and "odia" for a meaning that Odia gave a Sanskrit word
    article: "Article | None" = None
    gloss: str = ""
    seen: list["Word"] = field(default_factory=list)               # words that the meaning was taken from
    missing: list[str] = field(default_factory=list)               # references that lead nowhere
    edited: str = ""                                               # why the meaning is not the book's (editorial.csv)
    form_of: list[tuple[str, "Word | str"]] = field(default_factory=list)       # "f. of" and the word that this one is a form of, or its printed name

    @property
    def classes(self) -> list[str]:
        return list(dict.fromkeys(c for b in self.blocks for c in b.classes))


def etyma(found: Sorted) -> set[tuple[str, bool]]:
    """The source words; English *auger* is not Arabic *agar*, although Odia writes both ଅଗର୍."""
    return {(w.form, w.language == "English") for c in found.claims if c.relation == "from" for w in c.words}


def merged(one: Sorted, other: Sorted) -> Sorted:
    out = Sorted()
    for name in Sorted.__slots__:
        items = getattr(one, name) + [x for x in getattr(other, name) if x not in getattr(one, name)]
        setattr(out, name, items)
    return out


def brackets_of(block: Block, origin: str) -> Sorted:
    texts = block.brackets + [b for s in block.senses for b in s.brackets]
    return sort_brackets(texts, OWN.get(origin, "Odia"))


def found_in(blocks: list[Block], origin: str) -> Sorted:
    return functools.reduce(merged, (brackets_of(block, origin) for block in blocks), Sorted())


def english_of(block: Block) -> bool:
    return any(s.see or re.search("[A-Za-z]", s.english) for s in block.senses)


def content(text: str) -> set[str]:
    """The telling words of a meaning, cut to six letters."""
    return {w.lower()[:6] for w in re.findall(r"[A-Za-z]{4,}", text)} - {w[:6] for w in WEAK}


@functools.cache
def set_apart() -> dict[tuple[str, int], list[set[int]]]:
    """Senses of an entry that belong to another word without the book saying so (apart.csv), counted from 1."""
    out: dict[tuple[str, int], list[set[int]]] = defaultdict(list)
    with (Path(__file__).parent / "apart.csv").open(encoding="utf-8") as lines:
        for row in csv.DictReader(lines):
            out[row["entry"], int(row["word"]) - 1].append({int(n) for n in row["senses"].split("+")})
    return out


def by_place(block: Block) -> list[Block]:
    """Senses of a regional block that name their own places, ``(ଗଞ୍ଜାମ)—ତଳି``, are blocks of their own."""
    out: list[Block] = []
    for sense in block.senses if block.origins[:1] == ["regional"] and not block.brackets else ():
        place = PLACE_FIRST.match(sense.odia)
        if place and sort_brackets([place.group(1)], "Odia").places:
            found, odia = source_words(sense.odia[place.end():])
            own = replace(sense, odia=odia, brackets=[*sense.brackets, *found])
            out.append(replace(block, classes=[*labels.CLASSES.get(place.group(2), block.classes)], brackets=[place.group(1)], senses=[own], notes=[], quotes=[]))
        elif out:
            out[-1].senses.append(sense)
        else:
            out.append(replace(block, senses=[sense], notes=[], quotes=[]))
    if not out:
        return [block]
    out[0].notes, out[0].quotes = block.notes, block.quotes
    return out


def said_in(block: Block) -> set[str]:
    return content(" ".join(s.english for s in block.senses))


def places_apart(word: Word) -> list[list[Block]]:
    """A dialect word of one place and one of another are two words, unless they share something of their meaning."""
    if word.origin not in ("regional", "rustic"):
        return []
    groups: list[tuple[set, list[Block]]] = []
    for block in word.blocks:
        places = set(brackets_of(block, word.origin).places)
        group = groups[-1] if groups else None
        if places and groups:
            group = next((g for g in groups if g[0] == places or not g[0]), None) or next((g for g in groups if any(said_in(block) & said_in(b) for b in g[1])), None)
        if group is None:
            groups.append((places, [block]))
        else:
            group[1].append(block)
            group[0].update(places)
    word.blocks = groups[0][1]
    return [blocks for _, blocks in groups[1:]]


def meant(pairs: list[tuple[Block, Sense, set[str]]]) -> set[str]:
    return content(" ".join(sense.english for _, sense, _ in pairs))


def senses_apart(word: Word, by_hand: list[set[int]]) -> list[Word]:
    """A sense that names an etymon of its own is a word of its own: ``1. Colt [ସଂ. ବତ୍ସତର]. 2. Infantile diarrhea [ସଂ. ବତ୍ସ+ଅତିସାର]``.

    The senses after it belong to the main word, unless they repeat its number, refer to its etymon, or share their meaning with it alone.
    """
    own = OWN.get(word.origin, "Odia")
    pairs = [(block, sense, etyma(sort_brackets(sense.brackets, own))) for block in word.blocks for sense in block.senses]
    whole = {id(block): sort_brackets(block.brackets, own) for block in word.blocks}
    named = set().union(*(etyma(found) for found in whole.values()))
    main, groups, last = [], [(set(), [pairs[n - 1] for n in sorted(wanted)]) for wanted in by_hand], None
    taken = {id(pair[1]) for _, members in groups for pair in members}
    if word.origin == "sanskrit" or len(pairs) < 2:
        return []
    named = named or next((etymon for _, sense, etymon in pairs if sense.see or re.search("[A-Za-z]", sense.english)), set())
    for n, pair in enumerate(pairs):
        block, sense, etymon = pair
        if id(sense) in taken:
            continue
        says = bool(sense.see or re.search("[A-Za-z]", sense.english)) or n + 1 < len(pairs) and sense.number and sense.number == pairs[n + 1][1].number
        if etymon:
            last = None
            if says and not etymon & named:
                last = next((g for g in groups if g[0] & etymon), None)
                if last is None:
                    groups.append(last := (set(), []))
                last[0].update(etymon)
        elif not (last is not None and sense.number and sense.number == pairs[n - 1][1].number):
            telling = content(sense.english)
            last = next((g for g in groups if any((r.form, False) in g[0] for r in sense.see)), None)
            if last is None and not telling & meant(main):
                last = next((g for g in reversed(groups) if telling & meant(g[1])), None)
        (last[1] if last is not None else main).append(pair)
    if not any(sense.see or re.search("[A-Za-z]", sense.english) for _, sense, _ in main):
        if not groups:
            return []
        main = sorted(main + groups.pop(0)[1], key=lambda pair: next(n for n, p in enumerate(pairs) if p is pair))
    if not groups:
        return []
    out = []
    for _, members in [([], main), *groups]:
        found, blocks, classes, mark, origin = Sorted(), [], [], word.origin, ""
        for block in word.blocks:
            classes = block.classes or classes                     # a block without a word class goes on with the one before
            mark = block.origins[0] if block.origins else mark
            senses = [sense for b, sense, _ in members if b is block]
            origin = origin or (mark if senses else "")
            if senses or members is main:
                blocks.append(replace(block, classes=block.classes if members is main else classes, senses=senses))
                top = whole[id(block)]
                found = merged(found, top if members is main else Sorted(places=top.places, remarks=top.remarks, tags=top.tags))
                found = merged(found, sort_brackets([b for s in senses for b in s.brackets], own))
                if members is not main:
                    blocks[-1].brackets, blocks[-1].notes, blocks[-1].quotes = [], [], []
        out.append(Word(0, blocks, origin, found))
    word.blocks, word.found = out[0].blocks, out[0].found
    return out[1:]


def words_of(entry: Entry, key: str = "") -> list[Word]:
    """A block starts another word if its origin mark or its named etymon differs from the word before.

    A native block after a Sanskrit or foreign one without an etymon of its own only adds a meaning that Odia gave the word.
    """
    out: list[Word] = []
    blocks = [part for block in entry.blocks for part in by_place(block)]
    said = [bool(b.quotes) or any(s.odia or re.search("[A-Za-z]", s.english) or s.see for s in b.senses) for b in blocks]
    if any(english_of(b) for b in blocks):                         # "ସଂ. ନାମ—" lists the Sanskrit names of a plant
        said = [s and not (b.origins[:1] == ["sanskrit"] and set(b.classes) <= {"proper-noun"} and not b.brackets and not b.quotes and not english_of(b))
                for b, s in zip(blocks, said)]
    if any(said):                                                  # labels without a definition count for the block after them, if that has none
        blocks = [b for n, b in enumerate(blocks) if said[n] or n + 1 < len(blocks) and (not blocks[n + 1].origins or "foreign" in b.origins and b.brackets)]
    for block in blocks:
        origin = block.origins[0] if block.origins else ""
        found = brackets_of(block, origin or (out[-1].origin if out else ""))
        if out:
            last = out[-1]
            apart = bool(etyma(found) and etyma(last.found) and not etyma(found) & etyma(last.found) and last.origin != "sanskrit")
            if origin and origin != last.origin:
                apart = origin != "native" or bool(etyma(found)) or last.origin in ("regional", "rustic")
            if not apart:
                last.blocks.append(block)
                last.found = merged(last.found, found)
                last.origin = last.origin or origin
                continue
        out.append(Word(len(out), [block], origin, found))
    out = out or [Word(0, [])]
    for word in list(out):                                         # further words take the numbers after those of the marks
        if groups := places_apart(word):
            word.found = found_in(word.blocks, word.origin)
            out += [Word(n, group, word.origin, found_in(group, word.origin)) for n, group in enumerate(groups, len(out))]
    for word in list(out):
        for further in senses_apart(word, set_apart().get((key, word.nth), [])):
            further.nth = len(out)
            out.append(further)
    for word in out:
        word.texts = [read(s) for b in word.blocks for s in b.senses]
        held: set[str] = set()
        for block in word.blocks:                                  # a block without a word class goes on with the one before
            held = {"adv" if c == "indecl" else c for c in block.classes if c in WORD_CLASSES} or held - {"odia"}
            held |= {"odia"} if word.origin == "sanskrit" and block.origins[:1] == ["native"] else set()
            word.classed += [held] * len(block.senses)
    return out


def whole(sense: Sense) -> Sense:
    """``ଦୈବ— ଦୁର୍ବିପାକ (ଦେଖ) Daiba durbipāka (See)``: take the name of a reference together that a dash or semicolon cuts."""
    shown = english.SEE.search(sense.english)
    if len(sense.see) != 1 or not sense.odia or not shown:
        return sense
    name = letters(fold_printed(re.split("[;.]", sense.english[:shown.start()].rstrip(" .,;0123456789"))[-1]))
    last = re.split("[;,।()—–]", sense.odia)[-1].strip()
    for first in filter(None, dict.fromkeys((last, last.rpartition(" ")[2]))):
        form = f"{first} {sense.see[0].form}"
        if name and name == letters(printed(form)):
            return replace(sense, odia=sense.odia[:-len(first)].rstrip(" ;,।—–"), see=[replace(sense.see[0], form=form)])
    return sense


def read(sense: Sense) -> Text:
    """The English of a sense without its references, and the references with their romanisation and sense number."""
    if not sense.english:
        return sense.number, "", [(r, "") for r in sense.see]
    sense = whole(sense)
    see = sense.see
    text, names = english.without_references(english.mend(sense.english), see)
    if see:                                                        # "ଅଠାଇଶ (ଦେଖ)—Aṭhāiṡa", without "(See)"; "Muṭha (ṭhā, ṭhi) (See)"
        spoken = {letters(printed(ref.form)) for ref in see}
        parts = re.split(r"\s*[;,]\s*", text.rstrip(" .;,"))
        if any(letters(fold_printed(part)) in spoken for part in parts):
            text = "; ".join(part for part in parts if letters(fold_printed(part)) not in spoken)
    if (alone := NUMBERED.fullmatch(text)) and (not text.isascii() or alone.group(1) == "Dhuta"):                         # "Hāṛabhaṅgā 2"
        return sense.number, "", [(Reference(see[0].form if see else "", alone.group(2)), alone.group(1))]
    only = bool(ONLY.fullmatch(english.SOURCES.sub("", text)))      # "Keraḻa (See) (M.W.)"
    if not see and names and only:                                 # "ଆଟୁଘର—Aṭu ghara (See)"
        see = [Reference(form) for form in split_top(re.sub(r"\([^()]*\)?|ଇତ୍ୟାଦି.*| ଓ .*", "", sense.odia), ";,।")[:1]] or [Reference("")]
    refs = []
    for i, ref in enumerate(see):
        name, number = names[i] if len(names) == len(see) else names[0] if len(names) == 1 else ("", "")
        refs.append((Reference(ref.form, ref.sense or number), name))
    if refs and refs[0][1] and GENERIC.fullmatch(text):            # "A tree; Sunāri (See)"
        text = f"{text}, {refs[0][1]}"
    return sense.number, "" if refs and only else text, refs
