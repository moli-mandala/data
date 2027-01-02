"""Turn DSAL's text of Molesworth's Marathi dictionary (2nd ed., 1857) into Jambu rows.

    uv run python data/other/forms/raw_data/molesworth_marathi_1857/import_molesworth.py [PAGES]

``PAGES`` is the folder with the 920 saved pages. Without it the same text is read back from ``audit.jsonl.gz``, which
holds every article as DSAL gives it. The compiled ``cldf/forms.csv`` and ``cldf/edges.csv`` must be real files, not LFS
pointers, because the links to CDIAL are looked up there.

Written: the source CSV, the entry texts, the etymology sidecar, and the audit with one record for each article.

What was decided by reading stands in the tables beside this file, and README.md describes their columns:

* the printed text: ``letters.csv``, ``spelling.csv``, ``corrections.csv``, ``heads.csv``;
* the words that are explained inside another word's article: ``inner.csv``;
* the pronunciation: ``sounds.csv``, ``joints.csv``;
* the meanings and references: ``glosses.csv``, ``references.csv``;
* the links: ``links.csv`` to CDIAL, ``bases.csv`` to the Marathi words that a word is made from.

They name an article by DSAL's page and its number there. A rule never overrides a table, and the run stops when a table
names a word or a text that is not in its article.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[4]
sys.path[:0] = [folder for folder in (str(HERE), str(REPOSITORY)) if folder not in sys.path]

import origin as O  # noqa: E402
import parse as P  # noqa: E402
from extract import read_pages  # noqa: E402
from link import Cdial, Match, from_nagari, shares, spelling  # noqa: E402
from meaning import Names, Reference, _words, gloss, reference  # noqa: E402
from romanise import hiatus, romanise, romanise_learned, units  # noqa: E402

STEM = "20261231-molesworth-marathi"
KEY = "molesworth1857"
LANGUAGE = "M"
SOURCE_CSV = REPOSITORY / f"data/other/forms/{STEM}.csv"
TEXTS_CSV = REPOSITORY / f"data/other/entry_texts/{STEM}.csv"
LINKS_CSV = REPOSITORY / f"data/other/forms/etymologies/{STEM}.csv"
AUDIT = HERE / "audit.jsonl.gz"

POS = {"noun", "verb", "adj", "adv", "pron", "postp", "conj", "interj", "indecl", "participle", "num"}


def table(name: str) -> dict[tuple[int, ...], list[dict]]:
    """The rows of a table by page and entry; the entry ``26+1`` is the first word inside entry 26 (``inner.csv``)."""
    out = defaultdict(list)
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            out[int(row["Page"]), *map(int, row["Entry"].split("+"))].append(row)
    return out


@dataclass
class Row:
    """One headword or spelling of an article."""

    key: str
    native: str
    form: str
    tags: list[str]
    label: str
    variant_of: str = ""
    parameter: str = ""                                             # the CDIAL entry it is inherited from
    donor: str = ""                                                 # the CDIAL entry it is borrowed from
    etyma: list[tuple[str, str]] = field(default_factory=list)      # (parent, kind) when the forms table cannot hold the link
    parents: list[str] = field(default_factory=list)
    gloss: str = ""
    etymology: str = ""
    link: dict = field(default_factory=dict)

    @property
    def placed(self) -> bool:
        return bool(self.parameter or self.donor or self.etyma)

    def attach(self, etyma: list[tuple[str, str]], rule: str) -> None:
        """Hang the word on its CDIAL entries, each link where the build reads it.

        The forms table has a column for the one entry that a word is inherited from (``9135``, or a numbered headword of
        it, ``12642-2``) and one for the entry or numbered headword that it is borrowed from. Everything else goes in the
        etymology sidecar: several entries, an extended stem (``100-2x``), a modern word (``f_…``).
        """
        (parent, kind), *more = etyma
        if not more and kind != "borrowed" and re.fullmatch(r"\d+[a-z]?(?:-\d+)?", parent):
            self.parameter = parent
        elif not more and kind == "borrowed" and re.fullmatch(r"\d+(?:[a-z]|-\d+)?", parent):
            self.donor = parent
        else:
            self.etyma = etyma
        self.link |= {"parent": parent, "kind": kind, "rule": rule} | ({"also": [p for p, _ in more]} if more else {})
        if kind == "borrowed" and "loanword" not in self.tags:
            self.tags.insert(sum(t in GRAMMAR_TAGS for t in self.tags), "loanword")


@dataclass
class Record:
    """One article with everything that is decided about it."""

    article: P.Article
    words: list[str]                  # the headwords as DSAL lists them
    printed: str                      # the rest of the article as DSAL gives it, in the notation of ``parse.flat``
    previous: str                     # the headword before it, for ``॰``
    rows: list[Row] = field(default_factory=list)
    origins: list[O.Origin] = field(default_factory=list)
    reference: object = None
    gloss: str = ""
    own_gloss: dict[int, str] = field(default_factory=dict)     # a meaning written for one headword alone
    block: str = ""
    learned: str = ""                 # "S", "(S)" or ""
    foreign: bool = False
    host: Record | None = None        # for a word of ``inner.csv``: the article in which it stands,
    inside: int = 0                   # its number there,
    kind: str = ""                    # "form", "word" or "apart",
    given: str = ""                   # the meaning written for it,
    alike: bool = False               # and whether it is Sanskrit like its article, though it begins otherwise
    whole: str = ""                   # for the article: its text with the words inside it

    @property
    def place(self) -> tuple[int, ...]:
        return (self.article.page, self.article.number) + ((self.inside,) if self.inside else ())

    @property
    def key(self) -> str:
        return f"{KEY}:p{self.article.page}:e{self.article.number}" + (f":word:{self.inside}" if self.inside else "")


# ------------------------------------------------------------------------------------------ headwords


SOUNDS = r"(?:कण|कन|कर|दिशी|दिशीं|दिन|दिनी|दिनीं)"


def expand_hyphens(word: str) -> list[str]:
    """``खट-कन-कर`` → खटकन, खटकर; ``डबेंत राहणें-येणें`` → डबेंत राहणें, डबेंत येणें."""
    word = re.sub(r"\s*-\s+", "" if " " not in word.split("-")[0] else " ", word).strip("- ")
    first, *others = [p.strip() for p in word.split("-")]
    if not others:
        return [first]
    if all(re.fullmatch(SOUNDS, o) for o in others):
        m = re.fullmatch(rf"(.+?) ?({SOUNDS})", first)
        if m and len(P.aksharas(m.group(1))) >= 2:
            first, others = m.group(1), [m.group(2), *others]
        return [first + o for o in others]
    if " " in first:                                      # a phrase: the last word changes
        lead = first.rsplit(" ", 1)[0]
        return [first] + [f"{lead} {o}" for o in others]
    if all(o.endswith("णें") for o in others):            # खुसून-पडणें-बसणें
        return [f"{first} {o}" for o in others]
    return [f"{first} {others[0]}"] + [f"{first} {o}" for o in others[1:]]


def headwords(record: Record, previous: str, fixed: list[dict]) -> None:
    """Complete the heads: abbreviated ones, hyphenated ones, and those listed in ``heads.csv``."""
    art = record.article
    if fixed:
        wanted = fixed[0]["Heads"].split("|")
        tags = next((h.tags for h in art.heads if h.tags), [])
        marks = next((h.marks for h in art.heads if h.marks), [])
        old = {h.native: h for h in art.heads}
        art.heads = []
        for i, want in enumerate(wanted):                                                        # «कोल्हांटी|कोल्हांटीण [noun f C]»
            word, own = re.fullmatch(r"(.+?)(?: \[([A-Za-z ]+)\])?", want).groups()
            grammar = [t for t in own.split() if t not in O.DIALECTS] if own else list(tags)
            regions = [t for t in own.split() if t in O.DIALECTS] if own else []
            head = P.Head(word, "" if i == 0 else "or", grammar, marks + regions)
            art.heads.append(not own and old.get(word) or head)
        return
    out: list[P.Head] = []
    for head in art.heads:
        if "॰" in head.native:
            head.printed, head.native = head.native, re.sub(r"\S+॰", previous.split(" ")[0], head.native)
        names = expand_hyphens(head.native) if "-" in head.native else [head.native]
        for i, name in enumerate(names):
            if name == head.native:
                out.append(head)
            else:
                out.append(P.Head(name, head.label if i == 0 else "or", list(head.tags), list(head.marks), head.printed or head.native))
    seen, unique = set(), []
    for head in out:
        if head.native and (head.native, tuple(head.tags)) not in seen:
            seen.add((head.native, tuple(head.tags)))
            unique.append(head)
    art.heads = unique


def seams(native: str, parents: list[str]) -> set[int]:
    """Where the second member of a compound starts, counted in syllables, when the bracket names the members.

    Nothing is returned where the members have run together (``भूत & अटन``: भुताटणें).
    """
    if len(parents) != 2 or " " in native:
        return set()
    whole = P.aksharas(native)
    for second in (parents[1], parents[0]):                          # गोरगरीब "(गरीब & गोर)"
        tail = P.aksharas(second)
        if len(tail) > 1 and 1 < len(whole) - len(tail) and whole[-len(tail):] == tail:
            return {len(whole) - len(tail)}
        if second == "पाणी" and whole[-2:] == ["व", "णी"] and len(whole) > 3:
            return {len(whole) - 2}
    first, second = (P.aksharas(w) for w in parents)
    if not first or not second or second[0][0] in "अआइईउऊएऐओऔ":
        return set()
    if parents[0].endswith("णें"):
        first = first[:-1]
        if whole[len(first):len(first) + 1] == ["त"] and len(whole) > len(first) + 2 and P.alike(whole[len(first) + 1], second[0]):
            first.append("त")                                         # गमतरमत "(गमणें & रमणें)"
    size = len(first)
    if not 1 < size < len(whole) - 1 or "\u094d" in whole[size]:
        return set()
    bare = [[re.sub(r"[ािीुूेो]ं?$", "", s) for s in part[:size]] for part in (whole, first)]
    return {size} if bare[0] == bare[1] and (size > 2 or P.alike(whole[size], second[0])) else set()


def shown(native: str, parents: list[str]) -> bool:
    """Whether each of the words that a headword is said to come from can be seen in it."""
    if len(parents) == 1:
        return P.alike(native, parents[0])
    whole = P._bones(native)
    stems = [re.sub(r"^[\u0904-\u0914]", "", P._bones(re.sub(r"णें$", "", p))) for p in parents]
    return all(stem and stem in whole for stem in stems) and P.alike(native, parents[0])


def share_out(heads: list[str], parents: list[str]) -> list[list[str]]:
    """The words that each headword of an article is made of: «टाळकुट्या», «टाळघाशा» "(«टाळ, कुटणें, घासणें»)". The first word belongs
    to all of them, and any other to those in which it is seen best."""
    def seen(parent: str, head: str) -> float:
        stem = re.sub(r"णें$", "", parent)
        wanted, letters = re.sub(r"^[\u0904-\u0914](?=.)", "", P._bones(stem)), P._bones(head)
        if stem[0] == "य" or not wanted:                             # य is no part of the bones
            wanted, letters = re.sub(r"[^\u0915-\u0939]", "", stem) or stem, head
        found = 0
        for letter in letters:
            found += found < len(wanted) and letter == wanted[found]
        return found / len(wanted)

    best = {p: max(seen(p, h) for h in heads) for p in parents}
    return [[p for p in parents if p == parents[0] or seen(p, h) > best[p] - 0.25] for h in heads]


def grown(word: str, base: str) -> bool:
    """Whether a word is a longer word with its base before our eyes: पोलादी, पोलाद; खेळ, खा is not."""
    stem = re.sub(rf"(?:णें|[{P.SIGNS}्]+)$", "", base)
    return word != base and len(P.aksharas(stem)) > 1 and word.startswith(stem)


def formed(word: str, base: str) -> bool:
    """``grown``, but not the verb beside its own noun: खिपतणी, खिपतणें."""
    return grown(word, base) and not (word.endswith("णें") and base.endswith("णी"))


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


# ----------------------------------------------------------------------------------------- the reading


def slips() -> list[tuple[re.Pattern, str]]:
    """The letters that DSAL mistyped in the same way wherever a word has them."""
    with (HERE / "letters.csv").open(encoding="utf-8", newline="") as handle:
        return [(re.compile(row["Typed"]), row["Printed"]) for row in csv.DictReader(handle)]


def compounds() -> dict[str, set[int]]:
    """``joints.csv``: compounds whose members no article names (फुकट|खोर), with the syllables at which a member starts."""
    out = {}
    with (HERE / "joints.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            parts = [len(P.aksharas(part)) for part in row["Parts"].split("|")]
            out[row["Parts"].replace("|", "")] = {sum(parts[:i]) for i in range(1, len(parts))}
    return out


SLIPS = slips()


@lru_cache(maxsize=None)
def _respelled(word: str) -> str:
    for typed, printed in SLIPS:
        word = typed.sub(printed, word)
    return word


def respell(text: str) -> str:
    """Every Devanagari word of a text with the slips of ``letters.csv`` undone."""
    return re.sub(r"[\u0900-\u097f]+", lambda m: _respelled(m.group(0)), text)


def printed_words(page: int, number: int, words: list[str], spelling) -> list[str]:
    """The headwords of an entry as the book has them: ``spelling.csv`` and ``letters.csv`` applied to DSAL's list."""
    words = [P.native(w) for w in words]
    for row in spelling.get((page, number), []):
        typed = re.compile(rf"(?<![\u0900-\u097f]){re.escape(row['Typed'])}(?![\u0900-\u097f])")
        if not any(typed.search(w) for w in words):
            raise SystemExit(f"spelling.csv: {row['Typed']} is no headword of p{page}:e{number}")
        words = [typed.sub(row["Printed"], w) for w in words]
    return [respell(w) for w in words]


def article_texts(entries, corrections) -> dict[tuple[int, int], str]:
    """The text after the headwords of every entry, each with its own end.

    The book turns the last words of an article over into the line above or below it. DSAL sometimes typed them into
    the article that has this line; ``corrections.csv`` names the piece and the entry where it stands.
    """
    texts = {(page, number): P.flat(markup) for page, number, _, markup in entries}
    for (page, number), rows in corrections.items():
        for row in rows:
            if row["Field"] != "end":
                continue
            piece, there = row["Old"].removeprefix(", "), (page, int(row["New"]))
            if texts[there].count(piece) != 1:
                raise SystemExit(f"corrections.csv: {piece!r} is not once in p{page}:e{row['New']}")
            before, after = texts[there].split(piece)
            broken = bool(re.search(r"\w$", before)) and bool(re.match(r" \w", after))         # "sick|ing on the two ends.| ness"
            texts[there] = (before + after.lstrip()) if broken else f"{before.rstrip()} {after.lstrip()}".strip()
            own = texts[page, number].rstrip()
            if row["Old"].startswith(", "):
                texts[page, number] = own.rstrip(".") + ", " + piece
            else:
                texts[page, number] = own[:-1] + piece if own.endswith("-") else f"{own} {piece}"
    return texts


def build_records(entries) -> tuple[list[Record], dict[str, str]]:
    """The articles, each with everything that its own text says, and what became of the entries that are none."""
    corrections, heads_table, spelling = table("corrections.csv"), table("heads.csv"), table("spelling.csv")
    texts = article_texts(entries, corrections)
    breaks = P.Breaks(texts.values())
    records: list[Record] = []
    apart: dict[str, str] = {}
    previous = ""
    for page, number, words, _ in entries:
        text, words = texts[page, number], printed_words(page, number, words, spelling)
        fixes = corrections.get((page, number), [])
        fate = next((f for f in fixes if f["Field"] in ("join", "drop")), None)
        if fate:
            apart[f"{KEY}:p{page}:e{number}"] = f"{fate['Field']}: {fate['Evidence']}"
            if fate["Field"] == "join":                    # a line of the article before it, filed as a new headword
                before = records[-1]
                records[-1] = _record(before.article.page, before.article.number, before.words,
                                      f"{before.printed} {text}", corrections, heads_table, before.previous, breaks)
            continue
        record = _record(page, number, words, text, corrections, heads_table, previous, breaks)
        records.append(record)
        previous = record.article.heads[0].native if record.article.heads else previous
    named_spellings(records)
    return inner_words(records, breaks), apart


def _record(page, number, words, printed, corrections, heads_table, previous, breaks) -> Record:
    text, given = printed, words
    fixes = corrections.get((page, number), [])
    for fix in fixes:
        if fix["Field"] == "heads":
            words = fix["New"].split("|")
        elif fix["Field"] == "text":
            if fix["Old"] not in text:
                raise SystemExit(f"corrections.csv: {fix['Old']!r} is not in p{page}:e{number}")
            text = text.replace(fix["Old"], fix["New"], 1) if fix["Old"] else fix["New"]      # without Old: the whole text
    record = Record(P.read(page, number, words, breaks.mend(respell(text))), given, printed, previous)
    if any(f["Field"] == "heads" for f in fixes):          # reviewed against the page: keep the list as it is
        own = [P.Head(P.native(w), "" if i == 0 else "or") for i, w in enumerate(words)]
        run_on = [h for h in record.article.heads if h.label]
        first = next((h for h in record.article.heads if not h.label), None)
        for head in own:
            if first:
                head.tags, head.marks = list(first.tags), list(first.marks)
        record.article.heads = own + run_on
    headwords(record, previous, heads_table.get((page, number), []))
    record.origins = [O.read_bracket(b) for b in record.article.brackets]
    marks = {m for h in record.article.heads for m in h.marks}
    named = "(S)" in marks or any(o.learned for o in record.origins)                             # "(S Thorn of the village.)"
    record.learned = "S" if "S" in marks else "(S)" if named else ""
    record.foreign = any(o.foreign for o in record.origins)
    return record


def named_spellings(records: list[Record]) -> None:
    """``(Or «कोपी»)``: a spelling that is given only in the bracket of another word becomes a headword of its own."""
    known = {h.native for r in records for h in r.article.heads}
    for record in records:
        first = record.article.heads[0]
        for origin in record.origins:
            for word in origin.spellings if origin.other else []:
                if word not in known and P.same_shape(first.native, word):
                    known.add(word)
                    record.article.heads.append(P.Head(word, "or", list(first.tags), list(first.marks)))


def inner_words(records: list[Record], breaks: P.Breaks) -> list[Record]:
    """The words that the book explains inside the article of another word, each a record of its own after that article.

    ``inner.csv`` lists them in three kinds:

    * ``form``: the word itself in another spelling or with another ending, for one sense ("2 Also «अकडा» _m_ A hook");
    * ``word``: another word with its own definition («आत्मज» … "«आत्मजा» _f_ S A daughter");
    * ``apart``: in print an article of its own, which DSAL ran into the one before it.

    ``Printed`` is the place in the text where the word begins. Its part of the text reaches to the next word of the table,
    or to ``End``, where the article goes on; that of a ``form`` ends with its sense. ``Reading`` has an ``S`` where the word
    begins otherwise than its Sanskrit article, but is Sanskrit too.
    """
    listed, out = table("inner.csv"), []
    for host in records:
        out.append(host)
        items, body = listed.pop(host.place, []), host.article.body
        for item in items:
            if body.count(item["Printed"]) != 1 or item["End"] not in body:
                raise SystemExit(f"inner.csv: {item['Printed']!r} is not once in {host.key}")
        starts = [body.index(item["Printed"]) for item in items] + [len(body)]
        if starts != sorted(starts):
            raise SystemExit(f"inner.csv: the words of {host.key} do not follow the text")
        own, whole, done = "", "", 0
        for number, (item, start, stop) in enumerate(zip(items, starts, starts[1:]), 1):
            if item["End"]:
                stop = body.index(item["End"], start)
            elif item["Kind"] == "form":
                stop = min([stop, *(a for a, _ in P.numbers(body) if a > start)])
            first = re.compile(r"[^«]*«([^»]*)»").match(body, start, stop)
            heads = {host.place: [item]} if item["Heads"] else {}
            own_text, before = body[first.end():stop].strip(), host.article.heads[0].native
            word = _record(*host.place, first.group(1).split(","), own_text, {}, heads, before, breaks)
            lead = re.search(rf"(?<![a-z])(?:{P.LINK.pattern})$", body[:body.index("«", start)][-40:].lower())        # "2 pop. «मुचकुंद»"
            word.article.heads[0].label = P.link_label(lead.group(0)) if lead else ""
            word.host, word.inside, word.kind, word.given = host, number, item["Kind"], item["Gloss"]
            word.alike = item["Reading"] == "S"
            out.append(word)
            if item["Kind"] != "form":
                own += body[done:start]
                whole += body[done:start if item["Kind"] == "apart" else stop]
                done = stop
        host.article.body, host.whole = (own + body[done:]).strip(), (whole + body[done:]).strip()
    if listed:
        raise SystemExit(f"inner.csv: no article at {next(iter(listed))}")
    return out


def spell_all(records: list[Record]) -> None:
    """Give every headword its form. A phrase takes the forms of its words from their own articles, where they agree."""
    sounds = {k: {r["Letter"]: r["Values"].split() for r in v} for k, v in table("sounds.csv").items()}
    verbs = {h.native for r in records for h in r.article.heads if h.native.endswith("णें")}
    known: dict[str, set[str]] = defaultdict(set)
    joints: dict[str, set[int]] = {}                       # a compound keeps its seam where another article names the members
    for record in records:
        for parents in (o.parents for o in record.origins if len(o.parents) == 2):
            for head in record.article.heads:
                joints.setdefault(head.native, set()).update(seams(head.native, parents))
    joints = {word: at for word, at in joints.items() if len(at) == 1} | compounds()

    def one(word: str, record: Record, head: P.Head, parents: list[str]) -> str:
        noted, like = sounds.get(record.place), record
        if record.host and not (record.learned or record.foreign) and (record.alike or grown(word, record.host.article.heads[0].native)):
            like = record.host                              # «अवरज» S … "«अवरजा» _f_": the learned sounds of its article
        learned = bool({"S", "(S)"} & set(head.marks)) or (not head.marks and bool(like.learned))
        if learned:
            return romanise_learned(word, noted)
        stem = word[:-2] if word.endswith("णी") else word[:-1]
        joint = (seams(word, parents) or joints.get(word, set())) | hiatus(word)
        return romanise(word, False, like.foreign, noted, joint, stem + "णें" in verbs)

    for phrases in (False, True):
        for record in records:
            parents = next((o.parents for o in record.origins if len(o.parents) == 2), [])
            for head in record.article.heads:
                words = [w for w in re.split(r"[\s—-]+", head.native) if w]
                if (len(words) > 1) != phrases:
                    continue
                if phrases:
                    head.form = " ".join(
                        next(iter(known[w])) if len(known.get(w, ())) == 1 else one(w, record, head, []) for w in words)
                else:
                    head.form = one(words[0], record, head, parents)
                    known[words[0]].add(head.form)


# ------------------------------------------------------------------------------------------- the rows


VERBAL = re.compile(r"[णन]े?ं$")


def genders(tags: list[str]) -> list[str]:
    """Two genders printed apart (``f or m``) under the one tag for both."""
    found = {t for t in tags if t in ("m", "f", "n", "mf", "mn", "fn")}
    letters = "".join(g for g in "mfn" if any(g in t for t in found))
    if len(found) > 1 and letters in ("mf", "mn", "fn"):
        at = min(tags.index(t) for t in found)
        tags = tags[:at] + [letters] + [t for t in tags[at:] if t not in found]
    return tags


def make_rows(record: Record) -> None:
    art = record.article
    register = [t for o in record.origins for t in o.tags]
    texts = [o.text for o in record.origins if o.text]
    etymology = "; ".join(dict.fromkeys(texts))
    named = etymology and any(o.learned for o in record.origins)
    group: list[str] = next((h.tags for h in art.heads if h.tags), [])     # "«लडबड» sometimes «लडफड» _f_"
    for i, head in enumerate(art.heads):
        group = head.tags or group
        tags = list(group)
        if i and not head.tags and head.native.endswith("णें") != art.heads[0].native.endswith("णें") and "n" not in tags:
            tags = [t for t in tags if t not in GRAMMAR_TAGS]          # «कदेली» _f_, «कदेलणें»: a verb beside a noun
        learned = next((m for m in head.marks if m in ("S", "(S)")), record.learned if not head.marks else "")
        if learned:
            tags += ["loanword", "loan:Sanskrit"] + (["formal"] if learned == "S" else [])
        tags += [O.DIALECTS[m] for m in head.marks if m in O.DIALECTS]
        tags += register
        tags = genders(["intr" if t == "interj" and "verb" in tags else t for t in tags])       # "v c & i"
        if " " in head.native:
            tags.append("multiword-expression")
        if head.label == "popular" or head.label == "corrupt":
            tags.append("colloquial")
        if head.label == "poetic":
            tags.append("poetic")
        if head.label == "diminutive":
            tags.append("diminutive")
        if head.label == "reduplicated":
            tags.append("reduplicated")
        if learned and head.label in ("popular", "corrupt"):
            tags = [t for t in tags if t != "formal"]
        key = record.key if i == 0 else f"{record.key}:head:{i + 1}"
        row = Row(key, head.native, nfc(head.form), list(dict.fromkeys(tags)), head.label)
        row.gloss = record.gloss
        row.etymology = etymology if named or not learned or etymology else SANSKRIT[learned]
        base = record if i else record.host if record.kind == "form" else None
        if base:
            first = base.article.heads[0].native
            loose = head.label in ("popular", "corrupt", "poetic", "contracted", "regional") and P.alike(first, head.native)
            if (loose or P.same_shape(first, head.native)) and not (base is record.host and formed_from(row, base.rows[0])):
                row.variant_of = base.key
        record.rows.append(row)


def formed_from(row: Row, base: Row) -> bool:
    """Whether a word of another part of speech is a longer word made from its base: कमदरी _a_, कमदर _m_; मंदाग _f_, मंदागीं _ad_ is not."""
    mine, other = POS & set(row.tags), POS & set(base.tags)
    longer = len(P.aksharas(row.native)) >= len(P.aksharas(base.native)) and closely(row.native) != closely(base.native)
    return bool(mine and other and not mine & other and longer and grown(row.native, base.native))


SANSKRIT = {"(S)": "Sanskrit, in common use", "S": "Sanskrit, in learned use"}


def meanings(records: list[Record], names: Names) -> None:
    """The short meaning of every article; ``glosses.csv`` holds those that no rule gets right.

    A number in its column ``Head`` gives the meaning to that headword alone; an empty meaning says that the article has
    none of its own and takes the one of its reference.
    """
    written = {key: {row["Head"]: row["Gloss"] for row in rows} for key, rows in table("glosses.csv").items()}
    for record in records:
        art = record.article
        record.reference = reference(art.body)
        body = art.body
        if record.reference and record.reference.kind != "derived":
            body = record.reference.rest
        tags = {t for h in art.heads for t in h.tags}
        kind = next((k for k in ("verb", "noun", "adj") if k in tags), "")
        record.gloss = gloss(body, names, kind) if body else ""
        by_hand = written.get(record.place, {})
        if record.host:
            record.gloss = record.given or with_name(record.gloss, record.host.article.heads[0].native)
        record.gloss = by_hand.get("", record.gloss)
        record.own_gloss = {int(head): text for head, text in by_hand.items() if head}
        remarks = [f"({o.remark})" for o in record.origins if o.remark]
        block = P.plain(" ".join([*remarks, *art.constructions, record.whole or art.body]))
        record.block = block.replace("\ufffd", "[sign]")                                          # drawn in the book
        if not record.gloss and record.reference is None:
            literal = next((o.remark for o in record.origins if o.remark), "")
            record.gloss = gloss(literal, names, kind)
            of = next(filter(None, (re.match(r"(Participle|Plural) of («[^»]*»)", b) for b in art.brackets)), None)
            if not record.gloss and of:
                record.reference = Reference("form", _words(of.group(2)), P.plain(of.group(0)), "")
                record.gloss = P.plain(of.group(0)).lower()
        if record.kind == "form" and not record.gloss and record.reference is None:           # "also «आवळेजावळे» _m pl_" and no more
            record.gloss, record.reference = record.host.gloss, record.host.reference


def with_name(text: str, host: str) -> str:
    """The meaning of a word inside an article, which speaks of the article's own word as "it": "its fruit", "to apply it"."""
    text = re.sub(r"^(?:its|his) ([a-z]+)", rf"\1 of {host}", text)
    return re.sub(r"\b(of|to|in|upon|following|bearing|bears|maintaining|apply) it\b", rf"\1 {host}", text)


def loosely(native: str) -> str:
    return native.translate(str.maketrans("ूीऊई", "ुिउइ"))


def closely(native: str) -> str:
    return native[:1] + re.sub(r"[ \-ंँ]", "", loosely(native[1:])).replace("आ", "अ")


class Index:
    """The articles under each headword."""

    def __init__(self, records: list[Record]):
        self.main, self.all, self.loose, self.close = defaultdict(list), defaultdict(list), defaultdict(set), defaultdict(set)
        for record in records:
            for i, row in enumerate(record.rows):
                (self.main if i == 0 and record.kind in ("", "apart") else self.all)[row.native].append((record, row))
        for native, found in self.main.items():
            self.all[native] = found + self.all[native]
        for native in self.all:
            self.loose[loosely(native)].add(native)
            self.close[closely(native)].add(native)

    def unbroken(self, native: str) -> str:
        """«इव-लिसा»: a hyphen that the typist kept from a line end."""
        whole = re.sub(r"-\s*", "", native)
        return whole if native not in self.all and whole in self.all else native

    def nearly(self, native: str, own: Record) -> str:
        """The one headword that differs from a respelled word only in blanks, nasal marks, vowel length or a second आ."""
        words = {w for w in self.close.get(closely(native), ()) if any(x[0] is not own for x in self.all[w])}
        return next(iter(words)) if len(words) == 1 else ""

    def known(self, native: str) -> str:
        """The spelling under which a word has an article; «वरूळें» stands for वरुळें, as the book is not strict about length."""
        if native in self.all:
            return native
        near = self.loose.get(loosely(native), ())
        return next(iter(near)) if len(near) == 1 else ""

    def find(self, native: str, own: Record, meaning: str = "", tags: list[str] = (), loose: bool = False) -> tuple[Record, Row] | None:
        """The one article with this headword; homonyms are told apart by meaning, then by part of speech."""
        if loose:
            native = self.known(native)
        found = [x for x in self.main.get(native) or self.all.get(native, []) if x[0] is not own]
        if len(found) > 1 and meaning:
            found = [x for x in found if x[0].gloss and shares(meaning, x[0].gloss)] or found
        if len(found) > 1 and tags:
            wanted = POS & set(tags)
            found = [x for x in found if wanted & set(x[1].tags)] or found
        if len(found) > 1 and all("verb" in x[1].tags for x in found) and len({x[1].form for x in found}) == 1:
            found = [x for x in found if {"tr", "intr"} & set(tags) & set(x[1].tags)][:1] or found[:1]     # one verb in two articles
        return found[0] if len(found) == 1 else None

    def base(self, native: str, own: Record, said: str) -> tuple[Record, Row] | None:
        """The one article of a word that a bracket names. Homonyms are told apart by the label or the meaning that the bracket
        gives, then by the meaning of the new word. A word in -णें is the verb and not the noun made from it; «सुर»! is a sound
        and not the article «सुर» A god. The book is not strict about length and nasal dots inside its brackets."""
        native = native if native in self.all else self.known(native) or self.nearly(native, own)
        found = [x for x in self.main.get(native) or self.all.get(native, []) if x[0] is not own]
        if said.startswith("!"):
            found = [x for x in found if SOUND.search(x[0].gloss) or {"onomatopoeia", "interj"} & set(x[1].tags)
                     or x[0].gloss and shares(own.gloss, x[0].gloss)]
        if label := re.match(r"\(?_([^_]+)_", said):
            wanted = {t for t in P.grammar(label.group(1)) or () if t != "noun"}
            found, said = [x for x in found if wanted <= set(x[1].tags)] or found, said[label.end():]
        elif len(found) > 1 and native.endswith("णें") and (not said or said.startswith("To ")):
            found = [x for x in found if "verb" in x[1].tags] or found
        if len(found) > 1 and said:
            found = [x for x in found if shares(said, x[0].block)] or found
        if len(found) > 1:
            found = [x for x in found if x[0].gloss and shares(own.gloss, x[0].gloss)] or found
        if len(found) > 1 and all("verb" in x[1].tags for x in found) and len({x[1].form for x in found}) == 1:
            if shares(found[0][0].gloss, found[1][0].gloss):
                found = found[:1]                                   # one verb in two articles
        return found[0] if len(found) == 1 else None


SOUND = re.compile(r"^(?:imitat|interjection|whirr|used in driving|hoo)|\bsound\b")
SIGN = re.compile(r"[\u093e-\u094c\u0962\u0963]?[\u0900-\u0903]*$")


def contracted(long: str, short: str) -> bool:
    """चव beside चौ, अइ beside ऐ: a glide or vowel joined to the syllable before it."""
    one, other = P.aksharas(long), P.aksharas(short)
    if len(one) != len(other) + 1 or not re.fullmatch(r"[यवइईउऊ][\u0900-\u0903]*", one[-1]):
        return False
    bare = [re.sub(r"[\u0900-\u0903\u0904-\u0914\u093e-\u094d]", "", w) for w in ("".join(one[:-1]), short)]
    return bare[0] == bare[1] and re.search(r"[एऐओऔ\u0947\u0948\u094b\u094c][\u0900-\u0903]*$", short) is not None


def renamed(word: str, target: str, first: str, under: bool = False) -> list[str]:
    """``See under «ए»`` for येरंडें: the word with its beginning replaced, in the ways the list can mean it."""
    parts, size = P.aksharas(word), len(P.aksharas(target))
    heads = {k: "".join(parts[:k]) for k in range(1, len(parts))}
    joined = {k for k, head in heads.items() if contracted(head, target) or contracted(target, head)}
    alike = joined | {k for k, head in heads.items() if P.same_shape(head, target)}
    out = []
    for k in sorted(alike or {k for k in heads if k <= size}, key=lambda k: (k not in joined, abs(k - size), k)):
        rest, sign = "".join(parts[k:]), SIGN.search(parts[k - 1]).group(0)
        if sign.endswith("\u0902") and not target.endswith("\u0902"):   # शि for सिंप: शिंप
            out.append(target + "\u0902" + rest)
        out.append(target + rest)
        if sign and re.search(rf"{P.CONSONANT}$", target):          # गाह for गहाण: गाह + ा + ण
            out.append(target + sign + rest)
    common = 0                                                       # «शेकाटा» &c. for सेकाटा, सेकार
    while common < min(len(first), len(target)) and first[-1 - common] == target[-1 - common]:
        common += 1
    old, new = first[:len(first) - common], target[:len(target) - common]
    if old and word.startswith(old) and len(P.aksharas(target)) >= max(2, len(P.aksharas(first)) - 1):
        whole = new + word[len(old):]
        if not under or whole != target or len(P.aksharas(target)) >= len(parts):       # चौडकें "See under «चव»" is चवडकें, not चव
            out.insert(len(out) if under and whole == target else 0, whole)
    return [w for w in dict.fromkeys(out) if w != word]


def is_verb(row: Row) -> bool:
    return bool(VERBAL.search(row.native)) and ("verb" in row.tags or not POS & set(row.tags))


def named_article(row: Row, record: Record, targets: list[str], index: Index) -> tuple[Record, Row, bool] | None:
    """The article that a reference means for one headword, and whether both are one word.

    One reference often serves a list of words: every one of them has its own article under the other spelling.
    A verb does not define a noun: those rows say "see …" instead.
    """
    hit = _named_article(row, record, targets, index)
    return hit if hit and ("verb" in hit[1].tags) <= is_verb(row) else None


def _named_article(row: Row, record: Record, targets: list[str], index: Index) -> tuple[Record, Row, bool] | None:
    tags, first, under = row.tags, record.rows[0].native, bool(re.search(r"\bunder\b", record.reference.words))
    if row is not record.rows[0] and len(targets) == 1 and targets[0] != row.native:
        for word in renamed(row.native, targets[0], first, under)[:1]:      # गपाष्टक, गपाष्टक्या "Commonly «गप्पाष्टक»": गप्पाष्टक्या
            hit = index.find(word, record, record.gloss, tags) if P.same_shape(row.native, word) else None
            if hit:
                return *hit, True
    for target in sorted(targets, key=lambda t: not P.same_shape(row.native, t)):
        if P.same_shape(row.native, target):
            hit = index.find(target, record, record.gloss, tags, loose=len(P.aksharas(target)) > 2)
            if hit:
                return *hit, True
    for target in targets:
        for word in renamed(row.native, target, first, under):
            hit = index.find(word, record, record.gloss, tags)
            if hit:
                return *hit, True
            if word in index.all and P.same_shape(row.native, word):
                row.link["homonyms"] = word                           # the right word, but it has several articles
                return None
        for word in renamed(row.native, target, first, under)[:2] if under else ():     # आंधळेंनक्षत्र under «अ»: अंधळें नक्षत्र
            near = index.nearly(word, record)
            hit = index.find(near, record, record.gloss, tags) if near else None
            if hit:
                return *hit, True
    if len(record.rows) < 6:
        for target in targets:
            if len(P.aksharas(target)) < len(P.aksharas(row.native)) and (under or len(P.aksharas(target)) == 1):
                continue                                             # "See under «अ»", "under «कुणबी»": the word stands in that article
            hit = index.find(target, record, record.gloss, tags, loose=len(P.aksharas(target)) > 2)
            if hit:
                return *hit, record.reference.kind == "form" and P.alike(row.native, target)
    return None


CLOSE = str.maketrans("खघछझठढथधफभआईऊऐऔशषणळ\u0940\u0942\u0948\u094c", "कगचजटडतदपबअइउएओससनल\u093f\u0941\u0947\u094b")


def nearest(row: Row, record: Record, targets: list[str], index: Index) -> tuple[Record, Row, bool] | None:
    """Several articles named for several headwords: «मेजमान» & «मेजमानी» "See «मेजबान» & «मेजबानी»". Of the words named, and
    those that the list stands for, each headword means the one that it resembles most, and among equals the one with its ending."""
    size, first = len(P.aksharas(row.native)), record.rows[0].native
    under, words = bool(re.search(r"\bunder\b", record.reference.words)), {}
    for target in targets:
        part = len(P.aksharas(target)) < size and (under or len(P.aksharas(target)) == 1)       # the word stands in that article
        if P.same_shape(row.native, target) or len(record.rows) < 6 and not part:
            alike = record.reference.kind == "form" and P.alike(row.native, target)
            word = index.known(target)
            words[word] = words.get(word) or alike or P.same_shape(row.native, target)
        words |= dict.fromkeys(renamed(row.native, target, first, under), True)

    def cost(word: str) -> tuple[float, int]:
        line = [float(i) for i in range(len(word) + 1)]
        for i, x in enumerate(row.native, 1):
            last, line[0] = line[0], float(i)
            for j, y in enumerate(word, 1):
                same = 0 if x == y else 0.5 if x.translate(CLOSE) == y.translate(CLOSE) else 1
                last, line[j] = line[j], min(line[j] + 1, line[j - 1] + 1, last + same)
        other = POS & set(row.tags) and not any(POS & set(row.tags) & set(x[1].tags) for x in index.all[word])
        ending = next((k for k, (x, y) in enumerate(zip(reversed(row.native), reversed(word))) if x != y), min(len(row.native), len(word)))
        return line[-1] + (2 if other else 0), -ending

    words = {w: one for w, one in words.items() if any(x[0] is not record and ("verb" in x[1].tags) <= is_verb(row) for x in index.all.get(w, ()))}
    if not words:
        return named_article(row, record, targets, index)
    best = min(words, key=cost)
    hit = index.find(best, record, record.gloss, row.tags)
    if not hit:
        row.link["homonyms"] = best                                  # the right word, but it has several articles
    return hit and (*hit, words[best])


def article_at(target: str, places: dict[tuple[int, ...], Record]) -> tuple[Record, Row]:
    """The article and headword that a table names: ``139.37``, ``139.37#2`` its second headword, ``139.37+1`` the first word inside it."""
    there, head = re.fullmatch(r"(\d+\.\d+(?:\+\d+)?)(?:#(\d+))?", target).groups("1")
    record = places[tuple(map(int, re.split(r"[.+]", there)))]
    return record, record.rows[int(head) - 1]


def follow_references(records: list[Record], index: Index) -> Counter:
    """``See «X»`` and ``Commonly «X»``: take the meaning of X, and become its variant where the two are one word."""
    count = Counter()
    found: dict[str, tuple[Record, Row, bool]] = {}
    places = {r.place: r for r in records}
    decided, synonyms = set(), set()
    for place, items in table("references.csv").items():             # read: the article that is meant, where the rules find a namesake
        for item in items:
            row, target = places[place].rows[int(item["Head"]) - 1], item["Target"]
            if target == "~":                                        # the rules find it, but it is another word for the same thing
                synonyms.add(row.key)
                continue
            decided.add(row.key)
            if target != "-":
                found[row.key] = (*article_at(target.lstrip("~"), places), not target.startswith("~"))
    articles = [r for r in records if not r.host]
    at = {r.key: i for i, r in enumerate(articles)}
    for record in records:
        ref = record.reference
        if ref and ref.neighbour and not record.host:                # "See the preceding word"
            i = at[record.key]
            near = {"preceding": articles[i - 1:i], "precedings": articles[max(0, i - 6):i], "following": articles[i + 1:i + 2],
                    "followings": articles[i + 1:i + 7]}[ref.neighbour]
            ref.targets = [n.rows[0].native for n in near]
        if ref and ref.kind != "derived":
            targets = complete([index.unbroken(t) for t in ref.targets], record.rows[0].native)
            respective = len(targets) == len(record.rows) > 1 and all(P.alike(r.native, t) for r, t in zip(record.rows, targets))
            for place, row in enumerate(record.rows):
                if row.key in decided:
                    continue
                own = [targets[place]] if respective else targets        # «सांदणी» & «सांदणें» "Preferably «सांधणी» & «सांधणें»"
                hit = (nearest if len(record.rows) > 1 < len(own) else named_article)(row, record, own, index)
                if hit:
                    found[row.key] = hit
                elif not record.gloss:
                    if len(P.aksharas(own[0])) == 1 < len(P.aksharas(row.native)):       # "See under «अ»": the word itself with that letter
                        own = renamed(row.native, own[0], record.rows[0].native, True)[:1] or own
                    row.link["unresolved"] = own
                    count["reference to a word without a single article"] += 1
        main = record.rows[0]
        for target in (s for o in record.origins for s in o.spellings):
            if main.key in found or main.key in decided or not P.same_shape(main.native, target):
                continue
            hit = index.find(target, record, record.gloss, main.tags)
            if hit:
                found[main.key] = (*hit, True)

    for key in synonyms & set(found):
        found[key] = (*found[key][:2], False)

    def meaning(row: Row, record: Record, seen: tuple = ()) -> tuple[str, str]:
        own = record.own_gloss.get(record.rows.index(row) + 1)
        if own or record.gloss:
            return own or record.gloss, record.key
        if row.key in found and row.key not in seen:
            other, there, _ = found[row.key]
            return meaning(there, other, (*seen, row.key))
        return "", ""

    for record in records:
        for row in record.rows:
            row.gloss, source = meaning(row, record)
            if row.gloss and source != record.key:
                row.link["meaning_from"] = source
                count["meaning taken from the article named"] += 1
            elif not row.gloss and row is not record.rows[0] and (row.variant_of == record.key or not record.reference):
                if row.link.get("homonyms", "") != record.rows[0].link.get("homonyms", "") and "homonyms" in row.link:
                    row.variant_of = ""                     # «तल्लाश», «तल्लाशी» "Better «तलाश» & «तलाशी»": the second is no spelling of the first
                else:
                    row.gloss = record.rows[0].gloss
            if not row.gloss and record.reference and record.reference.targets:
                targets = row.link.get("unresolved") or record.reference.targets
                named = row.link.get("homonyms") or next((t for t in targets if t != row.native and P.same_shape(row.native, t)), targets[0])
                part = not P.same_shape(row.native, named) and len(P.aksharas(named)) < len(P.aksharas(row.native))
                row.gloss = f"{'see under' if part else 'see' if record.reference.kind == 'see' else 'same as'} {named}"
            if row.key not in found:
                continue
            other, there, one_word = found[row.key]
            if one_word and there.key != row.key:
                row.variant_of = there.key
                count["variant of another article"] += 1
                if not POS & set(row.tags):                 # a bare "See under …" has no grammar of its own
                    row.tags = [t for t in there.tags if t in GRAMMAR_TAGS] + row.tags
        for row in record.rows[1:]:                         # «खाजदार», «खाजदारी» "The business or office of «खासदार»"
            here, first = row.gloss, record.rows[0].gloss
            if row.variant_of == record.key and not (here.startswith(first) or first.startswith(here)):
                row.variant_of = ""
                count["further headword with a meaning of its own"] += 1
    # no chain of variants may come back to its start: the word with its own definition is the main one
    by_key = {row.key: (row, bool(record.gloss)) for record in records for row in record.rows}
    for row, _ in by_key.values():
        path, here = [row.key], row
        while here.variant_of:
            if here.variant_of in path:
                ring = path[path.index(here.variant_of):]
                by_key[max(ring, key=lambda key: (by_key[key][1], ":head:" not in key))][0].variant_of = ""
                count["circular variant removed"] += 1
                break
            path.append(here.variant_of)
            here = by_key[here.variant_of][0]
    return count


GRAMMAR_TAGS = POS | {"m", "f", "n", "mf", "mn", "fn", "tr", "intr", "impersonal", "pl", "sg"}


def complete(targets: list[str], head: str) -> list[str]:
    """Targets given as endings (``Better «गुळुंब» or «भ»``) are completed from the one before."""
    out: list[str] = []
    for target in targets:
        base = out[-1] if out else head
        short = target.lstrip("-")
        if len(P.aksharas(short)) <= 2 and len(P.aksharas(short)) < len(P.aksharas(base)) and out and not P.alike(base, short):
            out.append(P.with_ending(base, short))
        else:
            out.append(short)
    return out


# ------------------------------------------------------------------------------------------ the links


def inherited(row: Row) -> None:
    """CDIAL has the word as inherited, so the book's S or P is no loan mark here; it stays in the etymology."""
    row.tags = [t for t in row.tags if t not in ("loanword", "formal") and not t.startswith("loan:")]


def reviewed(records: list[Record], cdial: Cdial, convert) -> tuple[Counter, set[str], list]:
    """``links.csv``: decisions made by reading the article beside CDIAL's words of the same spelling.

    A second entry in ``Etymon`` is Turner's alternative: he lists the word under both. ``>`` marks a loan, and ``-`` a
    word that shares only its spelling with the one in CDIAL. Returns the rows that are settled, and the decisions on
    variants, which wait for the link of the word that they belong to.
    """
    count, settled, later = Counter(), set(), []
    places = {r.place: r for r in records}
    for place, items in table("links.csv").items():
        for item in items:
            row = places[place].rows[int(item["Head"]) - 1]
            assert spelling(convert(row.form)) == spelling(item["Word"]), (place, row.form, item["Word"])
            parents = [p.lstrip(">") for p in item["Etymon"].split() if p != "-"]
            loan = item["Etymon"].startswith(">")
            assert all(cdial.placed(item["Word"], p) or p in cdial.head or loan and p.startswith("f_") for p in parents), (place, parents)
            etyma = [(p, "borrowed" if loan else cdial.placed(item["Word"], p) or "reflex") for p in parents]
            if row.variant_of:
                later.append((row, etyma))
                continue
            settled.add(row.key)
            if etyma:
                row.attach(etyma, READ)
                if etyma[0][1] == "reflex":
                    inherited(row)
            count["read and found in CDIAL" if etyma else "read and found to be another word than in CDIAL"] += 1
    return count, settled, later


READ = "the same word as in CDIAL, found by reading"


def link(records: list[Record], index: Index, cdial: Cdial, convert) -> Counter:
    count, settled, later = reviewed(records, cdial, convert)
    barred = {row.key for row, etyma in later if not etyma or etyma[0][1] == "borrowed"}      # not to be taken as inherited

    def forms(row: Row) -> list[str]:
        if " " in row.native:
            return []
        return list(dict.fromkeys([convert(row.form), convert(romanise(row.native))] if _readable(row.native) else []))

    def same(rows: list[Row], meaning: str, named: str) -> tuple[Row | None, str, Match]:
        """CDIAL's own word for one of these spellings; else what it has in that form."""
        best = (None, "", Match())
        for row in rows:
            verb = None if not VERBAL.search(row.native) or not {"verb", "noun"} & set(row.tags) else "verb" in row.tags
            for form in forms(row):
                match = cdial.same_word(form, meaning, named, verb)
                if match.parent:
                    return row, form, match
                if match.rejected and not best[2].rejected:
                    best = (row, form, match)
        return best

    claims: dict[tuple[str, str], list[tuple[int, Row, Match, Match | None]]] = defaultdict(list)
    popular: dict[str, list[Row]] = defaultdict(list)
    for record in records:
        main = record.rows[0]
        body = P.plain(re.sub(r"«[^»]*»", "", record.article.body))[:400]
        meaning = record.gloss + "; " + body
        cited = [w for o in record.origins for w in o.sanskrit]
        named = cdial.etymon([from_nagari(w) for w in cited if _readable(w)], meaning) if cited else None
        own = None
        if record.learned and " " not in main.native and _readable(main.native):
            own = cdial.etymon([from_nagari(main.native)], meaning)
            own.kind, own.rule = "borrowed", "the word itself is marked as Sanskrit and is this CDIAL headword"
        loan = own if own and own.parent and cdial.supports(own.parent, meaning) else None
        spellings = [r for r in record.rows if r is main or r.variant_of == record.key and r.key not in barred]
        row, form, match = same(spellings, meaning, (named or own or Match()).parent)
        itself = own is not None and own.parent.split("-")[0] == match.parent.split("-")[0]
        if match.kind == "reflex" and row is main and record.learned == "S" and itself:
            match.kind, match.rule = "borrowed", "in CDIAL without a remark, but marked here as a learned Sanskrit word"
        also = [f"named as origin: {named.parent}"] if named and named.parent else named.rejected if named else []
        main.link["candidates"] = (match.rejected + also)[:6]
        if not main.variant_of and main.key not in settled:
            if match.parent and row is not main and record.learned and match.kind == "reflex":
                row.variant_of = ""                          # «अंजलि» S "pop. «अंजळी»": the popular form is the inherited word
                popular[main.key].append(row)
                for other in record.rows[1:]:                # «शेवल» S "pop. «शेवळ» or «शेवाळ»"
                    if other.variant_of == main.key and any(cdial.placed(f, match.parent) for f in forms(other)):
                        other.variant_of = row.key
                        popular[main.key].append(other)
                if loan:
                    claims[main.key, loan.parent].append((3, main, loan, None))
            elif match.parent:
                row = main
            elif loan:
                claims[main.key, loan.parent].append((3, main, loan, None))
            if match.parent:
                strength = cdial.agreement(form, match.parent, record.gloss, meaning)
                if named and named.parent.split("-")[0] == match.parent.split("-")[0]:
                    strength = 3                             # the book itself names this origin
                claims[spelling(form), match.parent].append((strength, row, match, loan))
        for other in record.rows[1:]:                        # further heads that are words of their own
            if other.variant_of or other.key in settled or other is row:
                continue
            _, form, match = same([other], (other.gloss or record.gloss) + "; " + body, "")
            if match.parent:
                strength = cdial.agreement(form, match.parent, other.gloss or record.gloss, meaning)
                claims[spelling(form), match.parent].append((strength, other, match, None))
                count["further headwords found in CDIAL"] += 1
    for (form, parent), rivals in claims.items():
        best = max(strength for strength, *_ in rivals)
        for strength, row, match, loan in rivals:
            if strength < best and not (strength and "verb" in row.tags):   # another article of this spelling fits better
                row.link["candidates"] = [f"{parent}, but another article fits better", *row.link.get("candidates", [])]
                count["homonym of a word that fits CDIAL better"] += 1
                match = loan
            if match:
                row.attach([(match.parent, match.kind)], match.rule)
                count[f"{match.kind}: {match.rule}"] += 1
                if match.kind == "reflex" and "loanword" in row.tags:
                    inherited(row)
                    count["marked as a loan, but inherited in CDIAL"] += 1
    by_key = {row.key: row for record in records for row in record.rows}
    for row in by_key.values():                              # «मशी» "See under «मषी»", where «मशी» is the popular form
        for form in popular.get(row.variant_of, []):
            if form.native == row.native and form is not row:
                row.variant_of = form.key
                break
    for row, etyma in later:                                 # a spelling that CDIAL places apart is a word of its own
        root = row
        while root.variant_of:
            root = by_key[root.variant_of]
        placed = root.link.get("parent", "")
        if placed and etyma and placed.split("-")[0] not in {p.split("-")[0] for p, _ in etyma}:
            row.variant_of, root = "", row
            count["spelling that CDIAL places apart"] += 1
        elif etyma and etyma[0][1] == "reflex" and "loan:Sanskrit" in root.tags:       # «उच्छ्वास» S, «उसास»
            row.variant_of, root = "", row
            count["inherited spelling of a learned word"] += 1
        if etyma and not root.link.get("parent"):
            root.attach(etyma, READ)
            if etyma[0][1] == "reflex":
                inherited(root)
            count["read and found in CDIAL"] += 1
    # words formed from other Marathi words
    by_key = {row.key: row for record in records for row in record.rows}
    places, bases = {r.place: r for r in records}, {}
    for place, items in table("bases.csv").items():                  # read: which of several articles is the base
        for item in items:
            if item["Base"] in ("-", "?"):                           # no part of the word; a word that has no article
                bases[place, item["Word"]] = item["Base"]
                continue
            bases[place, item["Word"]] = record, row = article_at(item["Base"], places)
            if not P.same_shape(row.native, item["Word"]):
                raise ValueError(f"bases.csv: {item['Base']} is «{row.native}», not «{item['Word']}»")
    for record in records:
        main = record.rows[0]
        for row in record.rows[1:]:
            alone = record.gloss and row.gloss != main.gloss and not (row.placed or row.variant_of or record.learned)
            if alone and formed(row.native, main.native):
                row.parents = [main.key]
                count["further headword derived from the first"] += 1
        parents, said = next(((o.parents, o.said) for o in record.origins if o.parents), ([], {}))
        if record.reference and record.reference.kind == "derived" and not parents:
            parents = complete(record.reference.targets, main.native)[:1]
        stated = record.learned or record.foreign or any(o.sanskrit for o in record.origins)
        if not parents and record.kind in ("form", "word") and not stated and grown(main.native, record.host.rows[0].native):
            if not (main.placed or main.variant_of):         # «पोलाद» … "«पोलादी» _a_ Of steel"
                main.parents = [record.host.key]
                count["derived from the word in whose article it stands"] += 1
        if not parents:
            continue
        if main.placed or main.variant_of:                       # रिकामटी is in CDIAL, its रिकामणूक "(रिकामा)" is not
            count["formed from Marathi words, but already linked"] += 1
        read = {p: bases.get((record.place, p)) for p in parents}
        parents = [p for p in parents if read[p] != "-"]
        if not parents:
            continue
        hits = {p: None if read[p] == "?" else read[p] or index.base(p, record, said.get(p, "")) for p in parents}
        for row, parts in zip(record.rows, share_out([row.native for row in record.rows], parents)):
            if row.placed or row.variant_of or row is not main and (row.key in main.parents or not shown(row.native, parts)):
                continue                                             # अगळी, अगळीक, अगळीत "(अगळा)": each of the three
            found = [hits[p][1].key for p in parts if hits[p]]
            if row.key in found:                                     # बरड, बरडखरड "(बरड by reduplication)"
                continue
            if len(set(found)) == len(parts):
                row.parents = found
                count["further headword of the same origin" if row is not main else
                      "derived from one word" if len(found) == 1 else "compound of several words"] += 1
            elif row is main:
                main.link["unresolved"] = [p for p in parts if not hits[p]]
                count["formed from words without a single article"] += 1

    def reaches(start: str, goal: str) -> bool:
        stack, seen = [start], set()
        while stack:
            key = stack.pop()
            if key == goal:
                return True
            if key in seen:
                continue
            seen.add(key)
            row = by_key[key]
            stack += row.parents + ([row.variant_of] if row.variant_of else [])
        return False

    for row in by_key.values():
        if any(reaches(p, row.key) for p in row.parents):
            row.link["circular"] = row.parents
            row.parents = []
            count["circular derivation removed"] += 1
    return count


MEANT = (                                                          # what the meaning says about the kind of word
    ("onomatopoeia", re.compile(r"imitative (?:of|word)\b")),
    ("prefix", re.compile(r"\(prefix\)|(?:\w+ particle and |preposition and |particle and |half, the common )?"
                          r"(?:inseparable (?:particle|preposition)|prefix)\b(?! of honor)")),
    ("suffix", re.compile(r"(?:[A-Za-z]+ (?:or [a-z]+ )?)?affix (?:to|of|attached|forming)\b")),    # his "affix" follows the word
)


def tag_by_meaning(records: list[Record]) -> None:
    for row in (row for record in records for row in record.rows):
        row.tags += [tag for tag, says in MEANT if says.match(row.gloss) and tag not in row.tags]


def _readable(word: str) -> bool:
    try:
        units(word)
    except (ValueError, KeyError):
        return False
    return True


# ------------------------------------------------------------------------------------------ the output


FIELDS = 15


def as_csv(record: Record, row: Row) -> list[str]:
    page, number = record.article.page, record.article.number
    notes = "uncommon" if "rare" in row.tags else ""       # Molesworth's "unc."; there is no tag for it
    tags = " ".join(t for t in row.tags if t != "rare")
    line = [LANGUAGE, row.parameter, row.form, row.gloss, row.native, "", notes, f"{KEY}[p. {page}, entry {number}]", "",
            row.etymology, row.key, row.variant_of, f"id:{row.donor}" if row.donor else "", "|".join(row.parents), tags]
    assert len(line) == FIELDS
    return line


def says_more(record: Record) -> bool:
    """Whether the article has more to say than its short meaning."""
    def words(text: str) -> Counter:
        text = re.sub(r"&c\b\.?|\betc\b\.?", "", text.lower()).replace("&", "and")
        return Counter(re.findall(r"[^\W_]+", text))
    return bool(words(record.block) - words(record.gloss) - Counter(dict.fromkeys(("a", "an", "the", "for", "of"), 9)))


def permanent_ids(rows: list[Row], wanted: set[str]) -> dict[str, str]:
    """Entry_Key → ``f_…`` ID: the registered one, or for a row that no build has seen yet the one that a build will give.

    A build derives a new ID from the key and the row's place in the file, for rows without a ``Parameter_ID``.
    """
    from assign_form_ids import fingerprint, mint_id

    with (REPOSITORY / "data/form-identities.csv").open(encoding="utf-8", newline="") as handle:
        known = {r["Source_Key"]: r["Form_ID"] for r in csv.DictReader(handle) if r.get("Source_Key") in wanted and r["Status"] == "active"}
    for index, row in enumerate(rows):
        if row.key in wanted and row.key not in known and not row.parameter:
            known[row.key] = mint_id(fingerprint({}, row.key), f"{STEM}-{index}", set())
    return known


ALSO, FROM = "CDIAL lists the word under this entry too", "CDIAL derives the word from this one"


def write_etymologies(records: list[Record]) -> int:
    """The links that the source CSV has no column for, and after them the rows that were added later for other words."""
    from etymology_assignments import with_later_rows, write_file

    rows = [row for record in records for row in record.rows]
    linked = [row for row in rows if row.etyma]
    ids, own = permanent_ids(rows, {row.key for row in rows}), []
    for row in linked:
        for rank, (parent, kind) in enumerate(row.etyma, 1):
            lender = parent.startswith("f_")                          # a modern word that CDIAL names as the source
            own.append({"Form_ID": ids[row.key], "Etymon_ID": parent, "Kind": kind, "Rank": rank, "Status": "accepted",
                        "Source": "CDIAL" if lender else f"CDIAL[{parent.split('-')[0]}]",
                        "Notes": ALSO if rank > 1 else FROM if lender else "", "Pos": ""})
    in_csv = [ids[row.key] for row in rows if row.key in ids and (row.parameter or row.donor or row.variant_of)]
    kept = with_later_rows(own, LINKS_CSV, in_csv)
    # rows without a reason of their own are those of an earlier run of this importer
    write_file(LINKS_CSV, own + [row for row in kept[len(own):] if row["Notes"] not in ("", ALSO, FROM)])
    return len(linked)


def write(records: list[Record], entries, apart: dict[str, str], digest: str) -> dict:
    with SOURCE_CSV.open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        for record in records:
            out.writerows(as_csv(record, row) for row in record.rows)
    sidecar = write_etymologies(records)
    texts = 0
    with TEXTS_CSV.open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(["Form_ID", "Entry_Key", "Position", "Kind", "Format", "Content", "Source"])
        for record in records:
            if says_more(record):
                page, number = record.article.page, record.article.number
                out.writerow(["", record.key, page * 1000 + number, "definition", "text", record.block,
                              f"{KEY}[p. {page}, entry {number}]"])
                texts += 1
    by_key, inside = {record.key: record for record in records}, defaultdict(list)
    for record in records:
        if record.host:
            inside[record.host.key] += record.rows
    with AUDIT.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=0, mtime=0, filename="") as handle:
        header = {"source": KEY, "pages_sha256": digest, "entries": len(entries), "articles": len(records)}
        handle.write((json.dumps(header) + "\n").encode())
        for page, number, words, markup in entries:
            key = f"{KEY}:p{page}:e{number}"
            line = {"key": key, "heads": words, "text": markup}
            record = by_key.get(key)
            if record is None:
                line["apart"] = apart[key]
            else:
                line["rows"] = [
                    {k: v for k, v in (("key", r.key), ("native", r.native), ("form", r.form), ("label", r.label),
                                       ("variant_of", r.variant_of), ("parameter", r.parameter), ("borrowed_from", r.donor), ("parents", r.parents),
                                       ("link", {a: b for a, b in r.link.items() if b})) if v} for r in record.rows + inside[key]]
                if record.reference:
                    line["reference"] = {"kind": record.reference.kind, "targets": record.reference.targets}
                if record.article.flags:
                    line["flags"] = record.article.flags
            handle.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
    return {"rows": sum(len(r.rows) for r in records), "texts": texts, "rows with links in the etymology sidecar": sidecar}


def readings(entries) -> tuple[list[Record], dict[str, str], Index, Counter]:
    """All that the book itself says: rows, meanings and references. The links to CDIAL come after it."""
    records, apart = build_records(entries)
    names = Names(r.article.body for r in records)
    spell_all(records)
    meanings(records, names)
    for record in records:
        make_rows(record)
    index = Index(records)
    return records, apart, index, follow_references(records, index)


def converter():
    """What the profile makes of a spelling, as in the built tables."""
    from segments.tokenizer import Tokenizer

    tokenizer = Tokenizer(str(REPOSITORY / "conversion/cdial.txt"))
    cache: dict[str, str] = {}

    def convert(form: str) -> str:
        if form not in cache:
            cache[form] = nfc(tokenizer(form, column="IPA").replace(" ", "").replace("#", " "))
        return cache[form]

    return convert


def main() -> None:
    pages = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    entries, digest = read_pages(pages, HERE / "manifest.json") if pages else read_audit()
    records, apart, index, counts = readings(entries)
    counts += link(records, index, Cdial(REPOSITORY, LANGUAGE), converter())
    tag_by_meaning(records)
    counts.update(write(records, entries, apart, digest))
    for name, number in sorted(counts.items()):
        print(f"{number:7,}  {name}")


def read_audit():
    with gzip.open(AUDIT, "rt", encoding="utf-8") as handle:
        header = json.loads(next(handle))
        entries = []
        for line in handle:
            item = json.loads(line)
            page, number = map(int, re.fullmatch(rf"{KEY}:p(\d+):e(\d+)", item["key"]).groups())
            entries.append((page, number, item["heads"], item["text"]))
    return entries, header["pages_sha256"]


if __name__ == "__main__":
    main()
