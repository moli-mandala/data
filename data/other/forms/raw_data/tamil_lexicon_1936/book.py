"""The Lexicon as a list of articles, with its headwords indexed and every ``id.`` resolved."""

from __future__ import annotations

import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import extract
import origin
import parse
import tamil
from origin import Claim, Term

HERE = Path(__file__).resolve().parent


def table(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@dataclass(eq=False)
class Article:
    page: int
    entry: int
    star: bool
    html: str
    text: str  # marked text after the headword, repaired
    head: parse.Headword
    sections: list[parse.Section]
    repairs: list[str] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)  # origin of the whole article
    index: int = 0

    @property
    def place(self) -> tuple[int, int]:
        return self.page, self.entry

    @property
    def supplement(self) -> bool:
        return self.page > extract.LAST_PAGE

    @property
    def printed_page(self) -> int:
        return self.page - extract.LAST_PAGE if self.supplement else self.page

    @property
    def plain(self) -> str:
        """The romanised headword without hyphens."""
        return self.head.roman.replace("-", "")

    @property
    def verb(self) -> bool:
        return bool(self.head.ending)

    def __str__(self) -> str:
        return f"{self.head.roman}{'-' if self.verb else ''}{self.head.number or ''} ({self.page}.{self.entry})"


def _joined(text: str) -> str:
    """Words divided at the end of a line, where DSAL's text has a sign that no font shows: "Šūra-⟨?⟩ padma"."""
    text = re.sub("ஶ்ரீ ரீ ?", "ஶ்ரீ", text)  # typed twice, once for a font without the ligature
    text = re.sub(r"((?:[<+]|\bprob\.|\bperh\.|\bcf\.)\s*_[^_]*)-⟨\?⟩ (?=[^\W\d_]{4,})", r"\1-", text)  # members of a Sanskrit compound
    text = re.sub(r"(?<=[<+] )_([^_+]+) \+ ([^_+]+)_", r"_\1_ + _\2_", text)  # _nānā + artha_
    return re.sub(r"(?<=[^\s\d(‹›,.;:'])-?⟨\?⟩ ?(?=[^\s\d()‹›,.;:'⟨-])", "", text)


def _undivided(texts: list[str]) -> list[str]:
    """Sanskrit words with a hyphen at the end of a line: "upa- kāraka" keeps it, "āt- mārtham" does not.

    The book divides upa-kāraka itself, so ``upa-`` or ``-kāraka`` is found in other words as well.
    """
    first, second = Counter(), Counter()
    for text in texts:
        for word in re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)+", " ".join(re.findall(r"_([^_]+)_", text))):
            members = word.lower().split("-")
            first.update(members[:-1])
            second.update(members[1:])

    def join(m: re.Match) -> str:
        return m[1] + ("-" if first[m[1].lower()] or second[m[2].lower()] > 2 else "") + m[2]

    return [re.sub(r"_[^_]+_", lambda span: re.sub(r"([^\W\d_]+)- ([^\W\d_]+)", join, span[0]), text) for text in texts]


def load(archive: Path) -> list[Article]:
    """The articles on DSAL's pages, with the repairs of headwords.csv and corrections.csv."""
    spellings = {(int(row["page"]), int(row["entry"])): row for row in table("headwords.csv")}
    repairs = defaultdict(list)
    for row in table("corrections.csv"):
        repairs[int(row["page"]), int(row["entry"])].append(row)
    return read(extract.articles(archive), spellings, repairs)


def read(raws: list[extract.Raw], spellings: dict[tuple[int, int], dict], repairs: dict[tuple[int, int], list[dict]]) -> list[Article]:
    out = []
    for raw in raws:
        place = raw.page, raw.number
        inside, rest = re.match(r"<hw>(.*?)</hw>\s*(.*)$", raw.html).groups()
        head = parse.headword(inside)
        if place in spellings:
            row = spellings.pop(place)
            head.roman, head.tamil = row["roman"], tamil.script(row["roman"])
            if row["how"] == "noun":  # DSAL typed it like a verb
                head.ending = ""
        else:
            head.roman = unicodedata.normalize("NFC", head.roman)
            if "ெள" in head.tamil and "au" in head.roman:  # ௌ typed as ெ + ள
                head.tamil = tamil.script(head.roman)
        text, done = parse.mark(rest), []
        for row in repairs.pop(place, ()):
            if text.count(row["find"]) != 1:
                raise SystemExit(f"correction does not fit: {row}")
            text = text.replace(row["find"], row["replace"])
            done.append(f"{row['find']} → {row['replace']}")
        out.append(Article(*place, raw.star, raw.html, _joined(text), head, [], done, index=len(out)))
    if spellings or repairs:
        raise SystemExit(f"no such article: {sorted(spellings)[:3]} {sorted(repairs)[:3]}")
    for a, text in zip(out, _undivided([a.text for a in out])):
        a.text, a.sections = text, parse.article(text)
    _numbers(out)
    return out


def _numbers(articles: list[Article]) -> None:
    """Restore the numbers of homonyms that DSAL's text lost ("iravu", "iravu²") or cut short (¹⁰ is always ¹)."""
    groups = defaultdict(list)
    for a in articles:
        groups[a.supplement, a.head.tamil].append(a)
    for group in groups.values():
        printed = [a.head.number or 0 for a in group]
        wrong = [i for i, n in enumerate(printed) if n != i + 1]
        if len(wrong) == len(group) or any(printed[i] and printed.count(printed[i]) == 1 and printed[i] != 7 for i in wrong):
            continue  # a homonym is missing, or none has a number
        for i in wrong:
            group[i].repairs.append(f"number {printed[i] or 'missing'} → {i + 1}")
            group[i].head.number = i + 1


_LIGHT = [("kh", "k"), ("gh", "k"), ("g", "k"), ("ch", "c"), ("jh", "c"), ("jñ", "ñ"), ("j", "c"), ("ṭh", "ṭ"), ("ḍh", "ṭ"), ("ḍ", "ṭ"),
          ("th", "t"), ("dh", "t"), ("d", "t"), ("ph", "p"), ("bh", "p"), ("b", "p"), ("š", "c"), ("ś", "c"), ("ṣ", "ṭ"), ("s", "c"),
          ("ṃ", "m"), ("ḥ", ""), ("ṛ", "ri"), ("h", ""), ("ṉ", "n"), ("ṇ", "n"), ("ñ", "n"), ("ṅ", "n"), ("ṟ", "r"), ("ḻ", "l"), ("ḷ", "l")]


def skeleton(word: str) -> str:
    """A rough spelling in which a Tamil word and its Sanskrit source begin alike."""
    word = re.sub(r"[^\w]", "", word.lower())
    for a, b in _LIGHT:
        word = word.replace(a, b)
    word = re.sub(r"(.)\1", r"\1", word)
    return word.translate(str.maketrans("āīūēō", "aiueo"))


def parts(roman: str) -> list[str]:
    """The members of a romanised compound: pal-l-iṭukki → pal, iṭukki."""
    pieces = roman.split("-")
    return [p for i, p in enumerate(pieces) if not (0 < i < len(pieces) - 1 and re.fullmatch("[kctpyvmnṅñṇṉlḷrṟḻ]", p))]


def bare(term: Term) -> str:
    """The romanised word of an etymon, without homonym number, hyphens or brackets."""
    word = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", "", term.text)
    return tamil.roman(re.sub(r"[\s\-()\[\]]", "", word)) if term.kind == "tamil" else word


def fits(etymon: str, headword: str) -> bool:
    """Whether a headword can begin with an etymon (its last letter may be lost or changed)."""
    a, b = skeleton(etymon), skeleton(headword)
    a = a[:-1] if len(a) > 3 else a
    return bool(a) and b.startswith(a)


def _first(term: Term, a: Article, previous: Article) -> Term:
    """The word before has X-Y, but this compound only begins with X: "id. +" of kāma-tēvaṉ after _kāma-da_ is kāma,
    and of iratta-viriyaṉ after iratta-vintu, from _rakta-bindu_, it is rakta."""
    def stem(word: str) -> str:
        return re.sub("[aiu]?[mn]$|[aiu]$", "", skeleton(word))

    x, _, y = term.text.partition("-")
    members, before = parts(a.head.roman), parts(previous.head.roman)
    if term.kind != "foreign" or term.language or len(x) < 3 or not y or len(members) < 2:
        return term
    rest = skeleton("".join(members[1:]))
    if stem(x) == stem(members[0]) and not rest.startswith(skeleton(y)[:3]):
        return Term(term.kind, x, term.language, term.doubtful, term.note)
    whole = next((len(c.terms) == 1 and not c.more for c in previous.claims if c.terms), False)
    if whole and len(before) > 1 and stem(before[0]) == stem(members[0]) and not rest.startswith(stem("".join(before[1:]))[:4]):
        return Term(term.kind, x, term.language, term.doubtful, term.note)
    return term


class Book:
    def __init__(self, articles: list[Article]):
        self.articles = articles
        self.by_place = {a.place: a for a in articles}
        self.by_tamil: dict[tuple[bool, str], list[Article]] = defaultdict(list)
        for a in articles:
            self.by_tamil[a.supplement, a.head.tamil].append(a)
        self.last: list[Term] = []  # members of the last derivation given
        previous: Article | None = None
        for a in articles:
            head = a.sections[0].head
            notes = [head.origin] + [m.head.origin for m in a.sections[0].meanings[:1] if not head.origin]
            a.claims = origin.read(" ".join(filter(None, notes)))
            self._resolve(a, previous)
            previous = a

    def _resolve(self, a: Article, previous: Article | None) -> None:
        """Replace ``id.`` by what it repeats: the derivation of the article before, member by member.

        After an article without a derivation it is the last one given before, if both headwords begin
        with it, or else the headword of that article or its first member.
        """
        if any(t.kind == "id" for c in a.claims for t in c.terms) and previous:
            members, how = self.last, "id."
            if not previous.claims:
                members, how = self._after_none(previous, a)
            for claim in a.claims:
                for i, term in enumerate(claim.terms):
                    if term.kind == "id" and i < len(members):
                        m = _first(members[i], a, previous) if i == 0 and (claim.more or len(claim.terms) > 1) else members[i]
                        note = term.note or re.sub(r"^id\.( = [a-z ]+)? ?", "", m.note)  # "neg." and the like go with the word
                        note = "" if "(" in note and "onom" not in note else note
                        claim.terms[i] = Term(m.kind, m.text, m.language, term.doubtful, f"{how} {note}".strip())
        for claim in a.claims:
            for term in claim.terms:
                if term.kind == "english" and not term.text and a.sections[0].meanings:  # "< E.": the meaning is the source word
                    word = re.split(r"[;,.(\[]| or | = | in a ", a.sections[0].meanings[0].text.lstrip("( "))[0].strip(" _^'\"")
                    term.text = "" if re.match("(?:A|An|See) ", word) else word
                if " " in term.text and (False, re.sub("[ ⁰¹²³⁴⁵⁶⁷⁸⁹-]", "", term.text)) in self.by_tamil:  # divided at the end of a line
                    term.text = term.text.replace(" ", "")
        own = next((c for c in a.claims if c.terms), None)
        if own:
            self.last = own.terms

    def _after_none(self, previous: Article, a: Article) -> tuple[list[Term], str]:
        parts = [p for p in previous.head.roman.split("-") if len(p) > 1 or not re.fullmatch("[^aāiīuūeēoōau]", p)]
        first, whole = parts[0], "".join(parts)
        earlier = bare(self.last[0]) if self.last else ""
        if skeleton(whole).rstrip("mn") == skeleton(a.head.roman.split("-")[0]).rstrip("mn") or len(parts) == 1 and fits(whole, a.plain):
            number = "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(previous.head.number or ""))
            return [Term("tamil", previous.head.tamil + number + ("-" if previous.verb else ""))], "id. = word before"
        if earlier and fits(earlier, first) and fits(earlier, a.plain) and len(skeleton(first)) - len(skeleton(earlier)) < 3:
            return self.last, "id. = earlier"
        if len(first) > 1 and fits(first, a.plain):
            return [Term("tamil", tamil.script(re.sub("ṅ$|ñ$|n$", "m", first)))], "id. = first member before"
        if earlier and fits(earlier, a.plain):
            return self.last, "id. = earlier"
        return [], ""
