"""Cut the saved DSAL pages into articles, and an article into headwords, label, origin, senses and idioms.

An article looks like this (``<d>`` is Devanagari text, ``<tn>`` the transliteration of an idiom)::

    <hw><b>मान</b> <b>māna</b>, <b>माण</b> <b>māṇa</b></hw> m. [Sk./cf. mānu]
    <b>1</b> <d>आदर;</d> respect. <d>quotation</d> Jñā. 1.2; <d>quotation</d> LP. 3.
    <b>2</b> (M.) <d>…;</d> … <d><b>मान देणे</b></d> (<tn>māna deṇe</tn>) id. <d>…;</d> to honour. <d>quotation</d> …

After the Marathi meaning of a sense stands the English one, and it ends where the next Devanagari, a quotation,
begins. Before the Marathi meaning can stand, in brackets, what an old commentary says.
"""

from __future__ import annotations

import csv
import html
import re
import tarfile
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Sense:
    number: str = ""                 # as printed; "" where the article has one sense
    label: str = ""                  # a word class, (M.), (met.) … that is printed before this meaning only
    meaning: str = ""                # the English meaning
    native: str = ""                 # the Marathi one
    commentary: str = ""


@dataclass
class Entry:
    """An article, or an idiom inside one."""

    page: int
    number: int
    heads: list[tuple[str, str]]     # (Devanagari, transliteration)
    label: str = ""                  # the word class and what else stands between headword and meaning
    origin: str = ""                 # the text in square brackets
    senses: list[Sense] = field(default_factory=list)
    idioms: list[Entry] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)   # what stands after each Devanagari text, such as the signs of works

    @property
    def key(self) -> str:
        return f"tulpule:p{self.page}:e{self.number}"


def plain(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).replace("\xa0", " ")).strip()


def pages(path: Path):
    """(page number, HTML) from the folder of the pages or from the stored ``pages.tar.xz``."""
    if path.is_dir():
        for file in sorted(path.glob("[0-9]*.html")):
            yield int(file.stem), file.read_bytes()
        return
    with tarfile.open(path) as archive:
        members = {Path(m.name).stem: m for m in archive.getmembers() if m.name.endswith(".html")}
        for stem in sorted(s for s in members if s.isdigit()):
            yield int(stem), archive.extractfile(members[stem]).read()


ARTICLE = re.compile(r"<hw>(.*?)</hw>(.*?)</div>", re.S)
BOLD = re.compile(r"<b>(.*?)</b>", re.S)
NUMBER = re.compile(r"\s*(\d+)\s*(\(M\.\))?\s*")
DEVANAGARI = re.compile("[\u0900-\u097f]")
LATIN = re.compile("[A-Za-z]{2}")
# what stands before a bold or plain figure that is the place of a citation and not the number of a sense
PLACE = re.compile(r"(?:\d|\b[A-ZĀĪŪŚṚṢṬḌ][\wĀ-ỹ]*\.?(?:, [IVX]+\.)?)\s*$")


def corrections(path: Path = Path(__file__).with_name("corrections.csv")) -> dict[str, list[tuple[str, str]]]:
    """Repairs of DSAL's text by article, "337.20": [(find, replace), …]."""
    out: dict[str, list[tuple[str, str]]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            out.setdefault(row["Article"], []).append((row["Find"], row["Replace"]))
    return out


def articles(page: int, source: str, repairs: dict[str, list[tuple[str, str]]]) -> list[Entry]:
    out = []
    for number, found in enumerate(ARTICLE.finditer(source), 1):
        text = found[0]
        for find, replace in repairs.get(f"{page}.{number}", ()):
            if text.count(find) != 1:
                raise ValueError(f"article {page}.{number}: {find!r} stands there {text.count(find)} times")
            text = text.replace(find, replace)
        out.append(read(page, number, *ARTICLE.fullmatch(text).groups()))
    return out


def runs(text: str, kind: str):
    """A piece of text that holds both scripts, because DSAL has a wrong tag there, cut where the script changes."""
    if not (LATIN.search(text) and kind):
        return [(kind, text)]
    return [(kind if DEVANAGARI.search(run) else "", run)
            for run in re.split("([A-Za-z(][^\u0900-\u097f]*)", text) if run.strip()]


def pieces(source: str) -> list[tuple[str, str]]:
    """The article as a row of ("d", Devanagari), ("h", the head of an idiom), ("n", number of a sense), ("", other text)."""
    source = re.sub(r"(?<!<)/(d|b)>", r"</\1>", source)
    parts = [p for p in re.split(r"(<[^>]+>)", source) if p]
    out: list[list[str]] = []
    native = bold = False
    last = 0                                               # the number of the sense before
    for at, part in enumerate(parts):
        tag = re.fullmatch(r"<(/?)(\w+)[^>]*>", part)
        if tag:
            opens, name = not tag[1], tag[2]
            if name == "b":
                bold = opens
                if opens and at + 1 < len(parts) and NUMBER.fullmatch(html.unescape(parts[at + 1])):
                    native = False                         # a <d> that DSAL did not close before the next sense
            elif name == "d":
                native = opens
            if name in ("b", "d"):
                out.append(["|", ""])
                continue
            part = {"i": "", "tn": "{" if opens else "}"}.get(name, " ")
        part = html.unescape(part)
        number = NUMBER.fullmatch(part) if bold and not native else None
        if number:
            before = next((text for kind, text in reversed(out) if kind != "|"), "")
            if not (PLACE.search(before) and int(number[1]) != last + 1 or re.search(r"\.\d+$", before)):
                last = int(number[1])
                out.append(["n", number[1]])
                out += [["", number[2]]] if number[2] else []
                continue
        for kind, text in runs(part, "h" if native and bold else "d" if native else ""):
            if out and out[-1][0] == kind:
                out[-1][1] += text
            else:
                out.append([kind, text])
    joined: list[list[str]] = []
    for kind, text in out:                                 # "|" keeps two <d> in a row apart
        if kind != "|" and plain(text):
            if joined and joined[-1][0] == kind == "":
                joined[-1][1] += " " + text
            else:
                joined.append([kind, text])
    return [(kind, plain(text)) for kind, text in joined]


def read(page: int, number: int, head: str, body: str) -> Entry:
    words = [plain(html.unescape(w)) for w in BOLD.findall(head)]
    article = Entry(page, number, list(zip(words[::2], words[1::2])))
    row = pieces(body)
    first = row.pop(0)[1] if row and row[0][0] == "" else ""
    article.label, article.origin, rest = divide(first)
    entry, label = article, ""
    sense: list[tuple[str, str]] = [("", rest)] if rest else []

    def close() -> None:
        made = meaning(sense) if sense else Sense()
        made.number = label
        if made.meaning or made.native or made.label:
            entry.senses.append(made)
        entry.cited += [after for (kind, _), (other, after) in zip(sense, sense[1:]) if kind == "d" and not other]
        sense.clear()

    while row:
        kind, text = row.pop(0)
        after = row[0][1] if row and row[0][0] == "" else ""
        if kind == "n":
            close()
            label = text
        elif kind == "h" or kind == "d" and after.startswith("({"):
            close()
            label = ""
            if after:
                row.pop(0)
            roman = re.match(r"\(\{?([^(){}]*)\}?\)", after)
            if roman and roman[1].strip(" .") == "id":
                roman = None
            name, origin, rest = divide(after[roman.end():] if roman else after)
            entry = Entry(page, number, [(text.strip(" ;"), plain(roman[1]) if roman else "")], name, origin)
            article.idioms.append(entry)
            if rest:
                sense.append(("", rest))
        else:
            sense.append((kind, text))
    close()
    return article


def divide(text: str) -> tuple[str, str, str]:
    """The text after a headword: word class, [origin], and what already belongs to the first sense."""
    found = re.match(r"([^\[(]*)\[([^\]]*)\]?(.*)$", text)
    if not found:
        found = re.match(r"([^(]*)(.*)$", text)
        return plain(found[1]), "", plain(found[2])
    label, origin, rest = (plain(part) for part in found.groups())
    if not label:                                          # [Sk. …] adv.
        label, rest = (plain(part) for part in re.match(r"([^(]*)(.*)$", rest).groups())
    return label, origin, rest


def balance(text: str) -> str:
    """Move a bracket that DSAL put on the wrong side of ``<d>``: «(… » - Ṭīpa) is («…» - Ṭīpa)."""
    def one(found: re.Match[str]) -> str:
        words, before, after = found[1], "", ""
        if words.count("(") > words.count(")") and re.match(r"['‘’\"]*\(", words):
            before = "" if re.search(r"\(['‘’\"\s]*$", text[:found.start()]) else "("
            words = words.replace("(", "", 1)
        elif words.count(")") > words.count("("):
            depth = 0
            for at, letter in enumerate(words):
                depth += {"(": 1, ")": -1}.get(letter, 0)
                if depth < 0:
                    words, rest = words[:at], words[at + 1:].strip(" .;'’\"")
                    after = f") «{rest}»" if rest else ")"
                    break
        return f"{before}«{words}»{after}"
    return re.sub("«([^»]*)»", one, text)


# what an old commentary says, in front of the meaning: (= «…» - Ṭīpa); («…» Ṭīpa on Śi. 29; «…» - Ṭīpa on ṚV. 587);
COMMENTARY = re.compile(r"\(([^()«»]*(?:«[^»]*»[^()«»]*)+)\)[\s;.]*")


def meaning(sense: list[tuple[str, str]]) -> Sense:
    """Read one sense: its label, the commentary in brackets, the Marathi and the English meaning."""
    made = Sense()
    text = balance(" ".join(f"«{words.replace('«', '').replace('»', '').replace('(?)', '')}»" if kind == "d" else words
                            for kind, words in sense))
    made.label, text = (plain(part) for part in re.match(r"([^«(]*(?:\([^«()]*\)[^«(]*)*)(.*)$", text, re.S).groups())
    while found := COMMENTARY.match(text):
        inside, rest = plain(found[1]), text[found.end():]
        if re.search(r"»[^«–-]*\b[a-z]{3}", inside):        # («संबोधनार्थक;» a vocative).
            native, english = re.match("«([^»]*)»(.*)$", inside).groups()
            made.native, made.meaning = plain(native), f"({plain(english)})"
            return made
        if not rest.startswith("«") and re.match("[^«]*[a-z]{3}", rest):   # («निश्चयार्थक अव्यय»); (an emphatic particle).
            made.native, made.meaning = inside.strip("«» "), plain(rest.split("«")[0])
            return made
        made.commentary, text = plain(f"{made.commentary} {inside}"), rest
    while found := re.match(r"\(?«([^»]*)»\s*([^«]*)", text):
        made.native, made.meaning = plain(f"{made.native} {found[1]}"), plain(found[2])
        text = text[found.end():]
        if re.search(r"[A-Za-zĀ-ỹ]{2}", made.meaning):
            break
    else:
        if not made.native and re.match("[^«]*[a-z]{3}", text):
            made.meaning, text = plain(text.split("«")[0]), ""
    while made.meaning.count("(") > made.meaning.count(")") and text:   # … (But Ko.: «…»); …
        found = re.match(r"«([^»]*)»([^«]*)", text)
        made.meaning = plain(f"{made.meaning} «{found[1]}»{found[2]}")
        text = text[found.end():]
    return made
