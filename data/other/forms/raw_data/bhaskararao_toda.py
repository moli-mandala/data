"""Read Bhaskararao and Kobayashi's 2025 Toda dictionary.

The repository PDF is image-only to ordinary PDF libraries, but it contains a
high-quality Unicode text layer outside the visible crop box.  Ghostscript's
``txtwrite`` device exposes that layer losslessly, including Toda's combining
low lines, retroflex dots, ogoneks, and vowel-length marks.  The PDF also puts
the following page's text to the right of the crop box; this importer retains
only the visible left page.

The audit file keeps the text of every article as the PDF gives it, so the word
list can be made again without the PDF.  Run from ``data/``::

    uv run python data/other/forms/raw_data/bhaskararao_toda.py \
      /path/to/B600_AAL68_Toda_Dictionary.pdf
    uv run python data/other/forms/raw_data/bhaskararao_toda.py --from-audit

The text layer has three faults: a dot, bar or hook often stands on a later letter
than in print, many spaces are missing or stand inside a word, and the small digits
of S₁ and S₂ (first and second stem) stand at the end of the line. ``read_entry``
repairs what a rule can repair; the articles that had to be read one by one are in
``20260813-bhaskararao-toda-readings.csv``.

``20260813-bhaskararao-toda-origins.csv`` says what the DEDR numbers of an article
stand for where that is not simply the origin of its word: the parts of a compound,
two possible origins, two older words that the dictionary joins in one article, or a
number that belongs to a word of the same sound.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable, Sequence


SOURCE_ID = "bhaskararao-toda2025"
LANGUAGE_ID = "Toda"
FIRST_DICTIONARY_PDF_PAGE = 17
LAST_DICTIONARY_PDF_PAGE = 295
RICH_COLUMNS = 15
VISIBLE_RIGHT_EDGE = 450.0
ENTRY_LEFT_MIN = 70.0
ENTRY_LEFT_MAX = 78.0
BODY_TOP = 94.0
BODY_BOTTOM = 735.0

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[3]
DEFAULT_INSTALL = DATA_ROOT / "data/other/forms/20260813-bhaskararao-toda.csv"
DEFAULT_AUDIT = HERE / "20260813-bhaskararao-toda-audit.csv"
READINGS = HERE / "20260813-bhaskararao-toda-readings.csv"
ORIGINS = HERE / "20260813-bhaskararao-toda-origins.csv"

# The word class that ends a head; only needed to find the head in the PDF, see split_label.
POS = re.compile(
    r"\s+(?:"
    r"dem\.adv\.,\s*int\.adv\.|dem\.a\.,\s*adv\."
    r"|vi\.,\s*v\.impers\.|n\.,\s*adv\.,\s*postp\."
    r"|a\.,\s*adv\.,\s*n\.|int\.,\s*idf\.pron\."
    r"|num,?\s*pref\.?|dem\.a(?=\s)|dem\.(?:a|adv|n|pron)\.|int\.(?:a|adv|pron|v)\."
    r"|idf\.(?:a|adv|pron)\."
    r"|int\.(?:n|phr)\.|prop\.n\.|rel\.adv\.|med-caus\."
    r"|n\.,\s*(?:a|adv|echo|vi)\.|a\.,\s*(?:n|adv)\.|adv\.,\s*a\.|kin\.,\s*n\."
    r"|postp\.,\s*suff\.|adv\.,\s*(?:conj|postp)\.|pron\.,\s*adv\."
    r"|vt\.,\s*vi\.|vi\.,\s*vt\.|vi\.n\.|vi\.vt\.|v\.impers\."
    r"|pron\.adv\.|adv\.a\.|n\.,\s*echo|n\.echo|suffix\.|aux\."
    r"|post\.|prefix|pref\.|int\.|abl\.|onom\.|n,|n(?=\s)"
    r"|adj\.|adv\.|caus\.|conj\.|echo\.|emph\.|excl\.|idf\.|imp\."
    r"|impers\.|inst\.|itj\.|kin\.|loc\.|n\.|neg\.|num\.|obl\."
    r"|part\.|pers\.|phr\.|pl\.|postp\.|pron\.|prop\.|rel\.|sg\."
    r"|suff\.|v\.|vi\.|voc\.|vt\.|a\."
    r")(?=\s|$)",
    re.I,
)


# ---------------------------------------------------------------- the PDF

@dataclass
class Glyph:
    x0: float
    x1: float
    char: str
    font: str


@dataclass
class Line:
    x0: float
    y: float
    text: str
    italic_prefix: str


@dataclass
class Entry:
    pdf_page: int
    printed_page: int
    ordinal: int
    head: str
    lines: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{SOURCE_ID}:p{self.printed_page}:e{self.ordinal}"

    @property
    def text(self) -> str:
        return _clean_spacing(" ".join(self.lines))


def _clean_spacing(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([([{])\s+", r"\1", text)
    text = re.sub(r"\b(DEDR|TGT|PB|RSLST|Sak\.)(?=\d)", r"\1 ", text)
    text = re.sub(r";(?=[A-Za-z])", "; ", text)
    text = re.sub(r",(?=[A-Za-z])", ", ", text)
    return unicodedata.normalize("NFC", text).strip()


def _bbox(value: str) -> tuple[float, float, float, float]:
    return tuple(float(part) for part in value.split())  # type: ignore[return-value]


def _attach_combining(glyphs: list[Glyph]) -> list[Glyph]:
    bases = [glyph for glyph in glyphs if not unicodedata.combining(glyph.char)]
    marks = [glyph for glyph in glyphs if unicodedata.combining(glyph.char)]
    suffixes: dict[int, list[str]] = {}
    for mark in marks:
        candidates = [
            (index, abs((base.x0 + base.x1) / 2 - mark.x0))
            for index, base in enumerate(bases)
            if base.char.strip() and base.x0 - 1.5 <= mark.x0 <= base.x1 + 1.5
        ]
        if not candidates:
            candidates = [
                (index, abs((base.x0 + base.x1) / 2 - mark.x0))
                for index, base in enumerate(bases)
                if base.char.strip()
                and abs((base.x0 + base.x1) / 2 - mark.x0) <= 4.0
            ]
        if candidates:
            target = min(candidates, key=lambda item: item[1])[0]
            suffixes.setdefault(target, []).append(mark.char)
    result = []
    for index, base in enumerate(bases):
        if index in suffixes:
            base = Glyph(base.x0, base.x1, base.char + "".join(suffixes[index]), base.font)
        result.append(base)
    return result


def _render_glyphs(glyphs: list[Glyph]) -> tuple[str, str]:
    glyphs = _attach_combining(sorted(glyphs, key=lambda glyph: (glyph.x0, glyph.x1)))
    rendered: list[str] = []
    italic: list[str] = []
    previous: Glyph | None = None
    in_italic_prefix = True
    for glyph in glyphs:
        gap = glyph.x0 - previous.x1 if previous is not None else 0
        inferred_space = previous is not None and gap > 2.2 and not (
            previous.char.endswith(" ") or glyph.char.startswith(" ")
        )
        if inferred_space:
            rendered.append(" ")
            if in_italic_prefix:
                italic.append(" ")
        rendered.append(glyph.char)
        if in_italic_prefix:
            if "Italic" in glyph.font or not glyph.char.strip():
                italic.append(glyph.char)
            else:
                in_italic_prefix = False
        previous = glyph
    return _clean_spacing("".join(rendered)), _clean_spacing("".join(italic))


def page_lines(page: ET.Element) -> list[Line]:
    by_y: dict[float, list[Glyph]] = {}
    for line in page.findall("./block/line"):
        for span in line.findall("span"):
            font = span.attrib.get("font", "")
            for char in span.findall("char"):
                x0, y, x1, _ = _bbox(char.attrib["bbox"])
                if x0 < 0 or x0 >= VISIBLE_RIGHT_EDGE or not BODY_TOP <= y <= BODY_BOTTOM:
                    continue
                value = char.attrib.get("c", "")
                if value:
                    by_y.setdefault(round(y, 1), []).append(Glyph(x0, x1, value, font))
    result = []
    for y, glyphs in sorted(by_y.items()):
        base_glyphs = [glyph for glyph in glyphs if not unicodedata.combining(glyph.char)]
        if not base_glyphs:
            continue
        text, italic_prefix = _render_glyphs(glyphs)
        if text:
            result.append(Line(min(glyph.x0 for glyph in base_glyphs), y, text, italic_prefix))
    return result


def extract_xml(pdf_path: Path, output: Path) -> None:
    command = [
        "gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=txtwrite", "-dTextFormat=1",
        f"-dFirstPage={FIRST_DICTIONARY_PDF_PAGE}",
        f"-dLastPage={LAST_DICTIONARY_PDF_PAGE}",
        f"-sOutputFile={output}", str(pdf_path),
    ]
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError("Ghostscript (`gs`) is required to extract the PDF text layer") from exc


def read_pages(xml_path: Path) -> list[ET.Element]:
    # txtwrite emits adjacent <page> roots, so wrap them in one document node.
    text = xml_path.read_text(encoding="utf-8")
    return list(ET.fromstring(f"<document>{text}</document>"))


def extract_entries(xml_path: Path) -> list[Entry]:
    entries: list[Entry] = []
    current: Entry | None = None
    for offset, page in enumerate(read_pages(xml_path)):
        pdf_page = FIRST_DICTIONARY_PDF_PAGE + offset
        printed_page = pdf_page - FIRST_DICTIONARY_PDF_PAGE + 1
        ordinal = 0
        for line in page_lines(page):
            is_start = (
                ENTRY_LEFT_MIN <= line.x0 <= ENTRY_LEFT_MAX
                and bool(line.italic_prefix)
                and line.text.startswith(line.italic_prefix)
            )
            if is_start:
                if current is not None:
                    entries.append(current)
                ordinal += 1
                head = line.italic_prefix
                pos = POS.search(line.text)
                # Several source pages expose each visual line as one italic text-layer span.
                # The lexical-category boundary is still explicit and is more trustworthy than
                # treating the entire line as a lemma.
                if pos and (head == line.text or pos.start() < len(head)):
                    head = line.text[: pos.start()].strip()
                current = Entry(pdf_page, printed_page, ordinal, head, [line.text])
            elif current is not None:
                current.lines.append(line.text)
    if current is not None:
        entries.append(current)
    return entries


# ---------------------------------------------------------------- the text as printed

DOT, BAR, HOOK = "\u0323", "\u0331", "\u0321"
MARK_HOMES = ((DOT, "ɫ"), (BAR, "szrtdn"), (HOOK, "z"))
MARK_WINDOW = 15
LETTER = r"[^\W\d_][\u0300-\u036f]*ː?[\u0300-\u036f]*"


def _may_carry(letter: str, marks: str, mark: str) -> bool:
    if mark == DOT:
        return (letter in "tdnlrsɫ" and BAR not in marks and marks.count(DOT) <= 1) or (
            letter in "zʒšž" and HOOK not in marks and marks.count(DOT) <= 1
        )
    if mark == BAR:
        return letter in "tdnrszlTDSRNZL" and DOT not in marks
    return letter == "z"


def restore_marks(text: str) -> str:
    """Move the dots, bars and hooks that stand on a wrong letter back to the one before it.

    The text layer gives ``ɫ̣`` as ``ɫ`` and puts its dot on a letter further on; it does the
    same with the bar of ``s̱`` and the hook of ``z̡``.
    """
    letters: list[list[str]] = []
    for char in unicodedata.normalize("NFD", text):
        if unicodedata.combining(char) and letters:
            letters[-1][1] += char
        else:
            letters.append([char, ""])
    for place, (letter, _) in enumerate(letters):
        for mark, homes in MARK_HOMES:
            count = letters[place][1].count(mark)
            surplus = max(0, count - 1) if _may_carry(letter, letters[place][1], mark) else count
            for _ in range(surplus):
                for home in range(place - 1, max(-1, place - MARK_WINDOW), -1):
                    base, marks = letters[home]
                    if base in homes and mark not in marks and not (mark == BAR and DOT in marks):
                        letters[home][1] += mark
                        letters[place][1] = letters[place][1].replace(mark, "", 1)
                        break
    return unicodedata.normalize("NFC", "".join(base + marks for base, marks in letters))


def close_letters(text: str) -> str:
    """Close the spaces that the text layer puts around ɫ (``m u ɫ̣`` is *muɫ̣*)."""
    text = unicodedata.normalize("NFD", text)
    text = re.sub(r"\bS ?of ?(?=\S)", "S of ", text)
    text = re.sub(
        rf"(?<![\w\u0300-\u036fː])(?:{LETTER} )+(?=ɫ)", lambda run: run[0].replace(" ", ""), text
    )
    text = re.sub(r" (?=ɫ\u0323?(?: |$))", "", text)
    text = re.sub(rf"(ɫ\u0323?) (?={LETTER}(?![\w\u0300-\u036fː]))", r"\1", text)
    text = re.sub(r"(ɫ\u0323?) -(?=\s|$)", r"\1-", text)
    return unicodedata.normalize("NFC", text)


def _cut(text: str, letters: int) -> tuple[str, str]:
    """Divide a text after a number of base characters."""
    text = unicodedata.normalize("NFD", text)
    for place, char in enumerate(text):
        if not unicodedata.combining(char):
            if not letters:
                return (
                    unicodedata.normalize("NFC", text[:place]),
                    unicodedata.normalize("NFC", text[place:]),
                )
            letters -= 1
    return unicodedata.normalize("NFC", text), ""


def plain_reading(entry: Entry) -> tuple[str, str]:
    """Head and article as far as rules can repair the text layer."""
    letters = sum(
        not unicodedata.combining(char) for char in unicodedata.normalize("NFD", entry.head)
    )
    head, article = _cut(restore_marks(entry.text), letters)
    article = close_letters(article).strip()
    article = re.sub(r"(?<=\d)(?=(?:Ta|Ma|Ka|Ko|Te|Tu|Skt)\.)", " ", article)
    return close_letters(head).strip(), article


@lru_cache
def readings(path: Path = READINGS) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {row["Entry_Key"]: row for row in csv.DictReader(stream)}


def read_entry(entry: Entry) -> tuple[str, str]:
    """The head of an article and the rest of it, as printed."""
    head, article = plain_reading(entry)
    row = readings().get(entry.key, {})
    return row.get("Head") or head, row.get("Article") or article


# ---------------------------------------------------------------- word classes

CLASS_LABELS = {
    "a": ("adj",), "abl": ("abl",), "adj": ("adj",), "adv": ("adv",),
    "aux": ("verb", "auxiliary"), "caus": ("caus",), "conj": ("conj",),
    "dem": ("demonstrative",), "echo": ("echo",), "emph": ("emph",), "excl": ("interj",),
    "idf": ("indef",), "imp": ("impv",), "impers": ("verb", "impersonal"), "inst": ("instr",),
    "int": ("interr",), "itj": ("interj",), "kin": ("noun", "kinship"), "loc": ("loc",),
    "med-caus": ("caus",), "n": ("noun",), "neg": ("neg",), "num": ("num",), "obl": ("obl",),
    "onom": ("onomatopoeia",), "part": ("part",), "pers": ("personal",),
    "phr": ("multiword-expression",), "pl": ("pl",), "post": ("postp",), "postp": ("postp",),
    "pref": ("prefix",), "prefix": ("prefix",), "pron": ("pron",),
    "prop": ("noun", "proper-noun"), "rel": ("relative",), "sg": ("sg",), "suff": ("suffix",),
    "suffix": ("suffix",), "v": ("verb",), "vi": ("verb", "intr"), "voc": ("voc",),
    "vt": ("verb", "tr"),
}
CASES = {
    "obl": "oblique", "dat": "dative", "acc": "accusative", "abl": "ablative",
    "loc": "locative", "voc": "vocative", "pl": "plural", "sg": "singular",
}
_CASE_LABEL = "|".join(CASES)
_LABEL = "|".join(sorted(map(re.escape, CLASS_LABELS), key=len, reverse=True))
# “n. post.” is a noun that means ‘post’, and “obl. of X” names the word that has this oblique.
CLASS_LABEL = re.compile(
    rf"(?:post\.|(?:pre|suf)fix\b|(?:num|n)(?=,|\s)(?!\s?\())?"
    rf"(?:,?\s*(?!post\.|(?:{_CASE_LABEL})\.\s*of\b)(?:{_LABEL})\.,?)*\s*"
)


def split_label(article: str) -> tuple[tuple[str, ...], str]:
    """The word classes that open an article, and the rest of it."""
    match = CLASS_LABEL.match(article)
    tags: list[str] = []
    for word in re.findall(r"med-caus|[a-z]+", match[0] if match else ""):
        tags.extend(CLASS_LABELS[word])
    rest = article[match.end():] if match else article
    return tuple(dict.fromkeys(tags)), rest.lstrip(" ,")


# ---------------------------------------------------------------- heads

@dataclass
class Head:
    form: str
    stems: list[str] = field(default_factory=list)      # printed second stems
    others: list[str] = field(default_factory=list)     # other forms of the same word
    sense: str = ""                                     # number of a homonym
    label: str = ""                                     # word class printed inside the head
    etymology: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    uncertain: bool = False


def complete_stem(head: str, stem: str) -> str:
    """Restore the part of a compound head that the dictionary leaves out of its second stem.

    ``tok oːx- (oːy-)`` prints only the last verb of the second stem; the stem is ``tok oːy-``.
    Kept on its own, ``oːy-`` looks like a separate word with the origin of ``tok``.
    """
    if " " in stem:
        return stem
    boundary = max(head.rfind(" "), head.rstrip("-").rfind("-")) + 1
    prefix, last = head[:boundary], head[boundary:]
    bare_prefix = re.sub(r"[-\s]", "", prefix)
    if bare_prefix and stem.replace("-", "").startswith(bare_prefix):
        return stem  # the whole second stem is printed: ``peːs-el- (peːs-eṯ-)``
    if not bare_prefix:
        prefix, last = "", head
    # The verb begins where the longest string that head and stem share begins. That is not
    # always a space or hyphen: ``muːneɫ- (eṯ-)`` is ``muːneṯ-``. A simple verb shares its own
    # beginning, so nothing is added to it.
    for size in range(len(stem), 0, -1):
        start = last.rfind(stem[:size])
        if start >= 0:
            return prefix + last[:start].rstrip("(") + stem
    return prefix + stem


HEAD_LABEL = re.compile(r"\s+((?:(?:adv|postp|part|suffix|suff|n|a)\b\.?,?\s*)+)$")
LAST_BRACKET = re.compile(r"\s*\(((?:[^()]|\([^()]*\))*)\)$")


def _bare(form: str) -> str:
    return form.strip(" -")


def read_head(text: str) -> Head:
    """The word of an article head, its second stems, and what else is printed there."""
    head = Head(text.strip())
    label = HEAD_LABEL.search(head.form)
    if label and re.search(r"[.,]", label[1]):
        head.label, head.form = label[1].strip(" ,") + " ", head.form[: label.start()]
    if head.form.endswith("(?)"):
        head.uncertain, head.form = True, head.form.removesuffix("(?)").strip()
    sense = re.search(r"\s+\(([1-9])\)$", head.form)
    if sense:
        head.sense, head.form = sense[1], head.form[: sense.start()]
    head.form = re.sub(r"\?(?=\s|$)", "", head.form)
    bracket = LAST_BRACKET.search(head.form)
    if bracket and "..." in head.form:
        head.form = head.form[: bracket.start()].replace("...", "")
        head.notes.append(f"used with {bracket[1]}")
    elif bracket and bracket.start():
        before, inside = head.form[: bracket.start()], bracket[1].strip()
        parts = [part.strip() for part in re.split(r"\s*[/~,;]\s*", inside)]
        if inside.startswith("<"):
            head.form, head.etymology = before, [inside]
        elif all(part.endswith("-") or part in {"poː", "toː"} for part in parts):
            head.form, head.stems = before, [complete_stem(before, part) for part in parts]
        elif bracket[0].startswith(" "):  # another form of the word, not an optional letter
            head.form, head.others = before, parts
    if " = " in head.form:
        head.form, *more = head.form.split(" = ")
        head.others += more
    head.form, *more = [part.strip() for part in head.form.split(", ")]
    head.others = [*more, *head.others]
    if not more:
        head.form = re.sub(r"^(\S+) \1$", r"\1", head.form)
    head.others = [
        other for other in dict.fromkeys(head.others) if _bare(other) != _bare(head.form)
    ]
    head.stems = [stem for stem in dict.fromkeys(head.stems) if stem != head.form]
    return head


# ---------------------------------------------------------------- citations

WORKS = {
    "TGT": "Emeneau 1984", "PB": "Bhaskararao", "RSLST": "Emeneau 1974", "TS": "Emeneau 1971",
    "Sak.": "Sakthivel 1976", "Rivers": "Rivers 1906", "DEDR": "DEDR", "DED": "DED",
}
REFERENCE_KEYS = {
    "TGT": "emeneau-toda1984", "PB": "bhaskararao-toda-notes", "Sak.": "Sak-Toda",
}
_PAGE = r"\d+[a-z]?(?:\s*\([a-z]\))?(?:\s*[–-]\s*\d+)?(?:\s*ff\b\.?)?"
CITATION = re.compile(
    rf"\b(?P<work>DEDR?|TGT|PB|RSLST|TS|Sak\.)\s*,?\s*(?:pp?\.\s*)?"
    rf"(?P<pages>{_PAGE}(?:\s*(?:,|;(?=\s*\d+(?:\W|$))|&)\s*(?:{_PAGE}|passim|ff\.?))*(?:\s+passim)?|passim)"
)


def _depth(text: str, place: int) -> int:
    return text[:place].count("(") - text[:place].count(")")


CITED_FORM = re.compile(
    rf"(?P<citation>{CITATION.pattern})\s*\((?P<form>[^()]*[^\W\d][^()]*(?:\([^()]*\))?)\)"
)


def split_citations(text: str) -> tuple[str, str]:
    """Cut off the run of citations that closes an article; one inside a bracket stays."""
    text = text.rstrip()
    for match in CITATION.finditer(text):
        if _depth(text, match.start()) > 0:
            continue
        rest = CITATION.sub("", CITED_FORM.sub("", text[match.start():]))
        if not re.sub(r"[\d\s,;:.]+", "", rest):
            return text[: match.start()].rstrip(" ,;:."), text[match.start():]
    # a digit left at the end belongs to a displaced S₁ or S₂
    return re.sub(r"(?<=[^\d\s]) [12]$", "", text).rstrip(" ,;:"), ""


def references(text: str) -> list[str]:
    """The works that an article cites with a page, for the Source column."""
    found: list[str] = []
    for citation in CITATION.finditer(text):
        key = REFERENCE_KEYS.get(citation["work"])
        pages = re.sub(r"\s*[,;&]\s*", ", ", re.sub(r"\s+", " ", citation["pages"])).strip()
        if key and f"{key}[p. {pages}]" not in found:
            found.append(f"{key}[p. {pages}]")
    return found


# ---------------------------------------------------------------- meaning, remarks and origin

LANGUAGES = (
    r"Kannaḍa|Kannada|Tamil|Telugu|Malayalam|Sanskrit|Hindi(?:-Urdu)?|Badaga|Kota|Koḍagu|Marathi|"
    r"Portuguese|English|Persian|Arabic|Urdu|Prakrit|Konekor Gadaba"
)
SHORT_LANGUAGES = r"(?:Ta|Te|Tel|Ka|Ma|Tu|Ko|Kod|Skt|Mar|Hi|Pkt|To|Ba)\."
CASE_NAME = (
    r"(?:(?:obl|dat|acc|abl|loc|gen|voc|pl|sg|instr|soc)\.|"
    r"(?:ablative|accusative|plural|oblique|locative|dative|vocative)(?=\s\S*[^\x00-\x7f]))"
)
# “(= burn)” explains a word in English; every other “(= …)” names another Toda word.
ENGLISH_EQUATION = re.compile(
    r"=\s*(?:Calicut|Venus|mouth|mint|placenta|offer|disappeared|I have|not giving|shake|all Todas|"
    r"grey|knows|somebody|no kap|clarified|burn|let it go|hang|man of|subdue|to |the |a |cooled|"
    r"sack|cabbage|wife|got spoilt|originality|blessed|lost|\d+ wicks|cinema|‘cinema’)"
)
CASE_ALONE = re.compile(
    rf"(?:{CASE_NAME}|emph\.|caus\.|tr\.|intr\.|neg\.|adv\.|n\.|a\.|v\.|dative subject)"
    rf"(?:,\s*(?:{CASE_NAME}|tr\.|intr\.))*"
)
NOTE = re.compile(
    rf"(?:cf\.|see\b|same as\b|=|for\s\S+(?:\s‘[^’]*’|\s\S+)?,? (?:see\b|cf\.)|"
    rf"also\b(?! (?:used|called|known|refers|extended|in|for|the|a|an|on|with|by|to|given|followed|"
    rf"before|name|mentioned|this|because)\b)|also (?:pronounced|spelled)\b|"
    rf"{CASE_NAME}(?=\s|$)|TGT\b|PB\b|Sak\.|RSLST\b|Rivers\b|TS\b|DEDR?\b|antonym\b|opp\.|vs\.|"
    rf"(?:written|spelled)\s(?=\S*[^\x00-\x7f]|Tich)|MBE\b|Emeneau\b|Bhaskararao\b|"
    rf"(?:Toːṟθas̱|Töwfiɫ̣y) dialect\b|viz\.\s(?=TGT|PB))"
)
# What a word comes from, or is compared with. “(Badaga village)” is a meaning.
ORIGIN = re.compile(
    rf"(?:(?:\S+ )?<|also (?:{LANGUAGES})\b|"
    rf"(?:probably|perhaps|possibly|said to be|maybe|also)\s*<|\?\s*<|or with\b|with DEDR\b|"
    rf"or\s+{SHORT_LANGUAGES}|borrowed from\b|influenced by\b|possibly related to\b|"
    rf"(?:related|connected) to\s(?=\S*[^\x00-\x7f])|(?:probably|perhaps|possibly)\s(?=[^‘]*\S*[^\x00-\x7f]\S* ‘)|"
    rf"(?:\S+ could be |probably |perhaps )?from\s+(?:{SHORT_LANGUAGES}|{LANGUAGES})|"
    rf"(?:=\s*|cf\.\s*|\?\s*|\S+ = )?{SHORT_LANGUAGES}(?=[\s,]|$)|"
    rf"(?:=\s*|cf\.\s*|\?\s*)?(?:{LANGUAGES})\s+(?!(?:village|nickname|man|woman|person|house|"
    rf"language|funeral|boy|girl|music|smithy|clarinet|dance|husband)\b)[^\s‘]+(?=$|\s*[,;‘(<]))",
    re.I,
)
FOREIGN = re.compile(rf"(?:=\s*|cf\.\s*)?(?:{SHORT_LANGUAGES}|(?:{LANGUAGES})\b)")
ABBREVIATION = re.compile(
    r"(?:\b(?:sp|spp|lit|cf|e\.g|i\.e|etc|p|pp|obl|dat|acc|abl|loc|voc|pl|sg|tr|intr|usu|esp|fr|viz|"
    r"Mr|Dr|Ta|Te|Tel|Ka|Ma|Tu|Ko|Kod|Skt|Mar|Hi|Sak|no|vs|opp|text|s\.v|adv|idf|n|a|v|[A-Z])|\.\.)$"
)
# English words that are spelled like Toda ones
LOOKALIKES = frozenset(
    "a am an and any ar as at be by day do e for from go he her his how i if in is it its kin like me"
    " more my nail no not o of off on or our out pan par peg pen per pig pin pit pod poor post pot run"
    " see she so such sun tan that the them then they this to top two up us used was we what when"
    " where which who why with you your".split()
)
NOT_TODA = frozenset("and by for from on or the to with alias alternant".split())
GRAMMAR_WORDS = frozenset(CASES) | {"adv", "emph", "idf", "caus"}
EXAMPLE_OPENING = re.compile(
    r"(?:(?:e\.g\.|i\.e\.|as in|like|as|in|Answer|Ex\.|also|"
    r"in (?:the )?(?:song|story)(?:[- ]?units?)?|in song-unite|in (?:a |the )?phrase)\s*[:,]?\s+)?"
)


@dataclass(frozen=True)
class Vocabulary:
    """The words of both languages, to tell a Toda example from an English explanation."""
    toda: frozenset[str] = frozenset()
    english: frozenset[str] = frozenset()

    @classmethod
    def of(cls, articles: Iterable[tuple[Head, str]]) -> Vocabulary:
        toda, english = set(), set()
        for head, text in articles:
            for form in (head.form, *head.stems, *head.others):
                toda.update(part for part in re.split(r"[\s\-()]+", form) if part)
            # Translations in ‘…’ are English, and so are articles without an example.
            for quotation in re.findall(r"‘([^‘’]*)’", text) or [text]:
                quotation = re.sub(r"\([^()]*\)", " ", quotation)
                english.update(re.findall(r"(?<![^\s(‘])[a-z]+(?![^\s,.;:?!)’])", quotation.lower()))
        english.update({"lit", "viz", "cf", "etc", "esp", "usu", "resp", "contd"})
        return cls(
            frozenset(toda - NOT_TODA), frozenset(english - (toda - LOOKALIKES) | NOT_TODA)
        )

    def surely_toda(self, word: str) -> bool:
        word = re.sub(r"^[\W_]+|[\W_]+$", "", word)
        return bool(re.search(r"[^\x00-\x7f’'–—…]", word)) or any(
            part.isalpha() and part.islower() and part not in self.english
            for part in re.split(r"[-/=]", word)
        )

    def is_toda(self, word: str) -> bool:
        bare = re.sub(r"^[\W_]+|[\W_]+$", "", word)
        return not bare or self.surely_toda(word) or bare in self.toda or bare in GRAMMAR_WORDS


def closing_quote(text: str, opening: int) -> int:
    """The place of the ’ that closes a ‘, with quotations and apostrophes inside it."""
    level = 0
    for place in range(opening, len(text)):
        if text[place] == "‘":
            level += 1
        elif text[place] == "’" and not text[place + 1:place + 2].isalpha():
            level -= 1
            if not level:
                return place
    return len(text) - 1


def example_end(text: str, words: Vocabulary, after_example: bool = False) -> int:
    """Where an example ends that opens a text: Toda words with their translation in ‘…’.

    Zero if the text does not begin with one. “aḍy ‘pot’” is an example, “a depression for keeping
    aḍy ‘pot’” is not.
    """
    opening = EXAMPLE_OPENING.match(text).end()
    quote = text.find("‘")
    if quote <= opening:
        return 0
    run = re.sub(r"\([^()]*\)", " ", text[opening:quote])
    if ";" in run or "," in run.rstrip(" ,") and not all(  # “top, meːl-koy ally ‘top shelf’” begins in English
        re.search(r"[^\x00-\x7f]", part) for part in run.rstrip(" ,").split(",")
    ):
        return 0
    run = run.split()
    if not run or not all(map(words.is_toda, run)) or not any(map(words.surely_toda, run)) and not (
        after_example or len(run) == 1 and run[0].strip("-") in words.toda and run[0].strip("-") not in LOOKALIKES
    ):
        return 0
    return closing_quote(text, quote) + 1


# “(S₁ does not occur)”, “(only in negative, no S₂)”
STEM_REMARK = re.compile(
    r"(?:no|only)\s(?:S\b|S[₁₂]|2nd stem|in negative|negative forms)|S₁ (?:does|and)|"
    r"verbal noun\s(?=\S*[^\x00-\x7f]|\S+,)|translated as positive"
)


def classify(text: str, in_bracket: bool = False) -> str:
    """Is a clause part of the meaning, a remark on the word, or its origin?"""
    if in_bracket and STEM_REMARK.match(text):
        return "note"
    if re.search(r"\bq\.v$", text) or in_bracket and re.match(
        r"\S+ (?:before|when before) (?:a |words? |other |non-)?(?:consonants?|vowels?|beginning)", text
    ):
        return "note"
    if not text or ENGLISH_EQUATION.match(text) or CASE_ALONE.fullmatch(text):
        return "gloss"
    if ORIGIN.match(text) and not text.startswith("< do "):
        return "origin" if in_bracket or not re.match(rf"(?:{LANGUAGES})\b", text) else "gloss"
    doubted = in_bracket and re.match(r"\?\s?(?!verb\b)(?=[^\sA-Z])", text)
    if doubted:
        rest = text[doubted.end():]
        if "‘" in rest or "<" in rest or "suffix" in rest:
            return "note" if "might be" in rest or rest.startswith("=") else "origin"
        if rest.startswith("=") or " " not in rest or all(
            re.search(r"[^\x00-\x7f]", word) for word in rest.split()
        ):
            return "note"
        return "gloss"
    return "note" if NOTE.match(text) else "gloss"


@dataclass
class Clause:
    kind: str       # gloss, note, origin or example
    text: str
    separator: str


def _levels(text: str) -> list[tuple[int, int]]:
    """For every character: how many brackets and how many quotation marks enclose it."""
    levels = []
    brackets = quotes = 0
    for place, char in enumerate(text):
        if char in "([":
            brackets += 1
        elif char == "‘":
            quotes += 1
        levels.append((brackets, quotes))
        if char in ")]":
            brackets = max(0, brackets - 1)
        elif char == "’" and not text[place + 1:place + 2].isalpha():
            quotes = max(0, quotes - 1)
    return levels


def clauses(text: str, words: Vocabulary, in_bracket: bool = False) -> list[Clause]:
    """The clauses of a text with the separator that follows each.

    Only separators outside brackets and quotation marks count, and a comma only where a remark
    or an example begins or ends.
    """
    result: list[Clause] = []

    def kind(piece: str) -> str:
        found = classify(piece, in_bracket)
        follows = bool(result) and result[-1].kind == "example"
        return "example" if found == "gloss" and example_end(piece, words, follows) else found

    levels = _levels(text)
    start = place = 0
    while place < len(text):
        if text[start:place].strip() == "":
            rest = text[start:].lstrip()
            follows = bool(result) and result[-1].kind == "example"
            example = example_end(rest, words, follows) if classify(rest, in_bracket) == "gloss" else 0
            place = max(place, len(text) - len(rest) + example)
            if place >= len(text):
                break
        char = text[place]
        if char in ";.," and levels[place] == (0, 0):
            here, after = text[start:place].strip(), text[place + 1:].lstrip()
            if char == ".":
                boundary = not in_bracket and text[place + 1:place + 2] in {" ", ""} and not (
                    ABBREVIATION.search(here)
                )
            elif char == ",":
                boundary = kind(here) == "example" or kind(after) != "gloss" and not (
                    here.startswith("for ") and after.startswith(("see ", "cf."))
                    or re.fullmatch(SHORT_LANGUAGES, here)
                    or kind(here) == "origin" and FOREIGN.match(after)
                )
            else:
                boundary = True
            if boundary:
                if here:
                    result.append(Clause(kind(here), here, char))
                start = place + 1
        place += 1
    if text[start:].strip():
        result.append(Clause(kind(text[start:].strip()), text[start:].strip(), ""))
    return result


def bracket_places(text: str) -> list[tuple[int, int]]:
    """Places of the brackets that stand outside quotation marks and other brackets."""
    spans, begin = [], None
    for place, (char, level) in enumerate(zip(text, _levels(text))):
        if char == "(" and level == (1, 0):
            begin = place
        elif char == ")" and begin is not None and level[0] == 1:
            # a bracket inside a word, ka(f), is no remark
            if not begin or text[begin - 1] in " ;,.’)-" or text[begin + 1] == "=":
                spans.append((begin, place + 1))
            begin = None
    return spans


@dataclass
class Remarks:
    gloss: str = ""
    notes: list[str] = field(default_factory=list)
    etymology: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)


def take_remarks(text: str, words: Vocabulary = Vocabulary()) -> Remarks:
    """Divide the body of an article into its meaning, remarks, examples, and origin."""
    found = Remarks()
    drawers = {"note": found.notes, "origin": found.etymology, "example": found.examples}

    def sort(text: str, in_bracket: bool) -> str:
        kept = after = ""
        for clause in clauses(text, words, in_bracket):
            if clause.kind == "gloss" and not (clause.text == "etc" and found.examples):
                kept += (after + " " if kept else "") + clause.text
                after = clause.separator
            elif clause.kind != "gloss" and clause.text not in drawers[clause.kind]:
                drawers[clause.kind].append(clause.text)
        return kept

    result, last = "", 0
    for begin, end in bracket_places(text):
        before, inside = text[last:begin], text[begin + 1:end - 1].strip()
        parts = clauses(inside, words, True)
        if inside in WORKS:  # “to trick (TGT)” names who gives this sense
            sense = _last_sense(result + before)
            found.notes.append(f"{sense if '‘' in sense else f'‘{sense}’'}: {inside}")
            result += before.rstrip()
        elif parts and all(part.kind == "example" for part in parts):
            if before.rstrip().endswith("’"):  # it explains the example before it
                result += text[last:end]
            else:  # “half-opened door (poːy ‘mouth’)”: a part of the word
                found.etymology.append(inside)
                result += before
        else:
            kept = sort(inside, True)
            result += before + (f"({kept})" if kept else "")
        last = end
    result, _ = split_citations(tidy(result + text[last:]))
    found.gloss = tidy(sort(result, False))
    whole = re.fullmatch(r"‘([^‘’]+(?:’(?=[a-z])[^‘’]*)*)’", found.gloss)
    if whole:
        found.gloss = whole[1]
    return found


def _last_sense(text: str) -> str:
    """“(boil) breaks” of “(water) springs from ground, (boil) breaks”."""
    text = text.rstrip(" ;,.")
    breaks = [
        place + 1 for place, (char, level) in enumerate(zip(text, _levels(text)))
        if char in ";,." and level == (0, 0) and text[place + 1:place + 2] == " "
    ]
    return text[breaks[-1] if breaks else 0:].strip()


def tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:)])", r"\1", text)
    text = re.sub(r"([,;])\s*(?=[,;])", "", text)
    if text.count(")") > text.count("("):
        text = re.sub(r"\)(?=[^)]*$)", "", text)
    return re.sub(r"^[\s,;:.]+|[\s,;:]+$", "", text)


# ---------------------------------------------------------------- articles

@dataclass
class Article:
    entry: Entry
    head: Head
    text: str                                           # as printed, with its word class
    tags: list[str] = field(default_factory=list)
    body: str = ""                                      # without word class and citations
    gloss: str = ""
    notes: list[str] = field(default_factory=list)
    etymology: list[str] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)      # DEDR numbers that it cites
    invalid: list[str] = field(default_factory=list)
    kind: str = "word"                                  # or stem, case, causative, see
    referred: str = ""                                  # the word that it refers to
    target: Article | None = None                       # and the article of that word
    status: str = "ingested"
    reason: str = ""

    @property
    def key(self) -> str:
        return self.entry.key

    @property
    def form(self) -> str:
        return self.head.form

    @property
    def forms(self) -> list[str]:
        return [self.head.form, *self.head.stems, *self.head.others]


_QUOTED = r"‘[^‘’]*(?:’[a-z][^‘’]*)*’"
_TARGET = rf"(?P<target>(?:[^‘’(),;]|(?<=[^\W\d])\([^\W\d]+\))+?)(?:\s*\((?P<sense>\d)\)|\s*\([^()]*-\))?(?:\s*(?P<quoted>{_QUOTED}))?"
_CASES = "|".join(CASES)
STEM_OF = re.compile(rf"S\s?[2₂]?\s?of\s?{_TARGET}(?:\s*(?:[,;.12]|or\s‘).*)?$")
CASE_OF = re.compile(
    rf"(?:(?:human|non-human)\s+)?(?P<case>{_CASES})\. of (?:the reflexive pronoun )?{_TARGET}"
    rf"\.?(?=\s*(?:[,;(]|$)|\s+or\s+‘)"
)
INNER_CASE_OF = re.compile(rf"\s*\((?P<case>{_CASES})\. of {_TARGET}\)")
CAUSATIVE_OF = re.compile(rf"\s*\((?:med-caus|caus)\. of {_TARGET}\)\s*")
SEE = re.compile(
    rf"(?:^|(?P<before>.*?)[.,;]\s*)(?P<word>see|variant of|same as) (?!Bhaskararao\b|\d){_TARGET}"
    rf"(?P<aux>\s*aux)?(?:, \S+ \S+)?\.?(?P<after>\s*\([^()]*\)\.?)?$"
)
# “see” names a synonym or a related word here, not another form of the same word
NOT_A_FORM = frozenset(
    "p18:e22 p28:e22 p35:e26 p56:e22 p71:e7 p96:e23 p98:e21 p105:e23 p114:e24 p115:e18 p136:e30 p143:e5 "
    "p151:e28 p159:e3 p179:e19 p197:e6 p253:e3 p256:e11".split()
)


def _compact(form: str) -> str:
    return re.sub(r"[\s\-]", "", form)


def _content_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower())) - {"the", "and", "for", "with", "who", "see"}


class Finder:
    """Finds the article of a word that another article names."""

    def __init__(self, articles: Sequence[Article]) -> None:
        self.by_key = {article.key: article for article in articles}
        self.heads: dict[str, list[Article]] = defaultdict(list)
        self.forms: dict[str, list[Article]] = defaultdict(list)
        for article in articles:
            self.heads[_compact(article.form)].append(article)
            for form in article.forms:
                self.forms[_compact(form)].append(article)

    def find(self, article: Article, match: re.Match, *, auxiliary: bool = False) -> list[Article]:
        """The articles that fit best; one, unless the dictionary leaves the choice open."""
        chosen = readings().get(article.key, {}).get("Refers_To")
        if chosen:
            return [self.by_key[f"{SOURCE_ID}:{chosen}"]]
        name, sense = match["target"].strip(), match["sense"]
        found = [
            candidate for candidate in self.heads.get(_compact(name)) or self.forms[_compact(name)]
            if candidate is not article
        ]
        quoted = _content_words(match["quoted"] or "")

        def narrow(fits: Callable[[Article], object]) -> None:
            """Keep the candidates that fit, or all of them if none does."""
            found[:] = [other for other in found if fits(other)] or found

        narrow(lambda other: not sense or other.head.sense == sense)
        narrow(lambda other: _compact(article.form) in map(_compact, other.forms[1:]))
        narrow(lambda other: other.form.endswith("-") == name.endswith("-"))
        narrow(lambda other: ("auxiliary" in other.tags) == auxiliary)
        narrow(lambda other: other.kind == "word")
        if quoted:
            shared = {other.key: len(quoted & _content_words(other.gloss)) for other in found}
            narrow(lambda other: shared[other.key] == max(shared.values()))
            length = {other.key: len(_content_words(other.gloss)) for other in found}
            narrow(lambda other: length[other.key] == min(length.values()))
        narrow(lambda other: set(other.tags) & set(article.tags))
        return found


def find_references(articles: Sequence[Article], words: Vocabulary) -> list[str]:
    """Settle which articles only name a form of another word, and of which.

    Returns the articles whose word has no article of its own.
    """
    finder = Finder(articles)
    alone = []
    for article in articles:
        if article.status != "ingested":
            continue
        body, auxiliary = article.body, False
        if match := STEM_OF.match(body):
            article.kind, article.gloss = "stem", ""
        elif match := CASE_OF.match(body) or INNER_CASE_OF.search(body):
            article.kind = "case"
        elif match := CAUSATIVE_OF.search(body):
            article.kind = "causative"
        elif match := SEE.match(body):
            article.kind, auxiliary = "see", bool(match["aux"])
        else:
            continue
        article.referred = match["target"].strip()
        found = finder.find(article, match, auxiliary=auxiliary)
        if found:
            article.target = found[0]  # a stem that homonyms share is said of the first of them
        else:
            alone.append(f"{article.key}: {article.form} | {body}")
        if article.kind != "stem":
            _keep_the_rest(article, match, words)
    return alone


def _keep_the_rest(article: Article, match: re.Match, words: Vocabulary) -> None:
    """What an article says beyond the word that it refers to: meaning, remarks, examples."""
    label = {"causative": "caus", "see": ""}.get(article.kind) or article.kind == "case" and match["case"]
    if label:
        article.tags.append(label)
    if readings().get(article.key, {}).get("Meaning"):
        return
    if article.kind == "see":
        article.notes = [note for note in article.notes if not note.startswith(match["word"])]
        article.notes.insert(0, f"{match['word']} {article.referred}")
        return
    name = "causative" if article.kind == "causative" else CASES[match["case"]]
    rest = take_remarks((article.body[: match.start()] + article.body[match.end():]).strip(" ,;."), words)
    article.gloss = rest.gloss or (match["quoted"] or "").strip("‘’ ")
    article.notes = [f"{name} of {article.referred}", *rest.notes]
    article.examples, article.etymology = rest.examples, rest.etymology


# ---------------------------------------------------------------- origins

DEDR = re.compile(r"\bDEDR\s+(\d+[a-z]?(?:\s*,\s*\d+[a-z]?)*)(?!\d)", re.I)


def read_dedr_ids(path: Path) -> dict[str, str]:
    identifiers = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            if row and row[0].startswith("d"):
                identifiers.append(row[0][1:])
    result = {identifier.lower(): identifier for identifier in identifiers}
    by_number: dict[str, list[str]] = {}
    for identifier in identifiers:
        match = re.match(r"\d+", identifier)
        if match:
            by_number.setdefault(match.group(), []).append(identifier)
    for number, candidates in by_number.items():
        if len(candidates) == 1:
            result.setdefault(number, candidates[0])
    return result


def dedr_links(text: str, valid: dict[str, str]) -> tuple[list[str], list[str]]:
    """The entries of the DEDR that an article cites, and the numbers that are none."""
    links: list[str] = []
    invalid: list[str] = []
    for match in DEDR.finditer(text):
        for cited in re.findall(r"\d+[a-z]?", match.group(1), re.I):
            number = cited.lower()
            canonical = valid.get(number)
            if not canonical and number.isdigit():
                canonical = valid.get(number.lstrip("0") or "0")
            if not canonical and re.fullmatch(r"\d+[a-z]", number):
                canonical = valid.get(number[:-1])
            if canonical and canonical not in links:
                links.append(canonical)
            elif not canonical and number not in invalid:
                invalid.append(number)
    return links, invalid


@lru_cache
def origins(path: Path = ORIGINS) -> dict[str, list[dict[str, str]]]:
    """What the numbers of an article stand for, where they are not simply its word's origin.

    ``part``: an older word of a compound, in the order of its parts. ``sense``: one of several
    older words that the article joins, with the meaning that belongs to it. ``origin`` and
    ``possible``: the origin and the further possible ones. ``not``: a number of another word.
    """
    result: dict[str, list[dict[str, str]]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result.setdefault(row["Entry_Key"], []).append(row)
    return result


@dataclass(frozen=True)
class Ancestry:
    parameter: str = ""             # the etymon of the word
    parents: str = ""               # the parts of a compound, or further possible origins
    gloss: str = ""                 # what the word means as a descendant of this etymon
    remarks: tuple[str, ...] = ()
    uncertain: bool = False
    number: int = 1                 # the place of the etymon among the numbers of the article


def ancestries(article: Article) -> list[Ancestry]:
    """The older words of an article; several only where it joins words of different origin."""
    rows = origins().get(article.key, [])
    if not rows:
        return [Ancestry(f"d{article.links[0]}" if len(article.links) == 1 else "")]
    remarks = tuple(row["Reason"] for row in rows if row["Reason"])
    # “3040?”: the dictionary itself doubts this origin
    uncertain = any(row["Role"] == "possible" or row["DEDR"].endswith("?") for row in rows)

    def entries(role: str) -> list[str]:
        return [f"d{row['DEDR'].rstrip('?')}" for row in rows if row["Role"] == role]

    if senses := entries("sense"):
        glosses = [row["Meaning"] for row in rows if row["Role"] == "sense"]
        return sorted(
            (
                Ancestry(etymon, gloss=gloss, remarks=remarks, number=article.links.index(etymon[1:]) + 1)
                for etymon, gloss in zip(senses, glosses)
            ),
            key=lambda ancestry: ancestry.number,
        )
    if parts := entries("part"):
        parents = "|".join(f"id:{etymon}" for etymon in parts)
        return [Ancestry(parents=parents, remarks=remarks, uncertain=uncertain)]
    further = "|".join(f"id:{etymon}" for etymon in entries("possible"))
    return [Ancestry("".join(entries("origin")), further, remarks=remarks, uncertain=uncertain)]


# ---------------------------------------------------------------- rows

_WORK = "|".join(map(re.escape, sorted(WORKS, key=len, reverse=True)))
_PAGED_WORK = "|".join(re.escape(work) for work in WORKS if work not in {"DEDR", "DED"})


def _cited_form(cited: re.Match) -> str:
    """“TGT 90 (ït fok)” is “Emeneau 1984, p. 90: ït fok”."""
    page = "" if cited["work"].startswith("DED") else ", p."
    return f"{WORKS[cited['work']]}{page} {cited['pages']}: {cited['form']}"


def write_out(remark: str) -> str:
    """Spell out the abbreviations of a remark."""
    remark = re.sub(r"^=\s*", "= ", remark)
    remark = re.sub(r"^\?\s*", "perhaps ", remark)
    remark = re.sub(rf"^viz\. (?={_WORK})", "", remark)
    remark = CITED_FORM.sub(_cited_form, remark)
    remark = re.sub(
        rf"\b({_PAGED_WORK})(?:[\s:,]+(?=(\d)|([^\s\d(;,]))|(?=[;,)]|$))",
        lambda work: WORKS[work[1]] + (", p. " if work[2] else ": " if work[3] else ""), remark,
    )
    remark = re.sub(r"\bsee (?=\d{2,4}[a-z]?\b)", "see DEDR ", remark)
    return write_out_grammar(remark)


STEMS = (
    ("no S₁/S₂ difference", "no difference between first and second stem"),
    ("S₁ and S₂ are same", "first and second stem are the same"),
    ("no S₂", "no second stem"), ("only 2nd stem", "only the second stem"), ("S₂-s", "second stem + -s"),
    ("negative S₁+-o", "negative first stem + -o"), ("S₁", "the first stem"), ("S₂", "the second stem"),
)


def write_out_grammar(text: str) -> str:
    """“obl. of X (after S₂)” is “oblique of X (after the second stem)”."""
    text = re.sub(
        rf"(?<!\w)({_CASES})\.(?=[\s)]|$)", lambda match: CASES[match[1]], text
    )
    text = re.sub(r"(?<=\S)\s?=(?=(?:dative|oblique|accusative)\b)", " = ", text)
    for short, long in STEMS:
        text = text.replace(short, long)
    return re.sub(r"\bS\b(?=[\s),;]|$)", "the stem", text)


def _is_citation(remark: str) -> bool:
    return not re.sub(r"[\s,;:.]+", "", CITATION.sub("", remark)) or remark in WORKS


def printed_origin(text: str) -> str:
    """An origin in the words of the dictionary; what it only compares gets “cf.”."""
    text = re.sub(r"(?<=\d)(?=(?:Ta|Ma|Ka|Te|Ko)\.)", " ", text)     # “1606Ta.cī”
    text = re.sub(r"\b(Ta|Ma|Ka|Te|Ko|Skt)\.(?=\w)", r"\1. ", text)
    text = re.sub(r"(?<=\w)<\s", " < ", text)
    if FOREIGN_WORD.match(text):
        text = f"cf. {text}"
    text = re.sub(r"\b(or with|or) (?=\d{1,4}[a-z]?\s)", r"\1 DEDR ", write_out(text))
    if re.match(r"(?:Influenced|Borrowed|From|Probably|Perhaps|Possibly|Also|Cf)\b", text):
        text = text[0].lower() + text[1:]
    return text


FOREIGN_WORD = re.compile(rf"(?:{SHORT_LANGUAGES}|(?:{LANGUAGES})\b)")
LOAN = re.compile(
    rf"(?:<|\bfrom\b|borrow)\s*(?:[^;<]*?\s)?(?:{SHORT_LANGUAGES[:-2]}|{LANGUAGES})\b|\bborrowing\b", re.I
)
DOUBT = re.compile(r"\?|\b(?:probably|perhaps|possibly|maybe|could|might|said to be)\b", re.I)


def loan_tags(etymology: Iterable[str]) -> list[str]:
    """“< Ta.” names the source of a loan, “< tam-dam” an older form of the Toda word."""
    tags = []
    for text in etymology:
        if LOAN.search(text):
            tags += ["loanword", *(["uncertain"] if DOUBT.search(text) else [])]
    return tags


def source_of(article: Article) -> str:
    entry = article.entry
    return ";".join((
        f"{SOURCE_ID}[p. {entry.printed_page}, entry {entry.ordinal}]", *references(article.text),
    ))


def notes_of(article: Article) -> str:
    remarks = [write_out(note) for note in article.notes if not _is_citation(note)]
    examples = [
        re.sub(r"^(?:e\.g\.|as in|as|in song-unit:|in:?|i\.e\.|also)[:,]?\s+", "", text)
        for text in article.examples
    ]
    if examples:
        remarks.append(f"Example{'s' if len(examples) > 1 else ''}: {'; '.join(examples)}")
    return "; ".join(dict.fromkeys(remarks))


# “suff. of the locative case”, “excl. of surprise”: the word class belongs to the meaning
CLASS_NAMES = (
    ("suffix", "suffix", r"(?:of|forming|used as)\b"), ("auxiliary", "auxiliary", r"(?:of|with)\b"),
    ("interj", "exclamation", r"(?:of|when)\b"), ("proper-noun", "name", r"of\b"),
)


def written_meaning(article: Article) -> str:
    """The meaning of an article, or of the word that it refers to, in full words."""
    seen: set[str] = set()
    while not article.gloss and article.target and article.key not in seen:
        seen.add(article.key)
        article = article.target
    gloss = write_out_grammar(article.gloss)
    for tag, name, opening in CLASS_NAMES:
        if tag in article.tags and re.match(opening, gloss):
            return f"{name} {gloss}"
    return gloss


def rich_row(
    parameter: str,
    form: str,
    gloss: str,
    source: str,
    *,
    notes: str = "",
    etymology: str = "",
    entry_key: str = "",
    variant_of_key: str = "",
    derivation_parent_keys: str = "",
    tags: Iterable[str] = (),
) -> list[str]:
    return [
        LANGUAGE_ID, parameter, form, gloss, "", "", notes, source, "", etymology,
        entry_key, variant_of_key, "", derivation_parent_keys, " ".join(dict.fromkeys(tags)),
    ]


EXAMPLE_OF_USE = re.compile(r"(?:e\.g\.|as in|in)\s")


def read_articles(
    entries: Sequence[Entry], valid_dedr: dict[str, str]
) -> tuple[list[Article], Vocabulary]:
    texts = [(read_head(head), article) for head, article in map(read_entry, entries)]
    words = Vocabulary.of(texts)
    articles = []
    for entry, (head, text) in zip(entries, texts):
        article = Article(entry, head, text)
        tags, rest = split_label(head.label + text)
        article.tags = list(tags)
        body, run = split_citations(rest)
        if sense := re.match(r"\(([1-9])\)\s*", body):
            head.sense, body = sense[1], body[sense.end():]
        article.body = body
        remarks = take_remarks(body, words)
        article.gloss, article.examples = remarks.gloss, remarks.examples
        if article.examples and re.fullmatch(r"(?:in songs?(?:[- ]units?)?)?", article.gloss):
            # “in: mas foːr- ‘to be delivered’” says what the word means only by its example
            article.gloss = ": ".join(filter(None, (article.gloss, "; ".join(article.examples))))
            article.examples = []
        cited = [found for found in CITED_FORM.finditer(run) if len(found["form"]) > 1]  # not 1278(a)
        others = [found["form"] for found in cited if found["form"].startswith("or with ")]
        article.notes = [
            *head.notes, *remarks.notes, *(found[0] for found in cited if found["form"] not in others),
        ]
        article.etymology = [*head.etymology, *remarks.etymology, *others]
        for remark in filter(EXAMPLE_OF_USE.match, remarks.etymology):  # “ten (in aṟoθ ‘sixty’)”
            article.etymology.remove(remark)
            article.examples.append(remark)
        by_hand = readings().get(entry.key, {})
        if by_hand.get("Meaning"):
            article.gloss, article.examples = by_hand["Meaning"], []
            article.notes = [by_hand["Notes"]] if by_hand["Notes"] else []
            article.etymology = [by_hand["Etymology"]] if by_hand["Etymology"] else []
        if case := re.search(rf"\s*\(({_CASES}|emph)\.\)$", article.gloss):  # “to the west (dat.)”
            article.tags.append(case[1])
            article.gloss = article.gloss[: case.start()]
        article.links, article.invalid = dedr_links(text, valid_dedr)
        if "�" in head.form:
            article.status = "corrupt"
            article.reason = "replacement characters in printed head extraction"
        articles.append(article)
    return articles, words


def variant_key(article: Article, form: str) -> str:
    """The key of the row that holds another printed form of the word of an article."""
    forms = [_compact(other) for other in article.forms[1:]]
    return f"{article.key}:variant:{forms.index(_compact(form)) + 1}"


def settle_rows(articles: Sequence[Article]) -> dict[str, str]:
    """Articles that say no more than another one get no row; returns the row that holds them."""
    held: dict[str, str] = {}
    for article in articles:
        target = article.target
        if article.status != "ingested" or article.kind not in {"stem", "see"} or not target:
            continue
        if article.key[len(SOURCE_ID) + 1:] in NOT_A_FORM:
            continue
        same = article.form == target.form
        if same or _compact(article.form) in map(_compact, target.forms[1:]):
            held[article.key] = target.key if same else variant_key(target, article.form)
            article.status = "second stem" if article.kind == "stem" else "other form"
            article.reason = f"stands in the row {held[article.key]}"
    return held


def build_rows(
    entries: Sequence[Entry], valid_dedr: dict[str, str]
) -> tuple[list[list[str]], list[dict[str, str]], dict[str, str]]:
    """The rows of the word list, the audit, and the articles that stand in the row of another."""
    articles, words = read_articles(entries, valid_dedr)
    find_references(articles, words)
    held = settle_rows(articles)
    rows: list[list[str]] = []
    for article in articles:
        if article.status != "ingested":
            continue
        gloss, source, notes = written_meaning(article), source_of(article), notes_of(article)
        etymology = [printed_origin(text) for text in article.etymology]
        tags = [*article.tags, *loan_tags(etymology)]
        target = article.target
        is_form = bool(target) and article.kind in {"stem", "case", "see"} and (
            article.key[len(SOURCE_ID) + 1:] not in NOT_A_FORM
        )
        if article.kind == "stem" and not target:
            notes = f"second stem of {article.referred}, which has no article of its own"
        if is_form:
            parent = held.get(target.key, target.key)
            if article.kind == "stem":
                etymology = [f"Second stem of {target.form}"]
            rows.append(rich_row(
                "", article.form, gloss, source, notes=notes, etymology="; ".join(etymology),
                entry_key=article.key, variant_of_key=parent, derivation_parent_keys=parent,
                tags=[*(tag for tag in target.tags if tag not in CASES), *tags, "variant"],
            ))
        else:
            for place, ancestry in enumerate(ancestries(article)):
                cited = article.links and (
                    "Bhaskararao and Kobayashi cite DEDR " + ", ".join(article.links)
                )
                parents = ancestry.parents
                if article.kind == "causative" and target and not ancestry.parameter:
                    parents = held.get(target.key, target.key)
                doubt = ["uncertain"] if ancestry.uncertain or article.head.uncertain else []
                rows.append(rich_row(
                    ancestry.parameter, article.form, ancestry.gloss or gloss, source, notes=notes,
                    etymology="; ".join(filter(None, (*etymology, cited, *ancestry.remarks))),
                    entry_key=f"{article.key}:link:{ancestry.number}" if place else article.key,
                    derivation_parent_keys=parents, tags=[*tags, *doubt],
                ))
        noun = "noun" in article.tags
        for form in article.forms[1:]:
            relation, case = "Other form", []
            if form in article.head.stems:  # “twïːṭm (twïːḍt-) n.”: a noun has an oblique stem
                relation, case = ("Oblique stem", ["obl"]) if noun else ("Second stem", [])
            rows.append(rich_row(
                "", form, gloss, source, etymology=f"{relation} of {article.form}",
                entry_key=variant_key(article, form), variant_of_key=article.key,
                derivation_parent_keys=article.key, tags=[*article.tags, *case, "variant"],
            ))
    return rows, [audit_record(article) for article in articles], held


def audit_record(article: Article) -> dict[str, str]:
    entry = article.entry
    return {
        "Status": article.status,
        "Reason": article.reason,
        "Entry_Key": entry.key,
        "PDF_Page": str(entry.pdf_page),
        "Printed_Page": str(entry.printed_page),
        "Printed_Head": entry.head,
        "Form": article.form,
        "Variants": "|".join(article.forms[1:]),
        "Sense": article.head.sense,
        "Definition": written_meaning(article),
        "Tags": " ".join(dict.fromkeys(article.tags)),
        "References": "|".join(references(article.text)),
        "DEDR_IDs": "|".join(article.links),
        "Unresolved_DEDR_IDs": "|".join(article.invalid),
        "Refers_To": article.target.key if article.target else "",
        "Raw_Entry": entry.text,
    }


# ---------------------------------------------------------------- files

def entries_from_audit(path: Path = DEFAULT_AUDIT) -> list[Entry]:
    """The articles with the text of the PDF that the audit keeps."""
    with path.open(encoding="utf-8", newline="") as stream:
        return [
            Entry(
                int(row["PDF_Page"]), int(row["Printed_Page"]),
                int(row["Entry_Key"].rsplit(":e", 1)[1]), row["Printed_Head"], [row["Raw_Entry"]],
            )
            for row in csv.DictReader(stream)
        ]


def write_csv(path: Path, rows: Sequence[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read the Toda dictionary into the word list.")
    parser.add_argument("pdf", type=Path, nargs="?")
    parser.add_argument(
        "--from-audit", action="store_true",
        help="read the text that the audit keeps; needs no PDF",
    )
    parser.add_argument("--xml", type=Path, help="reuse a previously extracted txtwrite XML file")
    parser.add_argument("--dedr-params", type=Path, default=DATA_ROOT / "data/dedr/params.csv")
    parser.add_argument("--output", type=Path, default=DEFAULT_INSTALL)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args(argv)

    if args.from_audit:
        entries = entries_from_audit(args.audit)
    elif args.xml:
        entries = extract_entries(args.xml)
    elif args.pdf:
        with tempfile.TemporaryDirectory(prefix="toda-dictionary-") as directory:
            xml_path = Path(directory) / "dictionary.xml"
            extract_xml(args.pdf, xml_path)
            entries = extract_entries(xml_path)
    else:
        parser.error("give the PDF, --xml, or --from-audit")
    rows, audit, held = build_rows(entries, read_dedr_ids(args.dedr_params))
    write_csv(args.output, rows)
    write_csv(args.audit, [list(audit[0]), *(list(row.values()) for row in audit)])
    print(
        f"wrote {len(rows)} rows from {len(entries)} articles; {len(held)} articles only name a "
        "form that stands in the row of another"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
