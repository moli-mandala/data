"""The passages that the dictionary cites, one line for each: which row, which text, where, and what the passage shows.

    … shoulder Vin iii.14, 78; J v.26 (=khandha C.)      Vin iii.14, Vin iii.78 and J v.26 for the word itself
    aor. {vedi} D i.9                                     D i.9 for the row of vedi
    {-dhamma} the law of … Dh 12; S i.33 (paññā˚)         role "compound": the passage has a compound or phrase with the word
    [fr. ava, cp. Divy 23]; (=gata PvA 64)                role "comparison": the passage is about another word, or Sanskrit
    *Pura base of … purato purato Vin ii.213              role "form": no text has a word with an asterisk, only forms made from it

``texts.csv`` lists the texts with the book's abbreviations; ALIASES are other spellings of these in the articles.
Translations and modern studies are left out, and so are "sq.", "foll." and the numbers of notes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from labels import ENDINGS, whole
from markup import BOOK, LETTER, MODERN, NUMBER, REF, VOLUME, closing_any
from model import Article

FIELDS = ["Entry_Key", "Siglum", "Locator", "Role"]
WORD, COMPOUND, COMPARISON, FORM = "", "compound", "comparison", "form"
IBID = "ibid."
RAISED = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
MISREAD = str.maketrans("jy", "iv")                       # "yi. 21" for vi. 21
ALIASES = {
    "Nd^1^": "Nd¹", "Nd^2^": "Nd²", "Nd^a^": "Nd²", "Nidd I": "Nd¹", "Davs": "Dāvs", "Dhp": "Dh", "Snp": "Sn", "Vīsm": "Vism", "Visin": "Vism", "Vibh": "Vbh",
    "VbA": "VbhA", "Asl": "DhsA", "DhS": "Dhs", "Milo": "Miln", "Mil": "Miln", "Milm": "Miln", "Mbhv": "Mhbv", "Mbvs": "Mhbv", "Shhp": "Sdhp",
    "Sdhf": "Sdhp", "Saddh": "Sdhp", "Saddhammop": "Sdhp", "Netti": "Nett", "Tikap": "Tikp", "Sum": "DA", "Vva": "VvA", "Pva": "PvA", "Dha": "DhA", "Dhā": "DhA",
    "Kv": "Kvu", "Vtn": "Vin", "Ja": "J", "Mvyutp": "Mvyut", "Mbh": "MBh", "Np. J": "J",
}
MODERN_BOOKS = {"KS", "Dial", "Vin Texts", "Vin T", "Cpd", "JA", "Matt", "Exod", "Josh", "Md", "Dp"}
CHAPTERS = {"Mhvs", "MBh", "Halāyudha", "RV", "Manu", "Anvs"}     # "Mhvs 5, 37": chapter and verse

TOKEN = re.compile(rf"""(?P<modern>{MODERN})|(?P<book>(?<![\w.˚-]){BOOK})(?=\W|\d)\.?|(?P<volume>{VOLUME})|(?P<note>\b(?:nn?\.|note|§)\s*\d*)
    |(?P<number>(?:\bpp?\.\s*)?(?<!\^){NUMBER})|(?P<open>[(\[])|(?P<stop>;)|(?P<compared>\bcp\.)
    |(?P<link>\b(?:and|also|etc\.?|passim|sqq?\.?|ff?\.|foll\.|do\.|id\.|is|both|ibid\.|ib\.))|(?P<word>[{LETTER}]+)|(?P<other>.)""", re.X | re.S)


@dataclass
class Passage:
    siglum: str
    locator: str
    role: str


def siglum(printed: str) -> str:
    """The abbreviation as in texts.csv: "Sn A" → SnA, "Lal. Vist" → Lal. V."""
    text = re.sub(r"\s+", " ", printed.strip(" ."))
    if text in ALIASES:
        return ALIASES[text]
    if re.match(r"(?:Sp\. )?Av\.? ?[ŚS]$", text):
        return "Av. Ś."
    if re.match(r"Lal\.? ?V", text):
        return "Lal. V."
    if re.match(r"M\.? ?Vastu$", text):
        return "M Vastu"
    return re.sub(r" A$", "A", text).rstrip(".")


def plain(number: str) -> str:
    """Raised numbers as such: 50^15^ → 50¹⁵."""
    text = re.sub(r"\s?\^([^^]*)\^", lambda m: re.sub(r"[⟨⟩\s]", "", m.group(1)).translate(RAISED), number)
    return re.sub(r"\s?[-–]\s?", "-", re.sub(r"\s+", " ", text)).strip()


def passages(run: str, head: str = "", sanskrit: set[str] = frozenset(), role: str = WORD) -> list[Passage]:
    """A run of references, "Vin iii.14, 78; Th 1, 23 (=x ThA 3)", passage by passage; ``head`` is the headword."""
    out: list[Passage] = []
    book = volume = chapter = ""
    compared, loose, index = False, False, 0
    while found := TOKEN.match(run, index):
        kind, text, index = found.lastgroup, found.group(found.lastgroup), found.end()
        if kind in ("book", "volume", "word"):
            loose = kind == "word"                                            # "S Index 870", "explained as a 5 fold"
        if kind == "modern" or kind == "book" and siglum(text) in MODERN_BOOKS:
            book = ""
        elif kind == "book":
            book, volume, chapter = siglum(text), "", ""
            if text.startswith("Sv"):                                         # "Sv.64" for "S v.64"
                book, volume = "S", "v"
        elif kind == "volume" and book:
            volume, chapter = re.sub("^l$", "i", text.strip("⟨⟩. ").translate(MISREAD)), ""
            if book == "Th":
                book, volume = {"i": "Th 1", "ii": "Th 2"}.get(volume, "Th"), ""
            elif book == "Nd" and volume in ("i", "ii"):
                book, volume = {"i": "Nd¹", "ii": "Nd²"}[volume], ""
            elif not re.match(r"\s*(?:pp?\.\s*)?\d", run[index:]):            # "J vi.": a whole volume
                out.append(Passage(book, volume, role))
        elif kind == "open":
            close = closing_any(run, found.start())
            if close < 0:
                continue
            inside, index = run[found.end():close - 1], close
            if out and out[-1].role == WORD and _of_compound(FIRST.split(inside)[0], head, out):
                out[-1].role = COMPOUND
            if FIRST.search(inside):
                out += passages(inside, head, sanskrit, COMPARISON if text == "[" or OTHER_WORD.search(inside) else role)
        elif kind == "stop":
            compared, chapter = False, ""
        elif kind == "compared":
            compared = True
        elif kind == "number" and book and not loose:
            number = plain(text)
            if book in ("Th", "Th 1", "Th 2") and number in ("1", "2") and re.match(r"\s*,\s*\d", run[index:]):
                book = f"Th {number}"
                continue
            if book in CHAPTERS and not volume and not chapter and re.match(r"\s*,\s*\d", run[index:]):
                chapter = number
                continue
            if book == "Ap" and volume == "v":                                # "ThA 72 (Ap. v. 46)": the verse
                volume, number = "", f"v. {number}"
            place = f"{chapter}, {number}" if chapter else f"{volume}.{number}" if volume and not number.startswith("p") else f"{volume} {number}".strip()
            out.append(Passage(book, place, COMPARISON if compared or book in sanskrit else role))
    return out


OTHER_WORD = re.compile(r"^\s*(?:≈|[Cc]p\.|[Oo]pp|for\b|expl|interpreted)|=")
FIRST = re.compile(rf"(?<![\w.˚-]){BOOK}\W")


def _of_compound(remark: str, head: str, before: list[Passage]) -> bool:
    """Whether "(vasa˚)" or "(id.)" after a passage names a compound of the headword; "kh˚" is khajjati itself."""
    if re.match(r"\s*id\.", remark):
        return len(before) > 1 and before[-2].role == COMPOUND
    words = [word for word in remark.split("=")[0].split()[:3] if "˚" in word]
    return any(not _short(word.strip("({[]}),;.:"), head) for word in words)


def _short(word: str, head: str) -> bool:
    """Whether "kh˚", "o." or "˚ŋ" stands for the headword or a case of it; "a˚" is its negative."""
    if word[-1:] in "˚.":
        return len(word) > 1 and head.startswith(word[:-1]) and word not in ("a˚", "an˚")
    return word[:1] == "˚" and word[1:] in ENDINGS


# ---------------------------------------------------------------- the row that a run of references belongs to

MARK = re.compile(rf"""(?P<ref>{REF})|(?P<ibid>\b[Ii]b(?:id)?\.)|(?P<bold>\{{[^{{}}{REF}]*\}})
    |(?P<part>(?<![{LETTER}˚'-])(?:˚[{LETTER}]+|[{LETTER}'-]{{2,}}˚)|\((?:an?|[{LETTER}'-]{{2,}})˚\)|\(˚[{LETTER}]+\))
    |(?P<open>[(\[])|(?P<close>[)\]])
    |(?P<reset>¶|\s—\s|(?<=[;.){REF}])\s*\(?\d\.\s|(?<=[){REF}])\.\s+(?=[A-ZĀĪŪṬḌÑ]|to\s)|;\s(?=(?:grd|ger|aor|fut|ppr?|inf|pot
    |Pot|imper|Caus|Pass|pl|f|nt)\.))
    |(?P<word>[{LETTER}'-]+)|(?P<other>.)""", re.X | re.S)


def owners(article: Article, rows) -> list[tuple[str, str, str]]:
    """(Entry_Key, role, references) for each run of references of an article, in their order; "ibid." stands for itself."""
    runs = iter(article.references)
    before = len(article.references) - article.rest.count(REF)
    out = [(article.key, COMPARISON if _in_brackets(article.text, index) else WORD, next(runs)) for index in range(before)]
    owner, role, stack, compounds, last = article.key, WORD, [], False, 0
    text = article.rest
    for found in MARK.finditer(text):
        kind = found.lastgroup
        if kind == "ref":
            inside = stack[-1] if stack else None
            compared = any(sign == "[" for sign, *_ in stack) or inside is not None and bool(OTHER_WORD.search(text[inside[1]:found.start()])) \
                or bool(re.search(r"\b(?:[Cc]p|[Oo]pp)\.\s[^;.—()]*$", text[last:found.start()]))
            out.append((owner, COMPARISON if compared else role, next(runs)))
            last = found.end()
        elif kind == "ibid":
            out.append((owner, COMPARISON if any(sign == "[" for sign, *_ in stack) else role, IBID))
        elif kind == "open":
            stack.append((found.group(0), found.end(), owner, role))
        elif kind == "close" and stack:
            _, _, owner, role = stack.pop()
        elif kind == "reset" and not stack:
            if "¶" in found.group(0):
                compounds = bool(re.match(r"\s*\{?[-˚(]", text[found.end():]))
            owner, role, last = article.key, COMPOUND if compounds else WORD, found.end()
        elif kind == "word":
            word = found.group(0)
            if len(article.head) > 3 and word.endswith(article.head) and word != article.head:
                owner, role = article.key, COMPOUND
        elif kind in ("bold", "part"):
            owner, role = _row(article, rows, found.group(0).strip("{}()").strip(), compounds)
    return out


def _in_brackets(text: str, index: int) -> bool:
    """Whether the run of references number ``index`` stands inside square brackets."""
    end = [found.start() for found in re.finditer(REF, text)][index]
    return text[:end].count("[") > text[:end].count("]")


def _row(article: Article, rows, printed: str, compounds: bool) -> tuple[str, str]:
    """The row of a word in bold type inside an article; a compound or phrase counts for the headword."""
    if not compounds:
        for word, _ in whole(article.head, printed, True) or [(printed, "")]:
            if word == article.head:
                return article.key, WORD
            if row := rows.taken.get((article.key, word)):
                return row["Entry_Key"], WORD
            if key := rows.elsewhere.get((article.key, word)):
                return key, WORD
        stem = re.sub(r"(?:[aāeo]ti|[aāiīuūo]|nt)$", "", article.head)
        if _short(printed, article.head) or len(stem) > 2 and re.search(rf"(?<![{LETTER}'˚-]){re.escape(stem)}[{LETTER}]{{0,4}}(?![{LETTER}'˚-])", printed):
            return article.key, WORD                                          # {aŋse karoti} under aŋsa, {marū} under maru
        if " " in printed and any(_short(word, article.head) for word in printed.split() if word[-1] == "."):
            return article.key, WORD                                          # {jāti sañjāti o. nibbatti} under okkanti
    return article.key, COMPOUND


def table(rows, sanskrit: set[str]) -> list[dict[str, str]]:
    """The lines of citations.csv.gz, each passage of a row once, as an example of the word itself if it is one."""
    known, out = {row["Entry_Key"] for row in rows.forms}, {}
    for article in rows.book.articles:
        if article.key not in known:
            continue
        before: list[Passage] = []
        for key, role, run in owners(article, rows):
            if key not in known:
                key, role = article.key, COMPOUND
            found = [Passage(one.siglum, one.locator, role) for one in before[-1:]] if run == IBID else passages(run, article.head, sanskrit, role)
            before = found or before
            for passage in found:
                place = key, passage.siglum, passage.locator
                if place not in out or passage.role == WORD:
                    out[place] = passage.role
    order = {row["Entry_Key"]: index for index, row in enumerate(rows.forms)}
    starred = {row["Entry_Key"] for row in rows.forms if row["Form"].startswith("*")}
    lines = [dict(zip(FIELDS, (*place, FORM if role == WORD and place[0] in starred else role))) for place, role in out.items()]
    return sorted(lines, key=lambda line: order[line["Entry_Key"]])
