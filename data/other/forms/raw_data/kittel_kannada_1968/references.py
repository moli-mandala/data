"""Kittel's abbreviations: the works he quotes, the languages he compares, and the words that a reference names."""

from __future__ import annotations

import csv
import re
from pathlib import Path

from markup import KANNADA, KN, depths

LANGUAGES = {
    "T": "Tamil",
    "M": "Malayalam",
    "Te": "Telugu",
    "Tu": "Tulu",
    "Tuḷu": "Tulu",
    "Br": "Telugu",                                              # C. P. Brown's Telugu dictionary
    "Ko": "Kodagu",
    "Mhr": "Marathi",
    "H": "Hindustani",
    "Sk": "Sanskrit",
    "E": "English",
    "Port": "Portuguese",
    "Portuguese": "Portuguese",
    "Ar": "Arabic",
    "Pers": "Persian",
}
# the labels for where a word is used; "C." (common to all) and "Mḍb." (mostly manuscripts of Mūḍabidare) are read but not used
REGIONS = ("My", "C", "S. Mhr", "Bḍ", "Mg", "Mḍb")

with (Path(__file__).resolve().parent / "abbreviations.tsv").open(encoding="utf-8", newline="") as _handle:
    _TABLE = list(csv.DictReader(_handle, delimiter="\t", quoting=csv.QUOTE_NONE))
KINDS = {row["Siglum"]: row["Kind"] for row in _TABLE}           # {"Bp.": "text", "T.": "language", "My.": "region", …}
MISPRINTS = {form: row["Siglum"] for row in _TABLE for form in row["Also_Printed"].split("; ") if form}
WORKS = [sign[:-1] for sign, kind in KINDS.items() if sign.endswith(".") and kind != "label"] + ["Cm", "MS", "Prv", "Prvs"]
OTHER_WORKS = "|".join(
    [
        re.escape(form) + (r"(?= ?(?:\d|[IVX]+\b))" if len(form) < 4 else r"(?!\w)")
        for form in sorted(MISPRINTS, key=len, reverse=True)
    ]
    + [rf"{sign}(?!\w)" for sign, kind in KINDS.items() if sign[-1].isalpha()]
    + [r"Manu(?!\w)", "gītārtha", r"Madras\. 1867"]
)
WORK = "(?:%s)" % "|".join(sorted((re.escape(work).replace(r"\ ", r"\s?") for work in WORKS), key=len, reverse=True))
REFERENCE = re.compile(
    rf"(?!P\. ?ps?\b){WORK}\.(?=[\s\d,;.):?!-]|$)|{WORK}(?=[\s,;)]*(?:\d|$))|(?:{OTHER_WORKS})(?=\W|$)"
)
# a book that quotes or explains the word, not only a region where it is used or a sister language
AUTHORITY = re.compile(
    r"(?<![^\W\d_])(?:%s)(?:\.|(?=[\s,;)]*\d))|(?:%s)"
    % ("|".join(re.escape(work) for work in WORKS if work not in LANGUAGES and work not in REGIONS), OTHER_WORKS)
)
# an abbreviation that stands inside a sentence is a reference only with a number
NUMBERED = re.compile(rf"{WORK}\.?\s+(?:[IVX]+,\s*)?\d|R\.\s*$|R\.\s*[;,]")
# what can follow it: verse numbers, "va." (vacana, a prose passage), "and 7" …
CONTINUED = re.compile(
    r"\s*(?:,|;|:|\.|&|–|-|\d+(?:\s?[ab])?\b|\d+[a-z]?\b|[IVX]+\b|[AB]\b(?=[,\s\d])|v\.|va\.?(?=\W|$)|seq\.?|sum\.?|pallavi"
    r"|Cm\.?|MSS?\.?|Mḍb\.|in(?=\s*(?:[^a-z\s]|w\. v|(?:one|two|three|some|other|both|its v|a MS|the MSS?)\b))|one|two|twice|o\. ?rs?\.|p\."
    r"|and(?=\s*(?:\d|[A-ZŚ]))|sic !|etc\.(?=\s*[),;]))"
)


def skip_references(text: str, at: int, outside: bool) -> int:
    """The end of the references that begin at ``at``, or ``at`` if there is none.

    ``outside`` parentheses a number with a stop or comma can also open the next sense.
    """
    found = REFERENCE.match(text, at)
    if not found:
        return at
    end = found.end()
    while True:
        if outside and re.match(rf"\.?\s+\d{{1,2}}[,.]\s+(?=[a-z=({KN}-])|\.\s*(?![\s\d,;IVX])", text[end:]):
            return end
        found = REFERENCE.match(text, end) or CONTINUED.match(text, end)
        if found and found.end() > end:
            end = found.end()
            continue
        space = re.match(r"\s+", text[end:])
        if not (space and REFERENCE.match(text, end + space.end())):
            return end
        end += space.end()


WORD = re.compile(rf"\s*[-–]?\s*({KANNADA}+(?:(?:\s|-){KANNADA}+){{0,2}})(?:\s*(?:-\s*)?(\d{{1,2}})(?!\d))?")
# "ಕರಿಸು 1, No. 2" is the second meaning of the word, "Nos. 1 & 3" and "Nos. 2-4" are several
SENSE = re.compile(r"[\s.,]*(?:Nos?|Mos)\.?\s*(\d{1,2}(?:\s*(?:&|and|or|-|–)\s*\d{1,2}|,\s*\d{1,2}(?![,.]?\s+[a-z=(]))*)(?!\d)")
BETWEEN = re.compile(
    r"\s*(?:,|/|&|;|\bor(?: of)?\b|\band\b|\ba\b|\bthe\b|\bperhaps\b|\bprobably\b|\d\s*(?=-))\s*"
)


def senses_named(numbers: str) -> list[int]:
    """ "1 & 3" gives [1, 3], "2-4" gives [2, 3, 4]."""
    out: list[int] = []
    for first, last in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", numbers):
        out += range(int(first), int(last or first) + 1)
    return out


def named(reference: str) -> tuple[list[list], bool]:
    """The words that a reference names, each with its homonym number and the meanings that are meant, and whether it is
    marked as doubtful.

    "ಆಡು 1, Śmd. 250" gives [["ಆಡು", "1", []]]; "ಮಡಗು or ಮಡುಗು ?" gives two words and a doubt. A quotation gives nothing.
    """
    reference = reference.strip()
    parts = re.split(r"[,;/&]|\bor\b|\band\b|\d", reference)
    if any(len(re.findall(f"{KANNADA}+", part)) > 3 for part in parts):
        return [], False
    out: list[list] = []
    at, doubtful = 0, False
    while at < len(reference):
        word = WORD.match(reference, at)
        if word:
            hyphen = "-" if re.match(r"\s*[-–]", word[0]) else ""
            open_end = re.match(r"-(?=\s*(?:[,.;&]|$|or\b|and\b))", reference[word.end() :])
            out.append([hyphen + re.sub(r"\s+", " ", word[1]).strip() + "-" * bool(open_end), word[2] or "", []])
            at = word.end() + (open_end.end() if open_end else 0)
            continue
        sense = SENSE.match(reference, at)
        if sense and out:
            out[-1][2] = senses_named(sense[1])
            at = sense.end()
            continue
        doubt = re.match(r"\s*\?", reference[at:])
        if doubt:
            doubtful = True
            at += doubt.end()
            continue
        between = BETWEEN.match(reference, at)
        if not between or between.end() == at:
            break
        at = between.end()
    return out, doubtful or "?" in reference[at : at + 3]


# ---------------------------------------------------------------------------------------------- the texts that are cited

QUOTED = ("text", "grammar", "glossary", "book", "dictionary", "person")       # what the table calls the works
_SIGLA = {re.sub(r"[\s.,:]", "", form): sign for form, sign in [*zip(KINDS, KINDS), ("Prvs.", "Prv."), *MISPRINTS.items()]}
# "Terminalia tomentosa W. & A.", "R. Br.", "in 1604 A. D.", "J. Garrett", "Barleria cristata (or B. prionitis)", "Mr. Brāhmaṇa"
_NO_WORK = re.compile(r"[RW]\. ?(?:&|and) ?[A-Z]|(?:[ABGHJKNPRVWZ]|Mr)\. ?(?![IVX]+\b)(?:[A-Zāī]|[a-z]{3})|[HN]\. ?[BW]\.")
_NAMED_BEFORE = re.compile(r"(?<![\w.])(?!(?:see|also|in|of|from|and|to|or|by|has|with|cf|s)\b)[a-z]+ $")
_NUMBER = r"(?:\d+(?: ?[a-d]\b)?|[IVX]+\b|[AB]\b(?=\s*,)|gītārtha \d+|Madras\. 1867)"
_PLACE = re.compile(
    r"(?:[\s,;:.&–-]|\b(?:and|vv?|vs|pp?|after|one|two|of|its|in|the|see|also|under|twice)\b)*"
    rf"(?:{_NUMBER}|(?:va|seqq?|sum)\b\.?|pallavi\b|(?:(?:Mḍb|G|Sd)\. )?(?:Cm|MSS?)\b\.?)"
)
_NEXT_SENSE = re.compile(rf"\.?\s+\d{{1,2}}[,.]\s+(?=[a-z=({KN}-])|\.\s*(?![\s\d,;IVX])")
_FIRST_NUMBER = re.compile(r"\d+(?: ?[a-d]\b)?(?=\s*[,;.)&–-])")
_LATER_NUMBER = re.compile(r"(?:1[3-9]|[2-9]\d|\d{3})(?=[\s,;.)&–-])|[IVX]+(?=[;,)])")
# how many numbers name a place: "Śmd. 255", "Bh. 1, 8, 60", "Ct. II, 43"; mostly it is two, "Bp. 40, 48"
_ONE = "Śmd.;Śm.;Nr.;Si.;Nn.;Mr.;Ch.;Kk.;G.;Sś.;Bv.;Bhn.;Cb.;Cv.;W.;Jm.;Dhw.;Śs.;P.;Cd.;Akrūranīti".split(";")
_NUMBERS = dict.fromkeys(_ONE, "1") | {"Bh.": "3", "Rām.": "3", "Bhāgavata": "3", "Kp.": "3", "Kāvy.": "I", "Ct.": "I", "Hlā.": "I"}


def _place(text: str, at: int, outside: bool) -> int:
    """The end of the numbers and remarks that name a place in a text: "40, 48; 18, 94 va.", "I, 5; II, 43", "135 Cm."."""
    while not (outside and _NEXT_SENSE.match(text, at)) and (found := _PLACE.match(text, at)):
        at = found.end()
    return at


def _continued(place: str, cited: list[str]) -> str:
    """The text to which a number alone belongs: the last one whose places have this form, or else the last one."""
    first = re.split(r"[;.&]|\bafter\b|\band\b", place)[0].split(",")
    form = "I" if re.match("[IVX]", place) else str(sum(bool(re.match(r"\s*\d", part)) for part in first))
    for text in reversed(cited):
        if form == _NUMBERS.get(text, "2") or (text, form) in (("Śmd.", "I"), ("Rām.", "2"), ("Dp.", "1"), ("B.", "1")):
            return text
    return cited[-1] if cited and {form, _NUMBERS.get(cited[-1], "2")} == {"1", "2"} else ""


def cited(text: str) -> list[tuple[int, str, str]]:
    """The texts that an entry cites, each with the place as printed: [(where it stands in the entry, "Bp.", "40, 48; 18, 94"), …].

    A number without an abbreviation continues what was cited before: "ಪೊಗೞ್ದಂ (Śmd. 280). ಕೊಟ್ಟಂ (296)", "ಇಳೆ 357", and in
    "ನವಿಲ್ Nn. 49; ಕೇಕಿ Mr. 512). a sparrow (ಗುಬ್ಬಿ 49; 512)" each the text with the same number. Additions of the revised
    edition in square brackets do not count for this.
    """
    out: list[tuple[int, str, str]] = []
    before: list[tuple[str, int]] = []                           # the text, and the bracket in which it is cited
    known: dict[str, str] = {}                                   # the text for which a single number was given
    inside, brackets, squares, foreign, at = depths(text), 0, 0, False, 0
    while at < len(text):
        if text[at] in ";()":
            foreign = False
        squares += text[at] == "["
        brackets += text[at] == "["
        if text[at] == "]":
            squares = max(0, squares - 1)
        if at and text[at - 1].isalnum():
            at += 1
            continue
        bracket = brackets if squares else 0
        found = REFERENCE.match(text, at)
        if found and found[0] not in ("Manu", "gītārtha", "Madras. 1867"):
            sign = _SIGLA[re.sub(r"[\s.,:]", "", found[0])]
            kind = KINDS[sign]
            end = _place(text, found.end(), not inside[at])
            place = text[found.end() : end].lstrip(" .,;:&-")
            if not place and (_NO_WORK.match(text, at) or len(sign) == 2 and _NAMED_BEFORE.search(text[:at])):
                at = found.end()
                continue
            if kind in QUOTED:
                source = re.match(r"\s+in\s+(?=[BW]\. )", text[end:]) if not place else None        # "Śāstrasāra in W. v. 1297"
                if source:
                    through = end + source.end()
                    place = text[end + source.start() : _place(text, through + 2, not inside[at])].strip()
                out.append((at, sign, place))
                before.append((sign, bracket))
                if _NUMBERS.get(sign) == "1":
                    known |= dict.fromkeys(re.findall(r"\d+", place), sign)
            foreign = kind == "language"
            at = end
            continue
        if inside[at] and before:
            opens = text[:at].rstrip().endswith("(") and _FIRST_NUMBER.match(text, at)
            follows = not foreign and re.search(rf"{KANNADA}\s*$", text[:at]) and _LATER_NUMBER.match(text, at)
            if opens or follows:
                end = _place(text, at, False)
                after = text[end:]
                named = [("Śmd." if sign == "Śmd. Dh." else sign) for sign, where in before if where in (0, bracket)]
                if follows or re.match(rf"\s*(?:[);]|$|{KANNADA})", after) or REFERENCE.match(after.lstrip()):
                    for piece in re.finditer(r"[^\s;][^;]*", text[at:end]):
                        place = piece[0].rstrip(" ,:&-")
                        sign = known.get(place) or _continued(place, named)
                        if sign:
                            out.append((at + piece.start(), sign, place))
                            if _NUMBERS.get(sign) == "1":
                                known |= dict.fromkeys(re.findall(r"\d+", place), sign)
                    at = end
                    continue
        at += 1
    return out
