"""Extract Ali and Kobayashi's corpus-derived Brahui glossary.

The glossary is printed on pp. 687--733 of *Brahui Texts* (2024, minor
revision 2025).  Its PDF text layer distinguishes bold headwords from italic
parts of speech, so this importer reads the two columns directly without OCR.

Run from ``data/``::

    uv run --with pymupdf python \
      data/other/forms/raw_data/ali_kobayashi_brahui.py \
      ../tmp/pdfs/brahui/BrahuiTexts.pdf
    uv run python data/other/forms/raw_data/ali_kobayashi_brahui.py --from-audit

The audit keeps every definition as printed. In the word list the label of the word class is a
tag, and the glossary's grammatical abbreviations (``take-PST.3SG (hall-ing)``) are written out in
the notes; a form whose word has an article of its own is a variant of that word.
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

SOURCE_ID = "ali-kobayashi2024"
LANGUAGE_ID = "Brahui"
DEFAULT_OUTPUT = Path("data/other/forms/20260813-ali-kobayashi-brahui.csv")
DEFAULT_AUDIT = Path("data/other/forms/raw_data/20260813-ali-kobayashi-brahui-audit.csv")
FIRST_GLOSSARY_PDF_PAGE = 698
LAST_GLOSSARY_PDF_PAGE = 744
PDF_TO_PRINTED_OFFSET = 11
RICH_COLUMNS = 15
BODY_TOP = 78.0
BODY_BOTTOM = 655.0
COLUMN_SPLIT = 245.0

LOAN_LANGUAGES = {
    "A": "Arabic",
    "B": "Balochi",
    "E": "English",
    "F": "Farsi",
    "H": "Hindi-Urdu",
    "Pash.": "Pashto",
    "Si.": "Sindhi",
    "Sk.": "Sanskrit",
    "T": "",  # not explained
    "U": "Urdu",
}
LOAN_CODE = re.compile(r"\s*\[((?:A|B|E|F|H|T|U|Pash\.|Si\.|Sk\.)+)\]\s*$")
POS_TAGS = (
    ("int. adv.", ("interr", "adv")),
    ("int. pron.", ("interr", "pron")),
    ("int. a.", ("interr", "adj")),
    ("filler.", ("discourse-marker",)),
    ("postp.", ("postp",)),
    ("onom.", ("onomatopoeia",)),
    ("pron.", ("pron",)),
    ("conj.", ("conj",)),
    ("prop.", ("proper-noun",)),
    ("prep.", ("prep",)),
    ("phr.", ("multiword-expression",)),
    ("num.", ("num",)),
    ("adv.", ("adv",)),
    ("itj.", ("interj",)),
    ("vt.", ("verb", "tr")),
    ("vi.", ("verb", "intr")),
    ("v.", ("verb",)),
    ("n.", ("noun",)),
    ("a.", ("adj",)),
)


@dataclass
class Line:
    x0: float
    y0: float
    headword: str
    remainder: str
    text: str


@dataclass
class Entry:
    printed_page: int
    ordinal: int
    headword: str
    parts: list[str] = field(default_factory=list)

    @property
    def place(self) -> str:
        return f"p{self.printed_page}:e{self.ordinal}"

    @property
    def key(self) -> str:
        return f"{SOURCE_ID}:{self.place}"

    @property
    def definition(self) -> str:
        return _join_parts(self.parts)

    @property
    def corrected(self) -> str:
        return CORRECTED.get(self.place, self.definition)


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text).replace(";", ";")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text.strip()


def _join_parts(parts: list[str]) -> str:
    result = ""
    for part in parts:
        part = _clean(part)
        if not part:
            continue
        if result.endswith("-") and re.match(r"^[a-zāīūṛṭḍšžɣɬ]", part):
            if re.search(r"=[^\s]+-$", result):
                result += part
            else:
                result = result[:-1] + part
        else:
            result = f"{result} {part}".strip()
    return _clean(result)


def _line_from_spans(line: dict) -> Line | None:
    spans = [span for span in line["spans"] if span["text"]]
    if not spans:
        return None
    text = _clean("".join(span["text"] for span in spans))
    if not text:
        return None

    head = []
    remainder = []
    in_head = True
    previous_x1 = None
    for span in spans:
        value = span["text"]
        bold = "Bold" in span["font"]
        if in_head and bold:
            head.append(value)
        else:
            in_head = False
            if previous_x1 is not None and span["bbox"][0] - previous_x1 > 2.0:
                remainder.append(" ")
            remainder.append(value)
        previous_x1 = span["bbox"][2]

    x0, y0, _, _ = line["bbox"]
    return Line(x0, y0, _clean("".join(head)), _clean("".join(remainder)), text)


def page_columns(page: fitz.Page) -> tuple[list[Line], list[Line]]:
    columns: tuple[list[Line], list[Line]] = ([], [])
    for block in page.get_text("dict")["blocks"]:
        for raw_line in block.get("lines", []):
            x0, y0, _, _ = raw_line["bbox"]
            if not BODY_TOP <= y0 <= BODY_BOTTOM:
                continue
            line = _line_from_spans(raw_line)
            if line is None:
                continue
            columns[0 if x0 < COLUMN_SPLIT else 1].append(line)
    for column in columns:
        column.sort(key=lambda line: (line.y0, line.x0))
    return columns


def extract_entries(pdf_path: Path) -> list[Entry]:
    try:
        import fitz
    except ImportError as exc:
        raise RuntimeError("PyMuPDF (`fitz`) is required to extract the glossary PDF") from exc
    document = fitz.open(pdf_path)
    entries: list[Entry] = []
    current: Entry | None = None
    for pdf_page in range(FIRST_GLOSSARY_PDF_PAGE, LAST_GLOSSARY_PDF_PAGE + 1):
        printed_page = pdf_page - PDF_TO_PRINTED_OFFSET
        ordinal = 0
        for column in page_columns(document[pdf_page - 1]):
            for line in column:
                if line.headword:
                    if current is not None:
                        entries.append(current)
                    ordinal += 1
                    current = Entry(printed_page, ordinal, line.headword, [line.remainder])
                elif current is not None:
                    current.parts.append(line.text)
    if current is not None:
        entries.append(current)
    return entries


def split_loan_codes(definition: str) -> tuple[str, list[str]]:
    match = LOAN_CODE.search(definition)
    if not match:
        return definition, []
    raw = match.group(1)
    codes = []
    while raw:
        code = next((candidate for candidate in LOAN_LANGUAGES if raw.startswith(candidate)), None)
        if code is None:
            return definition, []
        codes.append(code)
        raw = raw[len(code):]
    return definition[: match.start()].strip(), codes


def word_class(definition: str) -> list[str]:
    """The tags for the label before a definition (“int. adv.”)."""
    for prefix, values in POS_TAGS:
        if definition.startswith(prefix):
            return list(values)
    for start, values in (
        ("(vi)COP", ["verb", "intr"]), ("(pref)", ["prefix"]), ("(phrase)", ["multiword-expression"]),
        ("pred a.", ["adj"]), ("rel.", ["relative", "adv"]), ("let’s go", ["verb"]),
    ):
        if definition.startswith(start):
            return values
    return {
        "=too": ["part", "emph"], "COMP": ["conj"], "PROPR": ["suffix"],
    }.get(definition, [])


# ---------------------------------------------------------------- meanings

LABEL = re.compile("|".join(
    [r"pred a\.", r"rel\.", r"\((?:vi|pref|phrase)\)"] + [re.escape(prefix) for prefix, _ in POS_TAGS]
))
GLOSSING = {
    "ABL": "ablative", "ADJ": "adjectival form", "ALL": "allative", "BEN": "benefactive",
    "COM": "comitative", "COMP": "complementizer", "COP": "copula", "D/A": "dative-accusative",
    "GEN": "genitive", "IDF": "indefinite", "IMP": "imperative", "LOC": "locative",
    "NEG": "negative", "PL": "plural", "PRF": "perfect", "PROPR": "proprietive", "PRS": "present",
    "PST": "past", "REL": "relative", "SBJV": "subjunctive", "TERM": "terminative",
    "TOP": "topic marker",
    "1SG": "first person singular", "2SG": "second person singular", "3SG": "third person singular",
    "1PL": "first person plural", "2PL": "second person plural", "3PL": "third person plural",
}
LABEL_TAGS = {
    "ABL": ("abl",), "COM": ("comitative",), "COMP": ("complementizer",), "COP": ("copula",),
    "D/A": ("dat", "acc"), "GEN": ("gen",), "IDF": ("indef",), "IMP": ("impv",), "LOC": ("loc",),
    "NEG": ("neg",), "PL": ("pl",), "PRF": ("perfect",), "PRS": ("pres",), "PST": ("pret",),
    "REL": ("relative",), "SBJV": ("subjunctive",),
    **{person: (person.lower(),) for person in ("1SG", "2SG", "3SG", "1PL", "2PL", "3PL")},
}
VERBAL = {"COP", "IMP", "PST", "PRS", "PRF", "SBJV"}
_ABBREVIATION = "|".join(map(re.escape, sorted(GLOSSING, key=len, reverse=True)))
_LABELS = rf"(?:{_ABBREVIATION})(?:\.(?:{_ABBREVIATION}))*"
GLOSSED = re.compile(rf"(?P<word>.*?)[-.=\s]*(?<![A-Za-z])(?P<labels>{_LABELS})")
LAST_BRACKET = re.compile(r"(?P<rest>.*?)\s*\((?P<inside>[^()]*)\)")

# Definitions that lost or misplaced a part, or name another form instead of the word itself.
HEADWORDS = {"p702:e14": "habakka mann-ing"}
# The same word in another class, with a meaning and an article of its own
CONVERTED = {
    "p700:e13": "p700:e12",  # garrī “mange” beside “mangey”
    "p715:e3": "p715:e2",  # mūnjā “sadly” beside “sad”
    "p717:e27": "p717:e26",  # pakkā “cement” beside “determined”, Urdu for firm
    "p718:e72": "p718:e71",  # pʰull “flower” beside “flowery”
    "p723:e58": "p723:e57",  # siyāl “relative” beside “equal”
}
SECOND_HALF = {"p702:e15": "p702:e14"}  # “habakka mann-ing … to be stunned” stands on two lines
CORRECTED = {
    "p692:e59": "vt. to pick up (binā PST.3SG)",
    "p702:e14": "vi. to be stunned",
    "p704:e4": "bring.IMP (hat-ing)",
    "p716:e71": "pron. she.D/A (=ode)",
    "p718:e6": "say-PST.3SG (=pār-e, pān-ing)",
    "p721:e72": "phr. may peace be upon you [A]",
    "p721:e73": "(phrase)may peace be upon you [A]",
    "p727:e65": "v. to be given",
    "p727:e66": "know-NEG.PRS.3SG (cā-ing)",
    "p731:e31": "rub-PST.3SG (=xošk-ā, xošk-ing)",
}
# Read by hand: the meaning, the notes and the origin.
BY_HAND = {
    "p687:e37": ("too", "", ""),
    "p687:e70": ("to be", "copula; cf. mann-ing", ""),
    "p689:e14": ("like", "", "ablative + bār"),
    "p706:e4": ("comitative", "printed “ii-COM”", ""),
}
# The word in brackets has another root (“give.IMP (tin-ing)”: *et*) or only a similar meaning.
OTHER_ROOT = {
    "p698:e68", "p699:e21", "p699:e23", "p699:e24", "p699:e25", "p705:e61", "p707:e68", "p708:e65",
    "p708:e68", "p716:e67", "p720:e76", "p727:e46", "p727:e48", "p727:e66",
}


@dataclass
class Reading:
    gloss: str
    notes: str = ""
    etymology: str = ""
    base: str = ""      # the word that the glossary names in brackets
    form: str = ""      # which form of it this is
    labels: tuple[str, ...] = ()
    parent: str = ""    # the key of its article


def spell_out(labels: str) -> str:
    """“NEG.PRS.3SG” is “third person singular negative present”."""
    names = [label for label in labels.split(".") if label != "COP" or labels == "COP"]
    names.sort(key=lambda label: not label[0].isdigit() and label != "PL")
    return " ".join(GLOSSING[label] for label in names)


def read_definition(definition: str) -> Reading:
    """The English meaning of a definition; the rest of it goes into the notes."""
    label = LABEL.match(definition)
    text = definition[label.end():].strip() if label else definition
    text = re.sub(r"\.(?=\s*(?:\((?:of|lips)|$))", "", text)    # “drop. (of liquid)”
    notes, base = [], ""
    if bracket := LAST_BRACKET.fullmatch(text):
        inside = [part.strip() for part in bracket["inside"].split(",") if part.strip() != "Rakhshān"]
        if re.fullmatch(_LABELS, bracket["inside"]):
            notes.append(f"with the {spell_out(bracket['inside'])}")        # “instead of (GEN)”
        elif principal := re.fullmatch(rf"(?P<form>\S+) (?P<labels>{_LABELS})", bracket["inside"]):
            notes.append(f"{spell_out(principal['labels'])}: {principal['form']}")
        elif re.match(r"of |(?:lips|currency|parrot)$", bracket["inside"]):
            bracket = None
        else:
            notes += [f"= {part[1:]}" for part in inside if part.startswith("=")]
            base = "".join(part for part in inside if not part.startswith("="))
        if bracket:
            text = bracket["rest"]
    senses, forms, found = [], [], []
    for sense in filter(None, map(str.strip, text.split(";"))):
        glossed = GLOSSED.fullmatch(sense)
        if not glossed:
            senses.append(sense)
            continue
        labels = glossed["labels"].split(".")
        found += labels
        word = glossed["word"].strip() or ("be" if "COP" in labels else "")
        if not word:
            senses.append(spell_out(glossed["labels"]))
            continue
        senses.append(f"to {word}" if VERBAL & set(labels) else word)
        forms.append(spell_out(glossed["labels"]))
    return Reading(
        "; ".join(dict.fromkeys(senses)), "; ".join(notes), base=base,
        form="; ".join(dict.fromkeys(forms)), labels=tuple(found),
    )


def _spelling(form: str) -> str:
    return form.replace("-", "").strip("=")


def _content(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{2,}", text.casefold())) - {"to", "the", "of", "be"} or {"be"}


def find_words(entries: list[Entry], readings: dict[str, Reading]) -> dict[str, Entry]:
    """For each article the one that its bracket names; the shared meaning decides among homonyms."""
    glossary: dict[str, list[Entry]] = defaultdict(list)
    for entry in entries:
        glossary[_spelling(entry.headword)].append(entry)
    found: dict[str, Entry] = {}
    for entry in entries:
        reading = readings[entry.key]
        homonyms = [other for other in glossary[_spelling(reading.base)] if other is not entry]
        if not reading.base or not homonyms:
            continue
        word = max(
            homonyms, key=lambda other: len(_content(reading.gloss) & _content(readings[other.key].gloss))
        )
        if found.get(word.key) is not entry:  # gālzeṭ and gāsleṭ name each other
            found[entry.key] = word
    return found


def read_glossary(entries: list[Entry]) -> dict[str, Reading]:
    """What to install for each article: its meaning, notes, origin, and the word it is a form of."""
    readings = {
        entry.key: read_definition(split_loan_codes(entry.corrected)[0]) for entry in entries
    }
    words = find_words(entries, readings)
    for entry in entries:
        reading = readings[entry.key]
        if entry.place in BY_HAND:
            reading.gloss, reading.notes, reading.etymology = BY_HAND[entry.place]
            continue
        word = words.get(entry.key)
        name = word.headword if word else reading.base
        related = bool(word) and entry.place not in OTHER_ROOT
        if reading.form:
            reading.notes = _join(f"{reading.form} of {name}" if name else reading.form, reading.notes)
        elif name and not related:
            reading.notes = _join(f"cf. {name}", reading.notes)
        reading.parent = word.key if related else ""
    return readings


def _join(*parts: str) -> str:
    return "; ".join(filter(None, parts))


def entry_row(entry: Entry, reading: Reading) -> tuple[list[str], dict[str, str]]:
    definition, loan_codes = split_loan_codes(entry.corrected)
    headword = HEADWORDS.get(entry.place, entry.headword)
    etymology = reading.etymology
    if loan_codes:
        marks = ", ".join(f"[{code}]" for code in loan_codes)
        names = ", ".join(LOAN_LANGUAGES[code] for code in loan_codes if LOAN_LANGUAGES[code])
        etymology = _join(
            etymology, f"Ali and Kobayashi mark this entry {marks}{f' ({names})' if names else ''}."
        )
    tags = word_class(definition)
    if VERBAL & set(reading.labels) and "verb" not in tags:
        tags.insert(0, "verb")
    tags += [tag for label in reading.labels for tag in LABEL_TAGS.get(label, ())]
    if loan_codes:
        tags.append("loanword")
    if "Rakhshān" in definition:
        tags.extend(("dialectal", "dialect:Brahui:brahui_rakhshan:Rakhsh%C4%81n"))
    if reading.parent:
        tags.append("variant")
    tags_text = " ".join(dict.fromkeys(tags))
    source = f"{SOURCE_ID}[p. {entry.printed_page}]"
    origin = f"{SOURCE_ID}:{CONVERTED[entry.place]}" if entry.place in CONVERTED else reading.parent
    row = [
        LANGUAGE_ID, "", headword, reading.gloss, "", headword, reading.notes, source,
        "", etymology, entry.key, reading.parent, "", origin, tags_text,
    ]
    audit = {
        "Printed_Page": str(entry.printed_page),
        "Entry": str(entry.ordinal),
        "Form": entry.headword,
        "Definition": split_loan_codes(entry.definition)[0],
        "Loan_Codes": "|".join(loan_codes),
        "Tags": tags_text,
        "Entry_Key": entry.key,
    }
    assert len(row) == RICH_COLUMNS
    return row, audit


def entries_from_audit(audit_path: Path = DEFAULT_AUDIT) -> list[Entry]:
    """The articles as the audit keeps them, so that the glossary can be read again without the PDF."""
    with audit_path.open(encoding="utf-8", newline="") as stream:
        return [
            Entry(int(row["Printed_Page"]), int(row["Entry"]), row["Form"], [
                row["Definition"] if f"[{row['Loan_Codes']}]" in row["Definition"] or not row["Loan_Codes"]
                else f"{row['Definition']} [{row['Loan_Codes'].replace('|', '')}]"
            ])
            for row in csv.DictReader(stream)
        ]


def write_outputs(entries: list[Entry], output: Path, audit_path: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    readings = read_glossary(entries)
    rows_and_audit = [entry_row(entry, readings[entry.key]) for entry in entries]
    second_halves = {f"{SOURCE_ID}:{place}" for place in SECOND_HALF}
    with output.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(row for row, _ in rows_and_audit if row[10] not in second_halves)
    fields = ["Printed_Page", "Entry", "Form", "Definition", "Loan_Codes", "Tags", "Entry_Key"]
    with audit_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit for _, audit in rows_and_audit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?")
    parser.add_argument("--from-audit", action="store_true", help="read the audit instead of the PDF")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    args = parser.parse_args()
    if not args.pdf and not args.from_audit:
        parser.error("give the PDF or --from-audit")
    entries = entries_from_audit(args.audit) if args.from_audit else extract_entries(args.pdf)
    write_outputs(entries, args.output, args.audit)
    print(f"wrote {len(entries)} Brahui glossary entries to {args.output}")


if __name__ == "__main__":
    main()
