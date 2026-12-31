#!/usr/bin/env python3
"""Extract Hockings & Pilot-Raichoor's 1992 Badaga-English dictionary.

The supplied PDF is a scan with a structurally useful but linguistically lossy
hidden OCR layer: retroflex dots disappear and text from the two columns is
sometimes fused. This importer renders the Badaga-English section (PDF pages
21-643; printed pages 1-621) at 300 dpi and runs a fixed Tesseract Latin pass.
Page OCR is cached as JSON, and every source article is retained in an audit.

The English-Badaga reverse glossary, appendices, references, front matter,
blank leaves, and publisher advertisement are deliberately excluded: they are
indexes or context rather than independent Badaga attestations.

The audit keeps the raw OCR of every article, so ``--from-audit`` parses the
articles again and writes the word list without the PDF and without the OCR.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from ocr_corrections import CORRECTION_FIELDS, OcrCorrection, audit_fingerprints, load_corrections


SOURCE_ID = "hockings-pilotraichoor1992"
LANGUAGE_ID = "Badaga"
FIRST_PDF_PAGE = 21
LAST_PDF_PAGE = 643
INSERTED_BLANK_PDF_PAGES = {443, 444}
SCALE = 300 / 72
RICH_COLUMNS = 15
PDFIUM_LOCK = threading.Lock()

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[3]
DEFAULT_CACHE = DATA_ROOT / ".cache/ocr/hockings-badaga/pages"
DEFAULT_OUTPUT_DIR = DATA_ROOT / ".cache/ocr/hockings-badaga/output"
DEFAULT_INSTALL = DATA_ROOT / "data/other/forms/20260818-hockings-badaga.csv"
DEFAULT_AUDIT = HERE / "20260818-hockings-badaga-audit.csv"
DEFAULT_CORRECTIONS = HERE / "20260818-hockings-badaga-corrections.csv"
# Articles whose head the layout pass did not see, so that they were read as part of the one before.
MISSED_HEADS = HERE / "20260818-hockings-badaga-missed-heads.csv"
# What the OCR misread, with the reading that the alternates, the example sentences or the
# neighbouring articles give: heads and pieces of text by article, and without an article the English
# words that it ran together.
READINGS = HERE / "20260818-hockings-badaga-readings.csv"

# Geometry in source PDF points (page size 439.44 x 652.08). Entry heads start
# at about 54/229 points; continuation lines start at about 60/234 points.
BODY_TOP = 67.0
BODY_BOTTOM = 600.0
LEFT_HEAD_BAND = (51.0, 56.0)
RIGHT_HEAD_BAND = (225.0, 231.0)

# Unambiguous OCR substitutions for source retroflex glyphs. Plain ASCII
# t/d/n/l remain unchanged: when a dot is lost altogether, the row stays
# explicitly marked for transcription review.
OCR_CHAR_FIXES = str.maketrans({
    "ţ": "ṭ", "ț": "ṭ", "Ţ": "Ṭ", "Ț": "Ṭ",
    "đ": "ḍ", "Đ": "Ḍ", "ð": "ḍ",
    "ņ": "ṇ", "Ņ": "Ṇ", "ñ": "ṇ",
    "ł": "ḷ", "Ł": "Ḷ", "ļ": "ḷ", "Ļ": "Ḷ",
    "ş": "ṣ", "Ş": "Ṣ",
    "š": "ś", "Š": "Ś", "ŝ": "ś", "Ŝ": "Ś",
    "ﬁ": "fi", "ﬂ": "fl",
})

# Source abbreviation list plus OCR confusions for the printed italic "n.".
LABEL_PATTERN = (
    r"(?:aux\.?\s*vb\.?|def\.?\s*vb\.?|irr\.?\s*vb\.?|"
    r"adj\.?\s*P\.?|adv\.?\s*P\.?|Neg\.?\s*P\.?|Pr\.?\s*P\.?|"
    r"PP\.?|np\.?|n\.?|[ηπλ]\.?|adj\.?|adv\.?|vi\.?|vt\.?|vf\.?|"
    r"vb\.?|pr[oa]\.?|num\.?|excl\.?|conj\.?|idiom\.?|idem\.?|cf\.?|sfx\.?)"
)
LABEL = re.compile(rf"\s+(?P<label>{LABEL_PATTERN})(?=\s|,|;|$)", re.I)
# A list of numbers after DEDR or DBIA: ``DEDR 3491, App. 32, 5474``, ``DEDR 1060 or 1062``.
NUMBER = r"(?:App\.?\s*|S)?\d+[a-z]?(?![\w:])"
REFERENCE = re.compile(
    rf"(?P<uncertain>\?\s*)?\b(?P<work>DEDR|DBIA)\s*"
    rf"(?P<ids>{NUMBER}(?:\s*(?:,|/|\bor\b)\s*{NUMBER})*)",
    re.I,
)
# Inside a definition only the abbreviations as printed are labels: "7 km. N of Ootacamund" is not.
INNER_LABEL = re.compile(
    r"(?<=\s)(?P<label>(?:(?:aux|def|irr)\. ?vb|(?:adj|adv|Neg|Pr)\. ?P|PP|np|n|adj|adv|vi|vt|vf|vb|"
    r"pro|num|excl|conj|idiom|sfx)\.)(?=\s|,|;|$)"
)
EXAMPLE_START = re.compile(r"^(?:[‘’'\"“”ʻ]|[<«*|/\\+¢]?\s?[‘'ʻ]?\.{2,}|<\s?[‘'ʻ.]|—)")
DONOR = re.compile(
    r"(?:<|from)\s+(?:Eng\.|English|Fr\.|French|Skt\.|Sanskrit|"
    r"Ka\.|Kannada|Ta\.|Tamil|Te\.|Telugu|Ma\.|Malayalam|"
    r"Ar\.|Arabic|Pers\.|Persian|Port\.|Portuguese)\b",
    re.I,
)

POS_TAGS = {
    "n.": ("noun",),
    "np.": ("noun", "proper-noun"),
    "adj.": ("adj",),
    "adj.p.": ("adj", "participle"),
    "adv.": ("adv",),
    "adv.p.": ("adv", "participle"),
    "neg.p.": ("neg", "participle"),
    "pr.p.": ("pres", "participle"),
    "pp.": ("pp", "participle"),
    "vb.": ("verb",),
    "def. vb.": ("verb",),
    "irr. vb.": ("verb",),
    "aux. vb.": ("verb", "auxiliary"),
    "vi.": ("verb", "intr"),
    "vt.": ("verb", "tr"),
    "vf.": ("verb", "tr"),
    "pro.": ("pron",),
    "num.": ("num",),
    "excl.": ("interj",),
    "conj.": ("conj",),
    "idiom.": ("multiword-expression",),
    "sfx.": ("suffix",),
}
ENGLISH = frozenset(
    "a an and any as at by for from in is it its not of on or that the this to used very which with "
    "n adj adv vi vt vb np idiom excl name male female".split()
)
WORD_CLASS_TAGS = {tag for tags in POS_TAGS.values() for tag in tags}

# Words with two DEDR numbers of which the second is another possible origin.  In all other words
# (adina:ru 'sixteen', DEDR 3918, 2485) the numbers belong to the parts of the word.
TWO_ORIGINS = {
    f"{SOURCE_ID}:{place}" for place in """
    p28:c2:y0360 p47:c2:y0296 p73:c1:y0249 p93:c1:y0325 p93:c1:y0357 p104:c1:y0524 p109:c2:y0347
    p177:c2:y0365 p230:c1:y0434 p240:c1:y0410 p245:c1:y0456 p252:c1:y0290 p255:c1:y0138
    p271:c1:y0084 p302:c2:y0116 p338:c1:y0126 p369:c2:y0420 p379:c2:y0366 p385:c1:y0355
    p388:c2:y0478 p405:c1:y0073 p421:c2:y0454 p446:c2:y0258 p447:c1:y0426 p475:c1:y0212
    p492:c1:y0093 p542:c2:y0456 p555:c1:y0573 p607:c2:y0181 p610:c1:y0234 p619:c2:y0429
    """.split()
}
# illa 'is not': the entry of the word itself before that of iru 'to be', of which it is the negative.
FIRST_ORIGIN = {f"{SOURCE_ID}:p58:c1:y0074": "2559"}
# Slips of the book itself: the number of the entry before the one that has the word.
MISCITED = {
    (f"{SOURCE_ID}:p350:c2:y0521", "3727"): "3728",  # nuccakki 'crushed rice dish'
    (f"{SOURCE_ID}:p350:c2:y0545", "3727"): "3728",  # nuccu 'crushed grain'
}


@dataclass
class OCRLine:
    block: int
    paragraph: int
    line: int
    text: str
    left: int
    top: int
    right: int
    bottom: int
    confidence: float

    @property
    def left_pt(self) -> float:
        return self.left / SCALE

    @property
    def top_pt(self) -> float:
        return self.top / SCALE

    @property
    def bottom_pt(self) -> float:
        return self.bottom / SCALE


@dataclass
class Entry:
    pdf_page: int
    printed_page: int
    column: int
    top: int
    lines: list[OCRLine] = field(default_factory=list)
    head: str = ""
    label: str = ""
    own_key: str = ""  # of an article that was read as part of another one

    @property
    def key(self) -> str:
        return self.own_key or f"{SOURCE_ID}:p{self.printed_page}:c{self.column}:y{self.top:04d}"

    @property
    def raw_entry(self) -> str:
        return "\n".join(line.text for line in self.lines)

    @property
    def confidence(self) -> float:
        values = [line.confidence for line in self.lines if line.confidence >= 0]
        return sum(values) / len(values) if values else 0.0


def canonical(text: str) -> str:
    text = unicodedata.normalize("NFC", text.translate(OCR_CHAR_FIXES))
    text = text.replace("–", "-").replace("‐", "-")
    text = re.sub(
        r"\b(n|np|adj|adv|vi|vt|vf|vb|pro|num|excl|conj|idiom|idem|cf|sfx)\."
        r"(?=[A-Za-z0-9(])",
        r"\1. ",
        text,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", text).strip()


def normalize_label(value: str) -> str:
    label = canonical(value).lower().rstrip(".")
    if label in {"η", "π", "λ", "n"}:
        return "n."
    label = re.sub(r"\s+", " ", label)
    aliases = {
        "adj p": "adj.p", "adj. p": "adj.p",
        "adv p": "adv.p", "adv. p": "adv.p",
        "neg p": "neg.p", "neg. p": "neg.p",
        "pr p": "pr.p", "pr. p": "pr.p",
        "aux vb": "aux. vb", "aux.vb": "aux. vb", "aux. vb": "aux. vb",
        "def vb": "def. vb", "def.vb": "def. vb", "def. vb": "def. vb",
        "irr vb": "irr. vb", "irr.vb": "irr. vb", "irr. vb": "irr. vb",
        "pra": "pro.", "pro": "pro.",
    }
    label = aliases.get(label, label)
    return label if label.endswith(".") else label + "."


def join_lines(lines: Iterable[str]) -> str:
    result = ""
    for line in lines:
        line = canonical(line)
        if not line:
            continue
        if result.endswith("-") and line[:1].islower():
            result = result[:-1] + line
        else:
            result += (" " if result else "") + line
    result = re.sub(r"\s+([,.;:!?])", r"\1", result)
    result = re.sub(r"([([{])\s+", r"\1", result)
    result = re.sub(r"(?<=\d-) (?=\d)", "", result)
    return canonical(result)


# The OCR reads a dotted letter as two letters, one of them without its dot.  Set against the Kannada
# words of the DEDR entries that the articles cite, "ṭt" is ṭṭ (45 of 57 words), while "ḍd" and "ṇn"
# are a single ḍ or ṇ (17 of 18); after ṇ the dot of ḍ and ṭ is lost.
DOTTED_LETTERS = (
    (r"(?=[tṭ]*ṭ)[tṭ]{2,}", "ṭṭ"),
    (r"(?=[dḍqġ]*[ḍqġ])[dḍqġ]{2,}", "ḍ"),
    (r"(?=[nṇ]*ṇ)[nṇ]{3,}", "ṇṇ"),
    (r"ṇn|nṇ", "ṇ"),
    (r"[nṇ]{2,}(?=[tṭdḍ])", "ṇ"),
    (r"(?=[lḷ]*ḷ)[lḷ]{2,}", "ḷḷ"),
    (r"ṇ[dḍ]", "ṇḍ"),
    (r"[nṇ]ṭ+|ṇt+", "ṇṭ"),
    # the hills, hamlets and streams of the gazetteer, which often lost all their dots
    (r"\bBe[tṭ]+u\b", "Beṭṭu"),
    (r"(?<=[\w:])ha[tṭ]+i\b", "haṭṭi"),
    (r"\bHalla\b", "Haḷḷa"),
)


def mechanical_head_repairs(value: str) -> str:
    value = canonical(value)
    # In this scan, spaces inside a geminate are produced by the printed
    # subscript dots. Ordinary dental geminates OCR without an internal space.
    value = re.sub(r"(?i)(?<=\w)t\s+t(?=\w)", "ṭṭ", value)
    value = re.sub(r"(?i)(?<=\w)d\s+d(?=\w)", "ḍḍ", value)
    value = re.sub(r"(?i)(?<=\w)n\s+n(?=\w)", "ṇṇ", value)
    value = re.sub(r"(?i)(?<=\w)l\s+l(?=\w)", "ḷḷ", value)
    value = re.sub(r"\s*/\s*", "/", value)
    value = re.sub(r"\s*:\s*", ":", value)
    value = re.sub(r"\s*-\s*", "-", value)
    value = re.sub(
        r"\s+(?:ACC|GEN|DAT|NEG|NOM|LOC|HORT|HYP|IMPER|OBLIG|OPT|S1|S2)$",
        "", value, flags=re.I,
    )
    return canonical(value)


@lru_cache
def readings(path: Path = READINGS) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result.setdefault(row["Entry_Key"], {})[row["OCR"]] = row["Reading"]
    return result


def read_head(value: str) -> str:
    """A head with its dotted letters and word spaces restored as far as the scan's text allows."""
    value = mechanical_head_repairs(value).replace("ď", "ḍ")
    for pattern, letters in DOTTED_LETTERS:
        value = re.sub(pattern, letters, value)
    value = re.sub(r"(?<=[a-zṭḍṇḷ:])(?=[A-Z])", " ", value)
    # Round brackets mark an English word that Badagas use: (coffee).
    return re.sub(r"^\(([^()]+)\)$", r"\1", value)


def line_groups(tsv: str) -> list[OCRLine]:
    rows = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    groups: dict[tuple[int, int, int], list[dict[str, str]]] = {}
    order: list[tuple[int, int, int]] = []
    for row in rows:
        if row.get("level") != "5" or not row.get("text", "").strip():
            continue
        key = (int(row["block_num"]), int(row["par_num"]), int(row["line_num"]))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)

    result = []
    for key in order:
        words = sorted(groups[key], key=lambda row: int(row["word_num"]))
        confidences = [float(row["conf"]) for row in words if float(row["conf"]) >= 0]
        result.append(OCRLine(
            block=key[0],
            paragraph=key[1],
            line=key[2],
            text=canonical(" ".join(row["text"] for row in words)),
            left=min(int(row["left"]) for row in words),
            top=min(int(row["top"]) for row in words),
            right=max(int(row["left"]) + int(row["width"]) for row in words),
            bottom=max(int(row["top"]) + int(row["height"]) for row in words),
            confidence=sum(confidences) / len(confidences) if confidences else 0.0,
        ))
    return result


def ocr_page(job: tuple[str, int, str]) -> tuple[int, dict]:
    pdf_path, pdf_page, cache_dir = job
    cache_path = Path(cache_dir) / f"page-{pdf_page:03d}.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        data["printed_page"] = printed_page_for(pdf_page)
        return pdf_page, data
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError("pypdfium2 is required for Badaga OCR") from exc

    with PDFIUM_LOCK:
        document = pdfium.PdfDocument(pdf_path)
        page = document[pdf_page - 1]
        image = page.render(scale=SCALE).to_pil()
        page.close()
        document.close()
    payload = io.BytesIO()
    image.save(payload, format="PNG")
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "script/Latin", "--psm", "3", "tsv"],
        input=payload.getvalue(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    data = {
        "pdf_page": pdf_page,
        "printed_page": printed_page_for(pdf_page),
        "width": image.width,
        "height": image.height,
        "dpi": 300,
        "engine": "tesseract script/Latin --psm 3 tsv",
        "lines": [
            asdict(line)
            for line in line_groups(proc.stdout.decode("utf-8", errors="replace"))
        ],
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temporary.replace(cache_path)
    return pdf_page, data


def load_page_lines(data: dict) -> list[OCRLine]:
    return [OCRLine(**{**row, "text": canonical(row["text"])}) for row in data["lines"]]


def column(line: OCRLine, width: int) -> int:
    return 1 if line.left < width / 2 else 2


def is_margin_head(line: OCRLine, width: int) -> bool:
    band = LEFT_HEAD_BAND if column(line, width) == 1 else RIGHT_HEAD_BAND
    return band[0] <= line.left_pt <= band[1]


def plausible_start(text: str) -> bool:
    value = canonical(text)
    if (
        not value or value.isdigit() or len(value) == 1
        or value.startswith((".", ",", ";", ")")) or EXAMPLE_START.match(value)
    ):
        return False
    if value.upper() in {
        "BADAGA-ENGLISH", "DICTIONARY", "INCORPORATING A GAZETTEER",
        "OF BADAGA PLACENAMES",
    }:
        return False
    if re.match(
        r"^(?:and |or |the |to |from |with |which |who |where |when |that |"
        r"join |belonging |formerly |now |name of |houses? |km\.? |DEDR\b)",
        value, re.I,
    ):
        return False
    return True


def head_and_label(lines: list[OCRLine]) -> tuple[str, str]:
    preview = join_lines(line.text for line in lines[:4])
    # Some labels include descriptive words before a generic abbreviation.
    # Compare their position with the first ordinary label: a later ``sfx``
    # inside an article must not swallow an earlier noun/verb label.
    candidates: list[tuple[int, int, str]] = []
    for pattern, label in (
        (r"\s+(?:deictic base|remote deictic|INTERR base)(?=\s|$)", "base."),
        (
            r"\s+(?:(?:ACC|GEN|DAT|NEG|NOM|LOC|HORT|HYP|IMPER|OBLIG|"
            r"OPT|S1|S2|infinitive)\s+)?sfx(?=\s|$)",
            "sfx.",
        ),
        (r"\s+the final of adjectival participles(?=\s|:|$)", "adj.p."),
    ):
        special = re.search(pattern, preview[:320], re.I)
        if special:
            candidates.append((special.start(), special.end(), label))
    match = LABEL.search(preview[:320])
    if match:
        candidates.append((match.start(), match.end(), normalize_label(match.group("label"))))
    if candidates:
        start, _end, label = min(candidates, key=lambda item: item[0])
        head = mechanical_head_repairs(preview[:start])
        # Dictionary heads use slash-separated alternates, never comma- or
        # semicolon-separated English prose. Those marks indicate that a
        # continuation line has drifted into the head indentation band.
        if head and len(head) <= 60 and "," not in head and ";" not in head:
            return head, label
    return "", ""


def extract_entries(page_data: Iterable[dict]) -> tuple[list[Entry], list[dict[str, str]]]:
    entries: list[Entry] = []
    layout: list[dict[str, str]] = []
    current: Entry | None = None
    for data in sorted(page_data, key=lambda row: row["pdf_page"]):
        width = int(data["width"])
        lines = [
            line for line in load_page_lines(data)
            if BODY_TOP <= line.top_pt and line.bottom_pt <= BODY_BOTTOM
        ]
        lines.sort(key=lambda line: (column(line, width), line.top, line.left))
        for line in lines:
            starts = is_margin_head(line, width) and plausible_start(line.text)
            if starts:
                if current is not None:
                    head, label = head_and_label(current.lines)
                    if head:
                        current.head, current.label = head, label
                        entries.append(current)
                    elif entries:
                        entries[-1].lines.extend(current.lines)
                    else:
                        layout.append({
                            "Status": "layout-excluded",
                            "Reason": "pre-lexicon or headless margin text",
                            "PDF_Page": str(current.pdf_page),
                            "Printed_Page": str(current.printed_page),
                            "Column": str(current.column),
                            "Top": str(current.top),
                            "Raw_OCR": current.raw_entry,
                        })
                current = Entry(
                    pdf_page=int(data["pdf_page"]),
                    printed_page=int(data["printed_page"]),
                    column=column(line, width),
                    top=round(line.top_pt),
                    lines=[line],
                )
            elif current is not None:
                current.lines.append(line)
    if current is not None:
        head, label = head_and_label(current.lines)
        if head:
            current.head, current.label = head, label
            entries.append(current)
        elif entries:
            entries[-1].lines.extend(current.lines)
    return entries, layout


def line_numbers(spec: str) -> list[int]:
    """``8,10-12`` as [8, 10, 11, 12]."""
    result = []
    for part in filter(None, spec.split(",")):
        first, _, last = part.partition("-")
        result += range(int(first), int(last or first) + 1)
    return result


def place_missed_heads(entries: Sequence[Entry], path: Path = MISSED_HEADS) -> list[Entry]:
    """Give the articles that were read as part of the one before them their own entries.

    Each row of the table names the lines of an article within the OCR text of another entry, or has
    its text where the OCR mixed the two columns of a page.  Part 1 is the entry itself; the lines of
    a part "-" are stray letters and repeated references, which are left out.
    """
    table: dict[str, list[dict[str, str]]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            table.setdefault(row["Entry_Key"], []).append(row)
    result = []
    for entry in entries:
        parts = table.get(entry.key, [])
        lines = list(entry.lines)
        placed = {number for part in parts for number in line_numbers(part["Lines"])}
        entry.lines = [line for number, line in enumerate(lines, 1) if number not in placed]
        result.append(entry)
        for part in parts:
            if part["Part"] == "-":
                continue
            own = [lines[number - 1] for number in line_numbers(part["Lines"])]
            if part["Text"]:
                own = [replace(lines[0], text=part["Text"])]
            if part["Part"] == "1":
                entry.lines, entry.head, entry.label = own, part["Head"], part["Label"]
            else:
                result.append(replace(
                    entry, lines=own, head=part["Head"], label=part["Label"],
                    column=int(part["Column"] or entry.column),
                    own_key=f"{entry.key}:part:{part['Part']}",
                ))
    return result


def entries_from_audit(path: Path = DEFAULT_AUDIT) -> list[Entry]:
    """The articles with their OCR text, as the audit keeps them; MISSED_HEADS are apart there."""
    entries = []
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            confidence = float(row["OCR_Confidence"])
            lines = [
                OCRLine(1, 1, number, text, 0, 0, 0, 0, confidence)
                for number, text in enumerate(row["Raw_OCR"].split("\n"), 1)
            ]
            entries.append(Entry(
                int(row["PDF_Page"]), int(row["Printed_Page"]), int(row["Column"]), int(row["Top"]),
                lines, row["Raw_Head"], row["POS"],
                row["Entry_Key"] if ":part:" in row["Entry_Key"] else "",
            ))
    return entries


def read_valid_dedr(path: Path) -> dict[str, str]:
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


def dedr_links(
    text: str, valid: dict[str, str],
) -> tuple[list[str], list[str], list[str], bool]:
    """The DEDR entries that an article cites, those of them that are a second choice after "or" or a
    slash, the numbers without an entry, and whether the article doubts its reference."""
    links: list[str] = []
    second: list[str] = []
    invalid: list[str] = []
    uncertain = False
    for match in REFERENCE.finditer(text):
        if match.group("work").upper() != "DEDR":
            continue
        uncertain = uncertain or bool(match.group("uncertain"))
        choice = bool(re.search(r"\bor\s*$", text[:match.start()]))
        for item in re.finditer(rf"(?P<sign>,|/|\bor\b)?\s*(?P<cited>{NUMBER})", match.group("ids"), re.I):
            cited, sign = item.group("cited"), item.group("sign")
            choice = choice if sign is None else sign != ","
            appendix = cited.lower().startswith("app")
            digits = re.search(r"\d+[a-z]?", cited, re.I).group().lower()
            key = ("a" if appendix else "") + (digits.lstrip("0") or "0")
            canonical_id = valid.get(key) or (
                valid.get(key[:-1]) if re.fullmatch(r"a?\d+[a-z]", key) else None
            )
            if canonical_id and canonical_id not in links:
                links.append(canonical_id)
                if choice:
                    second.append(canonical_id)
            elif not canonical_id and canonical(cited) not in invalid:
                invalid.append(canonical(cited))
    return links, second, invalid, uncertain


def dbia_numbers(text: str) -> list[str]:
    numbers = []
    for match in REFERENCE.finditer(text):
        if match.group("work").upper() == "DBIA":
            numbers += re.findall(r"S?\d+[a-z]?", match.group("ids"), re.I)
    return list(dict.fromkeys(numbers))


def split_forms(head: str) -> list[str]:
    result = []
    for form in read_head(head).split("/"):
        form = canonical(form).strip(" ,;_")
        if form and form not in result:
            result.append(form)
    return result


def read_definition_letters(text: str) -> str:
    """Undo what the OCR does to English words, to brackets and to ḷ in the text of an article."""
    # The apostrophe or closing quotation mark after d, t, l is read as part of the letter: ‘piť)’.
    text = re.sub(r"ťľ", "t’", text)
    for read, letter in (("ď", "d"), ("ť", "t"), ("ľ", "l")):
        text = re.sub(f"{read}(?=’)", letter, text).replace(read, letter + "’")
    text = text.replace("’°", "’")
    text = re.sub(r"\(\s*[«¢‹€]\s*|\([ceCK] (?=[A-Za-z:]+)", "(< ", text)
    text = re.sub(r"([\])])\s?\}J?", r"\1", text)
    # "]" and "}" inside a word stand for ḷ or l unless their opening bracket is there: be]ḷegu.
    if "[" not in text:
        text = re.sub(r"(?<=[\w:])\](?=ḷ)|(?<=ḷ)\](?=\w)", "ḷ", text)
        text = re.sub(r"(?<=[\w:])\]{2}(?=\w)", "ḷḷ", text)
        text = re.sub(r"(?<=[a-z:])\](?=[a-z:])", "l", text)
    text = re.sub(r"(?<=\d) min elevation", " m in elevation", text)
    # Volume numbers: "Hooker 1872-97: UI, 612", "Cooke 1958: HI, 456".
    text = re.sub(r"(?<=\d: )(?:HI|UI|IH|I1I|IIl)(?=, \d)", "III", text)
    text = re.sub(r"(?<=\d: )(?:I1|1I|Il|lI)(?=, \d)", "II", text)
    # l for 1 and $ or SI for S in the references: "DEDR 471la", "DBIA $15".
    text = re.sub(r"(DEDR\s*\d{4})l(?=a\b)", r"\1", text)
    text = re.sub(r"(DEDR\s*\d+)l(?=a\b)", r"\g<1>1", text)
    text = re.sub(r"DBIA\s*(?:\$|SI?)(?=\d)", "DBIA S", text)
    # A capital that stands apart from its word; N, E, S and W are directions.
    return re.sub(
        r"(?<![\w.)])(?:([BCDFGHJKLMOPQTUVXYZ]) (?=[a-z]{4,})|([AI]) (?=mm|mb|n[dgn]|rt))", r"\1\2", text
    )


def open_brackets(text: str, depth: int = 0) -> int:
    """How many brackets are open at the end; the OCR confuses the kinds of closing brackets."""
    for character in text:
        if character in "([{":
            depth += 1
        elif character in ")]}" and depth:
            depth -= 1
    return depth


def closes_before_reference(lines: Sequence[str], depth: int) -> bool:
    """Whether an open bracket is closed soon, and before the references that end an article."""
    text = " ".join(lines[:16])
    reference = REFERENCE.search(text)
    if reference:
        text = text[:reference.start()]
    for character in text:
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
            if not depth:
                return True
    return False


def looks_badaga(line: str) -> bool:
    """A line of an example sentence that has lost its opening mark."""
    words = re.findall(r"[^\W\d_][\w:]*", line)
    if any(word in ENGLISH for word in words) or re.search(r"[()\d]", line):
        return False
    return not words or "|" in line or any(re.search(r"[aeiou]:|[ṭḍṇḷ]", word) for word in words)


def definition_lines(entry: Entry) -> list[str]:
    """The lines of an article before its first example sentence.

    An example begins on its own line with a quotation mark or with dots, and a dash precedes its
    translation.  A line that begins so inside an open bracket still belongs to the analysis:
    ``(< mu:ru+uṭṭu,`` / ``‘three+times’)``.
    """
    lines = [canonical(line.text) for line in entry.lines]
    for misread, reading in readings().get(entry.key, {}).items():
        lines = [line.replace(misread, reading) for line in lines]
    lines = [read_definition_letters(line) for line in lines]
    lines = [line for line in lines if re.search(r"\w|—|\.\.", line)]  # quotation marks by themselves
    if re.fullmatch(r"[A-Z]:?", lines[-1]):  # the heading of the next letter
        lines.pop()
    result: list[str] = []
    depth = 0
    for index, value in enumerate(lines):
        if index and (EXAMPLE_START.match(value) or "—" in value):
            if not depth or not closes_before_reference(lines[index:], depth):
                if not EXAMPLE_START.match(value) or value.startswith("—"):
                    while len(result) > 1 and looks_badaga(result[-1]):
                        result.pop()
                break
        result.append(value)
        # An article ends with its references, so a bracket that is still open there was misread.
        depth = 0 if REFERENCE.search(value) else open_brackets(value, depth)
    return result


def article_text(entry: Entry) -> str:
    """An article without its examples and without the references that end it."""
    text = " " + join_lines(definition_lines(entry))
    result = ""
    while True:
        reference = next(
            (match for match in REFERENCE.finditer(text) if not open_brackets(text[:match.start()])),
            REFERENCE.search(text),
        )
        if not reference:
            return result + text
        result += text[:reference.start()]
        rest = text[reference.end():]
        while following := re.match(rf"[\s,;.&]*{REFERENCE.pattern}", rest, re.I):
            rest = rest[following.end():]
        # Only a further sense or word class goes on after a reference; anything else is an example.
        if not re.match(rf"[\s,;.]*(?:\d\.|{INNER_LABEL.pattern})", rest):
            return result
        text = rest


def close_brackets(text: str) -> str:
    """Give the round brackets of an article the marks that the OCR misread or lost."""
    result: list[str] = []
    stack: list[int] = []
    free = 0  # where the text after the last closed bracket begins
    for character in text:
        if character in "([{":
            stack.append(len(result))
        elif character in ")]}":
            if stack:
                opening = stack.pop()
                if result[opening] == "{":
                    result[opening] = "("
                character = ")" if result[opening] == "(" else "]"
            elif character == ")":
                # The opening mark is lost: "13 km. S of Ootacamund; < osa+haḷḷi, ‘new+settlement’)".
                lost = re.search(r"(?:cf\.|<)\s", "".join(result[free:]))
                if not lost:
                    continue
                result.insert(free + lost.start(), "(")
            else:
                continue
            free = len(result) + 1 if not stack else free
        result.append(character)
    closed = "".join(result)
    return closed.rstrip(" ,;:") + ")" if any(closed[at] == "(" for at in stack) else closed


LANGUAGES = (
    r"(?:Skt|Ka|Ta|Te|Ma|Tu|Kod|Hi|Hind|Heb|Eng|Ar|Pers|Port|Fr|Gk|Lat|Dr|Pkt|Pa|Mar|Toda|Kota|Sanskrit|"
    r"Kannada|Tamil|English|Portuguese|Greek|Latin|Old Ka|OKa)\b"
)
# What a bracket says about the origin of the word, and what it says about other words and books.
ORIGIN = re.compile(rf"(?:[A-Z]{{2,}}[\w. ]* )?\??\s*<|from {LANGUAGES}|(?:\?\s*)?(?:and )?cf\. (?:also )?(?:mod\. )?{LANGUAGES}|ref\. to")
REMARK = re.compile(
    r"(?:and |but )?cf\.|(?:and |but )?(?:see )?also called|q\.\s?v|.*\bq\.\s?v\b|.*\brecorded\b|.*\bBühler\b|"
    r".*\b(?:archaic|modern|older) (?:form|variant)|(?:[A-Z][^;]*[ ,]|)\d{4}[a-z]?(?:-\d+)?\s*:|"
    r"[A-Z][\w.’&, -]* \d{4}[a-z]?(?:$|,)"
)


def analysis_parentheticals(text: str) -> tuple[str, list[str], list[str]]:
    """Take the origin of the word, its references and the words to compare out of the brackets."""
    analyses: list[str] = []
    notes: list[str] = []

    def replace(match: re.Match[str]) -> str:
        value = canonical(match.group())[1:-1]
        plain = value.casefold()
        if plain in {"christian usage", "formal speech"}:
            notes.append(value)
            return " "
        kept: list[str] = []
        origin = False
        # The parts of a bracket: "Thalictrum javanicum; Hooker 1872-97: I, 13; < kotti+muḷḷu, ‘crest+thorn’".
        for part in re.split(
            r"\s*;\s*(?![^()]*\))|,\s*(?=\??\s*<)|,\s(?=[A-Z][\w.&’ -]+ \d{4}(?:-\d+)?\s*:)", value,
        ):
            part = re.sub(r"^[,;:«]+\s*(?=\S)", "", part)
            if not part or re.fullmatch(r"q\.\s?v\.?", part, re.I):
                continue
            if ORIGIN.match(part) or re.search(r"\w\)?\s?\+\s?\(?\w.*‘", part) or (origin and "‘" in part[:2]):
                analyses.append(part)
                origin = True
            elif REMARK.match(part):
                notes.append(part)
                origin = False
            else:
                kept.append(part)
                origin = False
        return f" ({'; '.join(kept)}) " if kept else " "

    gloss = re.sub(r"\([^()]*(?:\([^()]*\)[^()]*)*\)", replace, close_brackets(text))
    return canonical(gloss), analyses, notes


def mend_analysis(analysis: str, words: Counter[str]) -> str:
    """The plus signs that the OCR read as t, on both sides of an analysis, and its other slips:
    ``< a:netthafti, ‘elephantthamler`` is ``< a:ne+haṭṭi, ‘elephant+hamlet’``."""
    def known(word: str) -> bool:
        return words[word.casefold()] > 1

    def mend(token: re.Match[str]) -> str:
        word = token.group()
        if known(word):
            return word
        if token.string[token.start() - 1] == "+" and word[0] == "t" and known(word[1:]):
            return word[1:]
        if token.string[token.end():token.end() + 1] == "+" and word[-1] == "t" and known(word[:-1]):
            return word[:-1]
        places = [
            at for at, letter in enumerate(word)
            if letter == "t" and at > 1 and known(word[:at]) and known(word[at + 1:])
        ]
        return f"{word[:places[0]]}+{word[places[0] + 1:]}" if places else word

    analysis = re.sub(r"\s*\+\s*", "+", re.sub(r"[‘ʻ“]*[‘ʻ]", "‘", analysis))
    parts = re.split(r"(‘[^‘’“”]*)", analysis)
    for at in range(1, len(parts), 2):
        part = re.sub(r"hamle(?:r[tť]?|t{2}|tť|ť|r’t|)(?=[+’,; ]|$)", "hamlet", parts[at])
        part = re.sub(r"\+t (?=[a-z]{3})", "+", part)
        part = re.sub(
            r"([a-z]{3,})t (?=[a-z]{3})",
            lambda word: f"{word[1]}+" if known(word[1]) and not known(word[1] + "t") else word[0], part,
        )
        parts[at] = re.sub(r"[A-Za-z]{4,}", mend, part)
    english = " ".join(parts[1::2])
    for at in range(0, len(parts) - 1, 2):
        part = parts[at]
        if not re.match(r"[<«]", part) or re.search(r"\b(?:Skt|Ka|Ta|Ma|Te|Pers|Eng|Port|Hind)\.", part):
            continue
        # Badaga has no t before another consonant.
        part = re.sub(r"[tṭ]?f+[tṭf]*|[tṭ]+f+[tṭf]*", "ṭṭ", part)
        part = re.sub(r"(?<=[\w:)])t(?=[bdḍghjkmnpsv]\w)", "+", part)
        part = re.sub(r"(?<=\+)t ?(?=[bdḍghjkmnpsv]\w)", "", part)
        if re.search(r"hamlet|camp", english):
            part = re.sub(r"\bhatti\b", "haṭṭi", part)
        if re.search(r"mountain|hill", english):
            part = re.sub(r"\b([Bb])e[tṭ]+([au])\b", r"\1eṭṭ\2", part)
        if re.search(r"stream|river", english):
            part = re.sub(r"\bhalla\b", "haḷḷa", part)
        parts[at] = part
    analysis = re.sub(r"^[<«](?:\s*[<«])*\s*", "< ", "".join(parts))
    analysis = re.sub(r"\++", "+", analysis)
    if "’" not in analysis[analysis.rfind("‘"):] and "‘" in analysis:
        analysis = re.sub(r"[)\s]*$", "’", analysis, count=1)
    return analysis


def cited_words(text: str) -> str:
    """The letters of the Badaga words within an English text, repaired like those of the heads."""
    def repair(word: re.Match[str]) -> str:
        value = word.group()
        if not re.search(r"[a-z]", value) or not re.search(r"[:ṭḍṇḷ]", value[:-1]):
            return value
        for pattern, letters in DOTTED_LETTERS[:-3]:
            value = re.sub(pattern, letters, value)
        return value

    return re.sub(r"[^\W\d_][^\W\d_:]*(?::[^\W\d_]+)*:?", repair, text)


def tidy_meaning(text: str) -> str:
    """Repair sense numbers, misread words and the punctuation around what was taken out."""
    words = readings()[""]
    text = re.sub(
        r"(?<![\w:’'-])€?[A-Za-z]+(?![\w:’'-])", lambda word: words.get(word.group(), word.group()), text,
    )
    text = re.sub(r"(?<!\w)(?:1l|l|I)\.\s*(?=\w.*\b2\.)", "1. ", text)
    text = re.sub(r"(?<!\w)la\.\s*(?=.*\b1b\.)", "1a. ", text)
    text = re.sub(r"(?<![\w.])(\d)\.(?=[^\W\d_])", r"\1. ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([;:,])(?:\s*[;:,])+", r"\1", text)
    return cited_words(canonical(text).strip(" ,;:.-/"))


def definition_parts(entry: Entry) -> tuple[str, tuple[str, ...], str, str]:
    text = article_text(entry)
    match = LABEL.search(text[:320])
    if entry.label == "base.":
        special = re.search(r"(?:deictic base|remote deictic|INTERR base)", text, re.I)
        definition = text[special.end():] if special else text[len(entry.head):]
    elif entry.label == "sfx.":
        special = re.search(
            r"(?:(?:ACC|GEN|DAT|NEG|NOM|LOC|HORT|HYP|IMPER|OBLIG|OPT|S1|S2|"
            r"infinitive|INTERR)\s+)?sfx\.?",
            text,
            re.I,
        )
        definition = text[special.end():] if special else text[len(entry.head):]
    elif entry.label == "adj.p." and "final of adjectival participles" in text.casefold():
        definition = text[len(entry.head) + 1:]
    else:
        definition = text[match.end():] if match else text[len(entry.head) + 1:]
    definition = definition.lstrip(" .,;:-")
    tags = list(POS_TAGS.get(entry.label, ()))
    for label_match in INNER_LABEL.finditer(definition):
        for tag in POS_TAGS.get(normalize_label(label_match.group("label")), ()):
            if tag not in tags:
                tags.append(tag)
    if entry.label == "base.":
        source_text = entry.raw_entry.casefold()
        tags.append(
            "demonstrative"
            if "deictic" in source_text or "remote" in source_text
            else "interr"
        )
    if DONOR.search(definition) or re.fullmatch(r"\([^()]+\)", entry.head):  # (coffee)
        tags.append("loanword")
    lower = definition.casefold()
    for needle, tag in (
        ("archaic", "archaic"), ("modern", "modern"),
        ("colloquial", "colloquial"), ("poetic", "poetic"),
    ):
        if needle in lower:
            tags.append(tag)
    cleaned, analyses, notes = analysis_parentheticals(definition)
    cleaned = tidy_meaning(INNER_LABEL.sub(" ", " " + cleaned))
    if not cleaned and entry.label == "sfx.":
        case = re.search(
            r"\b(ACC|GEN|DAT|NEG|NOM|LOC|HORT|HYP|IMPER|OBLIG|OPT|S1|S2|"
            r"infinitive)\s+sfx\b",
            entry.raw_entry,
            re.I,
        )
        if case:
            cleaned = canonical(case.group(1)).lower() + " suffix"
    return (
        cleaned,
        tuple(dict.fromkeys(tags)),
        cited_words("; ".join(dict.fromkeys(analyses))),
        cited_words("; ".join(dict.fromkeys(notes))),
    )


def cross_reference_key(value: str, *, collapse_geminates: bool = False) -> str:
    """Normalize a printed head only enough to match OCR variants of a cross-reference."""
    value = unicodedata.normalize("NFD", canonical(value).casefold())
    value = "".join(character for character in value if not unicodedata.combining(character))
    value = re.sub(r"[^a-z0-9]+", "", value).replace("f", "t")  # ṭ is often read as f
    if collapse_geminates:
        value = re.sub(r"([bcdfghjklmnpqrstvwxyz])\1+", r"\1", value)
    return value


PLACES = r"(?:above|over\s?leaf|opposite|below)"


def referred_forms(entry: Entry, gloss: str) -> list[str]:
    """The heads that an article names instead of a meaning: ``cf. overleaf, ukku/ uggu/ hukku``."""
    if entry.label != "cf.":
        return []
    value = re.sub(rf"^{PLACES}\b\W*|\W*\b{PLACES}$|\([^()]*\)", "", gloss, flags=re.I)
    return [canonical(form) for form in re.split(r"[/,;]", value) if form.strip()]


@dataclass
class Article:
    """One printed article as the importer reads it."""

    entry: Entry
    forms: list[str]
    gloss: str
    tags: list[str]
    analysis: str
    notes: str
    links: list[str]
    second_choices: list[str]
    invalid: list[str]
    dbia: list[str]
    status: str = "ingested"
    reason: str = ""
    same_as: "Article | None" = None

    @property
    def key(self) -> str:
        return self.entry.key

    @property
    def word_class(self) -> list[str]:
        return [tag for tag in self.tags if tag in WORD_CLASS_TAGS]

    @property
    def is_name(self) -> bool:
        return self.entry.label == "np." or (
            self.entry.label in {"idem.", "cf."}
            and self.same_as is not None and self.same_as.is_name
        )

    def keys(self, collapse: bool = False) -> set[str]:
        return {cross_reference_key(form, collapse_geminates=collapse) for form in self.forms} - {""}


def resolve_references(articles: Sequence[Article]) -> None:
    """Give an article that only points to another one the meaning and word class of that article.

    ``idem.`` repeats the article before it.  ``cf.`` names another head, mostly on the same or the
    next page, so the nearest article with that head is meant.
    """
    by_key: dict[bool, dict[str, list[int]]] = {False: {}, True: {}}
    for index, article in enumerate(articles):
        for collapse, table in by_key.items():
            for key in article.keys(collapse):
                table.setdefault(key, []).append(index)

    def adopt(article: Article, source: Article) -> None:
        article.same_as = source
        article.gloss = source.gloss
        article.tags = list(dict.fromkeys([
            *article.word_class, *source.word_class,
            *(tag for tag in article.tags if tag not in WORD_CLASS_TAGS),
        ]))

    waiting = []
    for index, article in enumerate(articles):
        if article.entry.label == "idem.":
            if not article.gloss and index:
                waiting.append(index)
        elif article.entry.label == "cf.":
            waiting.append(index)
    pending = set(waiting)
    for _ in range(4):  # a reference may lead to another reference
        for index in waiting:
            if index not in pending:
                continue
            article = articles[index]
            if article.entry.label == "idem.":
                # Another word may stand between the two in alphabetical order.
                shared = [
                    other for other in range(index - 1, max(index - 7, -1), -1)
                    if article.keys(True) & articles[other].keys(True)
                ]
                target = shared[0] if shared else index - 1
                if target in pending:
                    target = None
            else:
                named = referred_forms(article.entry, article.gloss)
                target = None
                capital = article.forms[0][:1].isupper()
                # First a head with the same capital or small letter: Osatti is a place, osatti 'above'.
                for alike, collapse in ((True, False), (True, True), (False, False), (False, True)):
                    wanted = {
                        cross_reference_key(form, collapse_geminates=collapse)
                        for form in [*named, *article.forms]
                    } - {""}
                    found = {
                        other for key in wanted for other in by_key[collapse].get(key, ())
                        if other != index and articles[other].gloss
                        and articles[other].entry.label != "cf."
                        and (not alike or articles[other].forms[0][:1].isupper() == capital)
                    }
                    named_keys = {
                        cross_reference_key(form, collapse_geminates=collapse) for form in named
                    }
                    if found:
                        target = min(found, key=lambda other: (
                            -len(named_keys & articles[other].keys(collapse)),
                            abs(other - index), other > index,
                        ))
                        break
                if target in pending:
                    target = None
            if target is not None:
                adopt(article, articles[target])
                pending.discard(index)


def same_meaning(first: str, second: str, likeness: float) -> bool:
    keys = [re.sub(r"[\W_]+", " ", gloss.casefold()).strip() for gloss in (first, second)]
    return keys[0] == keys[1] or difflib.SequenceMatcher(None, *keys).ratio() >= likeness


@dataclass
class Lexeme:
    """The articles that print one word, one under each of its alternate forms."""

    lead: Article
    rows: dict[str, tuple[str, str]] = field(default_factory=dict)  # form key -> (row key, form)
    links: list[str] = field(default_factory=list)
    second_choices: list[str] = field(default_factory=list)


def row_keys(article: Article) -> list[tuple[str, str]]:
    return [
        (article.key if not index else f"{article.key}:variant:{index}", form)
        for index, form in enumerate(article.forms)
    ]


def gather_lexemes(articles: Sequence[Article]) -> tuple[list[Lexeme], dict[str, str]]:
    """Put the articles that repeat a word under its alternate forms together.

    The dictionary prints ``akki/hakki`` once under each form.  Two articles are the same word when
    each names the head of the other, with the same meaning and word class, or when one only refers
    to the other.  Returns the words and the retired row keys with the keys that replace them.
    """
    def key_of(form: str) -> str:
        """A form without the marks that the OCR confuses, among them the doubling of a letter."""
        key = cross_reference_key(form.replace(":", "9"), collapse_geminates=True)
        return re.sub(r"(?<![a-z])9|9(?=9)", "", key) or form

    lexemes: list[Lexeme] = []
    by_form: dict[str, list[Lexeme]] = {}
    of_article: dict[str, Lexeme] = {}
    retired: dict[str, str] = {}
    # An article that refers to another one may stand before it.
    ingested = [article for article in articles if article.status == "ingested"]
    for article in sorted(ingested, key=lambda article: article.entry.label == "cf."):
        keys = [key_of(form) for form in article.forms]
        target = None
        for candidate in by_form.get(keys[0], ()):
            lead = candidate.lead
            # Two articles with a single form are homonyms or two places of one name.
            likeness = 0.97 if len(article.forms) == len(lead.forms) == 1 else (
                0.5 if set(keys) == set(map(key_of, lead.forms)) else 0.7
            )
            if (
                (key_of(lead.forms[0]) in keys or article.same_as is lead)
                and (not article.word_class or not lead.word_class
                     or set(article.word_class) & set(lead.word_class))
                and same_meaning(article.gloss, lead.gloss, likeness)
            ):
                target = candidate
                break
        if target is None and article.entry.label in {"cf.", "idem."} and article.same_as is not None:
            candidate = of_article.get(article.same_as.key)
            if candidate and set(keys) & candidate.rows.keys():
                target = candidate
        if target is None:
            target = Lexeme(article)
            lexemes.append(target)
        of_article[article.key] = target
        for (row_key, form), key in zip(row_keys(article), keys):
            if key in target.rows and target.lead is not article:
                retired[row_key] = target.rows[key][0]
                continue
            # The alternates of one article stay apart even when only a doubled letter differs.
            target.rows[row_key if key in target.rows else key] = (row_key, form)
            by_form.setdefault(key, []).append(target)
        if not target.links:
            target.links, target.second_choices = article.links, article.second_choices
    place = {article.key: number for number, article in enumerate(articles)}
    return sorted(lexemes, key=lambda lexeme: place[lexeme.lead.key]), retired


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
    tags: Sequence[str] = (),
) -> list[str]:
    return [
        LANGUAGE_ID, parameter, form, gloss, "", "", notes, source, "", etymology,
        entry_key, variant_of_key, "", derivation_parent_keys, " ".join(dict.fromkeys(tags)),
    ]


def parents(lexeme: Lexeme) -> tuple[str, str]:
    """The older word of a simple word, and the older words of the parts of a compound or phrase."""
    lead = lexeme.lead
    first = FIRST_ORIGIN.get(lead.key)
    cited = [MISCITED.get((lead.key, link), link) for link in lexeme.links]
    links = [f"id:d{link}" for link in sorted(cited, key=lambda link: link != first)]
    if lead.is_name or not links:  # a name does not descend from the words that it is made of
        return "", ""
    parts = [f"id:d{link}" for link in cited if link not in lexeme.second_choices]
    if " " in lead.forms[0] or "+" in lead.analysis or (
        len(parts) > 1 and lead.key not in TWO_ORIGINS
    ):
        return "", "|".join(parts)
    return links[0].removeprefix("id:"), "|".join(links[1:])


def read_articles(
    entries: Sequence[Entry],
    valid_dedr: dict[str, str],
    corrections: dict[str, OcrCorrection],
) -> list[Article]:
    articles = []
    for entry in entries:
        head = canonical(entry.head)
        forms = split_forms(readings().get(entry.key, {}).get(head, head))
        gloss, parsed_tags, analysis, notes = definition_parts(entry)
        correction = corrections.get(entry.key)
        reviewed = bool(correction and correction.status in {"accepted", "corrected"})
        if reviewed and correction is not None:
            forms[0] = correction.form or forms[0]
            gloss = correction.gloss or gloss
            notes = correction.notes or notes
            if correction.pos:
                corrected_label = normalize_label(correction.pos)
                parsed_tags = tuple(POS_TAGS.get(corrected_label, parsed_tags))
        text = join_lines(line.text for line in entry.lines)
        for misread, reading in readings().get(entry.key, {}).items():
            text = text.replace(misread, reading)
        links, second_choices, invalid, link_uncertain = dedr_links(text, valid_dedr)
        tags = list(parsed_tags) + ([] if reviewed else ["uncertain"])
        if link_uncertain:
            tags.append("uncertain")
        if len(forms) > 1 or entry.label == "idem.":
            tags.append("alternate")
        articles.append(Article(
            entry, forms, gloss, tags, analysis, notes, links, second_choices, invalid,
            dbia_numbers(text),
        ))
        if correction and correction.status in {"illegible", "skipped"}:
            articles[-1].status = "correction-excluded"
            articles[-1].reason = f"review overlay status: {correction.status}"
    words = Counter(
        word.casefold() for article in articles for word in set(re.findall(r"[A-Za-z]+", article.gloss))
    )
    for article in articles:
        article.analysis = mend_analysis(article.analysis, words)
    resolve_references(articles)
    for article in articles:
        if any("�" in form for form in article.forms):
            article.status, article.reason = "corrupt", "replacement character in OCR head"
        elif article.entry.label == "note":
            article.status, article.reason = "remark", "remark on a sound, not a word"
        elif not article.forms or not article.gloss:
            article.status = "corrupt"
            article.reason = "empty parsed form or lexical definition"
    return articles


def printed_etymology(article: Article) -> str:
    """The analysis of an article and the works that it cites."""
    return "; ".join(filter(None, (
        article.analysis,
        article.links and "Hockings and Pilot-Raichoor cite DEDR " + ", ".join(
            re.sub(r"^a(?=\d)", "App. ", link)
            + (f" (the word is in {right})" if (right := MISCITED.get((article.entry.key, link))) else "")
            for link in article.links
        ),
        article.dbia and "Hockings and Pilot-Raichoor cite DBIA " + ", ".join(article.dbia),
        article.invalid and "Unresolved printed DEDR citation(s): " + ", ".join(article.invalid),
    )))


def build_rows(
    entries: Sequence[Entry],
    valid_dedr: dict[str, str],
    corrections: dict[str, OcrCorrection] | None = None,
) -> tuple[list[list[str]], list[dict[str, str]]]:
    articles = read_articles(entries, valid_dedr, corrections or {})
    lexemes, retired = gather_lexemes(articles)
    rows: list[list[str]] = []
    for lexeme in lexemes:
        lead = lexeme.lead
        parameter, derivation = parents(lexeme)
        (first_key, first_form), *others = lexeme.rows.values()
        rows.append(rich_row(
            parameter, first_form, lead.gloss, source_of(lead.entry), notes=lead.notes,
            etymology=printed_etymology(lead), entry_key=first_key,
            derivation_parent_keys=derivation,
            tags=[*lead.tags, *(["alternate"] if others else [])],
        ))
        for key, form in others:
            rows.append(rich_row(
                "", form, lead.gloss, source_of(lead.entry), notes=lead.notes,
                etymology=f"Printed alternate of {first_form}", entry_key=key,
                variant_of_key=first_key, tags=[*lead.tags, "alternate"],
            ))
    audit = [audit_record(article, retired.get(article.key, "")) for article in articles]
    return rows, audit


def source_of(entry: Entry) -> str:
    return f"{SOURCE_ID}[p. {entry.printed_page}, col. {entry.column}]"


def audit_record(article: Article, merged_into: str = "") -> dict[str, str]:
    entry = article.entry
    return {
        "Status": article.status,
        "Reason": f"repeats {merged_into}" if merged_into and not article.reason else article.reason,
        "Review_State": "needs_transcription_review",
        "Review_Reason": (
            "fresh unreviewed OCR; plain t/d/n/l may conceal a lost printed retroflex dot"
        ),
        "Entry_Key": entry.key,
        "PDF_Page": str(entry.pdf_page),
        "Printed_Page": str(entry.printed_page),
        "Column": str(entry.column),
        "Top": str(entry.top),
        "Raw_OCR": entry.raw_entry,
        "Raw_Head": entry.head,
        "Form": article.forms[0] if article.forms else "",
        "Variants": "|".join(article.forms[1:]),
        "POS": entry.label,
        "Gloss": article.gloss,
        "Tags": " ".join(dict.fromkeys(article.tags)),
        "Reference": source_of(entry),
        "DEDR_IDs": "|".join(article.links),
        "Unresolved_DEDR_IDs": "|".join(article.invalid),
        "Etymology": printed_etymology(article),
        "OCR_Confidence": f"{entry.confidence:.2f}",
    }


def write_csv(path: Path, rows: Sequence[Sequence[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)


def write_audit(path: Path, rows: Sequence[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def renew_fingerprints(corrections: Path, audit: Path) -> None:
    """Tie the review decisions to the audit parsed anew from the text on which they were made."""
    fingerprints = audit_fingerprints(audit)
    with corrections.open(encoding="utf-8", newline="") as stream:
        rows = [dict(row, Audit_Fingerprint=fingerprints[row["Entry_Key"]]) for row in csv.DictReader(stream)]
    with corrections.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CORRECTION_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def report(rows: Sequence[Sequence[str]], audit: Sequence[dict[str, str]]) -> str:
    statuses = Counter(row["Status"] for row in audit)
    return "\n".join((
        f"raw dictionary articles: {len(audit):,}",
        f"installed rich rows: {len(rows):,}",
        f"ingested articles: {statuses['ingested']:,}",
        f"corrupt/excluded articles: {statuses['corrupt']:,}",
        f"linked DEDR articles: {sum(bool(row['DEDR_IDs']) for row in audit):,}",
        f"unlinked articles: {sum(not row['DEDR_IDs'] and row['Status'] == 'ingested' for row in audit):,}",
        f"articles with printed alternates: {sum(bool(row['Variants']) for row in audit):,}",
        f"unresolved DEDR citations: {sum(bool(row['Unresolved_DEDR_IDs']) for row in audit):,}",
        f"unique stable entry keys: {len({row['Entry_Key'] for row in audit}):,}",
    ))


def parse_page_spec(spec: str | None) -> list[int]:
    if not spec:
        return [
            page for page in range(FIRST_PDF_PAGE, LAST_PDF_PAGE + 1)
            if page not in INSERTED_BLANK_PDF_PAGES
        ]
    pages: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            start, end = map(int, part.split("-", 1))
            pages.update(range(start, end + 1))
        else:
            pages.add(int(part))
    return sorted(pages - INSERTED_BLANK_PDF_PAGES)


def printed_page_for(pdf_page: int) -> int:
    """Map scan leaves to printed dictionary pages.

    The first two unnumbered leaves are dictionary pages 1-2. Two additional
    blank scan leaves occur at PDF pages 443-444 between printed pp. 422-423;
    they are not part of the printed pagination and are excluded from OCR.
    """
    if pdf_page in INSERTED_BLANK_PDF_PAGES:
        raise ValueError(f"PDF page {pdf_page} is an inserted blank leaf")
    return pdf_page - (20 if pdf_page < min(INSERTED_BLANK_PDF_PAGES) else 22)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, nargs="?")
    parser.add_argument(
        "--from-audit", action="store_true",
        help="parse the OCR text that the audit keeps and install the word list; needs no PDF",
    )
    parser.add_argument("--pages", help="PDF pages for diagnostics, e.g. 21-25,50")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dedr-params", type=Path, default=DATA_ROOT / "data/dedr/params.csv")
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--corrections", type=Path, default=DEFAULT_CORRECTIONS)
    parser.add_argument("--install", action="store_true")
    args = parser.parse_args(argv)
    if args.from_audit:
        entries = entries_from_audit(args.audit)
        valid_dedr = read_valid_dedr(args.dedr_params)
        corrections = load_corrections(args.corrections, args.audit)
        rows, audit = build_rows(entries, valid_dedr, corrections)
        write_audit(args.audit, audit)
        renew_fingerprints(args.corrections, args.audit)
        write_csv(DEFAULT_INSTALL, rows)
        print(report(rows, audit))
        return 0
    if not args.pdf:
        parser.error("give the PDF, or --from-audit")
    args.pdf = args.pdf.expanduser().resolve()
    if not args.pdf.exists():
        parser.error(f"PDF not found: {args.pdf}")
    if not shutil.which("tesseract"):
        parser.error("tesseract is not installed or not on PATH")

    pages = parse_page_spec(args.pages)
    jobs = [(str(args.pdf), page, str(args.cache_dir)) for page in pages]
    page_data: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(ocr_page, job): job[1] for job in jobs}
        for completed, future in enumerate(as_completed(futures), 1):
            page, data = future.result()
            page_data[page] = data
            if completed % 10 == 0 or completed == len(jobs):
                print(f"OCR pages: {completed}/{len(jobs)}", file=sys.stderr, flush=True)

    entries, layout = extract_entries(page_data.values())
    entries = place_missed_heads(entries)
    valid_dedr = read_valid_dedr(args.dedr_params)
    rows, audit = build_rows(entries, valid_dedr)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview = args.output_dir / "hockings_badaga_import.csv"
    write_csv(preview, rows)
    write_audit(args.audit, audit)
    corrections = load_corrections(args.corrections, args.audit)
    if corrections:
        rows, _ = build_rows(entries, valid_dedr, corrections)
    if layout:
        write_audit(args.output_dir / "hockings_badaga_layout_exclusions.csv", layout)
    (args.output_dir / "hockings_badaga_report.txt").write_text(
        report(rows, audit) + "\n", encoding="utf-8"
    )
    if args.install:
        write_csv(DEFAULT_INSTALL, rows)
        print(f"installed {DEFAULT_INSTALL}")
    print(report(rows, audit))
    print(f"saved review decisions: {len(corrections)}")
    print(f"audit: {args.audit}")
    print(f"preview: {preview}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
