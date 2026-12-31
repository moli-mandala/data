"""Parse Emeneau & Burrow's *Dravidian Borrowings from Indo-Aryan*.

The checked-in text is OCR extracted from a two-column scan.  Most dictionary
entries are linear; a small set of entry numbers were placed after their text
by the PDF extractor.  Exact, unique opening phrases repair those boundaries,
and ``parse_audit.csv`` records the result of every extraction.

Each DBIA article is a form-less loan set.  ``data/dravidian-loan-sets.csv``
holds the donor of every set; the build links the words of a settled set to
that donor as loans (see ``dravidian_loans.py``).  Only the sets left open
there get a loan comparison here, if they name an Indo-Aryan entry.
"""

from __future__ import annotations

import csv
import html
import re
import unicodedata
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOAN_SETS = HERE.parent / "dravidian-loan-sets.csv"

BORROWER_LANGUAGES = {
    "Ta": "Tam",
    "Ma": "Mal",
    "Ko": "Kota",
    "To": "Toda",
    "Ka": "Kannada",
    "Kod": "Kodagu",
    "Koḍ": "Kodagu",
    "Tu": "Tulu",
    "Te": "Telugu",
    "Kol": "Kolami",
    "Nk": "Naikri",
    "Pa": "Parji",
    "Ga": "Gadaba",
    "Go": "Gondi",
    "Konda": "Konda",
    "Kui": "Kui",
    "Kuwi": "Kuwi",
    "Kur": "Kurux",
    "Malt": "Malto",
    "Br": "Brahui",
    # The addendum's Koi item is explicitly compared with DED 256 and belongs
    # with the Koya material conventionally represented under Gondi here.
    "Koi": "Gondi",
}

DONOR_LABELS = (
    "Skt", "Pkt", "Pali", "Pa", "Ap", "Mar", "H", "Beng", "Guj",
    "OMar", "Or", "Panj", "Bihari",
)

_BORROWER_RE = re.compile(
    r"(?<![\w])(" + "|".join(map(re.escape, sorted(BORROWER_LANGUAGES, key=len, reverse=True)))
    + r")[.,]\s*"
)
_DONOR_RE = re.compile(
    r"(?<![\w])(" + "|".join(map(re.escape, sorted(DONOR_LABELS, key=len, reverse=True)))
    + r")[.,]?\s+"
)
_ENTRY_RE = re.compile(
    r"(?m)^(\d{1,3})\s*([a-z])?\s+"
    r"(?=(?:" + "|".join(map(re.escape, sorted(BORROWER_LANGUAGES, key=len, reverse=True)))
    + r")\b[.,]?)"
)

# The PDF's two-column text layer displaced these numbers to the end of a neighbouring column.
# The anchors are exact, unique entry openings confirmed against the printed ordering/indexes.
BOUNDARY_REPAIRS = {
    "Ta. arankam island formed": "18 Ta. arankam island formed",
    "Ta. allam, nallam ginger": "22 Ta. allam, nallam ginger",
    "Ta. asti property, wealth": "40 Ta. asti property, wealth",
    "Ta. ukkirāņam storehouse": "43 Ta. ukkirāņam storehouse",
    "Ta. ūmattai, ūmattam": "51 Ta. ūmattai, ūmattam",
    "Ta. kēļi fun, jest": "113 Ta. kēļi fun, jest",
    "Ta. komaram inspiration": "124 Ta. komaram inspiration",
    "Ta. (Irawati Karve": "135 Ta. (Irawati Karve",
    "Ta. tuti (-pp-, -tt-)": "212 Ta. tuti (-pp-, -tt-)",
    "30 Ta. mutta-kkācu": "300 Ta. mutta-kkācu",
}

ENGLISH_STARTERS = {
    "a", "an", "and", "as", "at", "be", "being", "but", "by", "cf",
    "for", "from", "id", "in", "into", "is", "made", "name", "not",
    "of", "on", "or", "perhaps", "the", "to", "used", "with", "without",
    "one", "kind", "state", "act", "that", "which", "this", "same",
}

# Four donor heads are joined directly to the following English gloss in the
# PDF text layer.  These are mechanical repairs verified from the surrounding
# source transcription, not linguistic normalizations.
DONOR_HEAD_REPAIRS = {
    "samayaopportunity": "samaya",
    "arthaaim": "artha",
    "vihārawalking": "vihāra",
    "piņdārareligious": "piņdāra",
}


def folded(value: str) -> str:
    """Accent/punctuation-insensitive key, including recurring OCR glyphs."""
    value = value.casefold().translate(str.maketrans({
        "ſ": "s", "ş": "s", "ș": "s", "ç": "s", "ț": "t", "ņ": "n",
        "ļ": "l", "đ": "d", "ł": "l", "ŋ": "n",
    }))
    value = "".join(
        char for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"
    )
    return re.sub(r"[^a-z]+", "", value)


def dictionary_region(raw: str) -> str:
    start = raw.index("\n1 Ta") + 1
    end = raw.index("## p. 63", start)
    region = raw[start:end]
    for source, replacement in BOUNDARY_REPAIRS.items():
        if region.count(source) != 1:
            raise ValueError(f"DBIA boundary repair anchor is not unique: {source!r}")
        region = region.replace(source, replacement, 1)
    return region


def extract_entries(raw: str):
    """Return monotonically numbered entries recoverable from the OCR stream."""
    region = dictionary_region(raw)
    matches = []
    last_key = (0, "")
    for match in _ENTRY_RE.finditer(region):
        number = int(match.group(1))
        letter = match.group(2) or ""
        # Index/citation numbers can begin a physical OCR line.  Actual entry
        # heads are monotonic, so this cheaply rejects those false positives.
        key = (number, letter)
        if last_key < key and number <= 337:
            matches.append(match)
            last_key = key

    entries = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(region)
        text = region[match.end():end]
        text = re.sub(r"^##.*$", " ", text, flags=re.MULTILINE)
        text = text.replace("\f", " ")
        text = re.sub(r"\[\s*\d+\s*\]", " ", text)
        text = re.sub(r"-\s*\n\s*(?=[a-z])", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        page_matches = list(re.finditer(r"## p\.\s*(\d+)", region[:match.start()]))
        page = page_matches[-1].group(1) if page_matches else "9"
        entries.append((int(match.group(1)), match.group(2) or "", page, text))
    return entries


def donor_boundary(text: str) -> int:
    slash = re.search(r"/\s*(?:\?|<)?\s*(?=(?:" + "|".join(DONOR_LABELS) + r")\b)", text)
    if slash:
        return slash.start()
    donor = _DONOR_RE.search(text)
    return donor.start() if donor else len(text)


def first_form(clause: str) -> str:
    """Extract one safe citation form from a semicolon-delimited clause."""
    clause = clause.strip(" /.,")
    clause = re.sub(r"^\([^)]*\)\s*", "", clause)
    match = re.match(r"([?*]?[\w'’:.·āīūēōṛṝḷḹṃṁḥṅñṭḍṇśṣçşșțņļſăäöüãẽĩõũ-]+)", clause)
    if not match:
        return ""
    form = match.group(1).strip("?.,")
    form = DONOR_HEAD_REPAIRS.get(form, form)
    if folded(form) in ENGLISH_STARTERS or len(folded(form)) < 1:
        return ""
    return unicodedata.normalize("NFC", form)


def borrower_forms(text: str):
    boundary = donor_boundary(text)
    borrower_text = text[:boundary]
    markers = list(_BORROWER_RE.finditer(borrower_text))
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(borrower_text)
        span = borrower_text[marker.end():end].strip()
        language = BORROWER_LANGUAGES[marker.group(1)]
        # Semicolons are ambiguous in DBIA: they can introduce another lemma, another sense, or
        # ordinary English prose.  Only the first citation form of each explicitly labelled
        # language span is safe to publish automatically; all later material remains searchable
        # in the preserved span and full-entry transcription for future manual expansion.
        form = first_form(span)
        if form:
            yield language, form, span


def donor_candidates(text: str):
    donor_text = text[donor_boundary(text):]
    candidates = []
    for marker in _DONOR_RE.finditer(donor_text):
        form = first_form(donor_text[marker.end():])
        if form and folded(form):
            candidates.append((marker.group(1), form))
    return candidates


def comparison_confidence(text: str) -> str:
    """Represent DBIA's own degree of commitment without strengthening it."""
    boundary = donor_boundary(text)
    # Qualifiers such as "Prob. Skt." normally occur immediately before the
    # donor label, so retain a short left context without scanning unrelated
    # question marks in the Dravidian citation spans.
    donor = text[max(0, boundary - 40):]
    if re.search(r"(?:^|[/[(;]\s*)\?", donor, re.IGNORECASE):
        return "low"
    if re.search(r"\b(?:perhaps|prob(?:ably)?\.?|possible|possibly)\b", donor, re.IGNORECASE):
        return "medium"
    return "high"


def write_outputs():
    raw = (HERE / "dbia.txt").read_text(encoding="utf-8")
    entries = extract_entries(raw)
    with LOAN_SETS.open(encoding="utf-8", newline="") as handle:
        loan_sets = {row["Set_ID"]: row for row in csv.DictReader(handle)}
    found_numbers = {number for number, _letter, _page, _text in entries}

    params = []
    forms = []
    comparisons = []
    audit = []
    for number, letter, page, text in entries:
        entry_id = f"dbia{number}{letter}"
        source = f"dbia[p. {page}, no. {number}{letter}]" if page else f"dbia[no. {number}{letter}]"
        escaped = html.escape(text)
        etymology = f"<html><body><p>{escaped}</p></body></html>"
        # This is a grouping node for the attested Dravidian loan reflexes.  A
        # donor form in this field would incorrectly display an IA item as a
        # Proto-Dravidian reconstruction, so its headword is intentionally blank.
        params.append([entry_id, "", "PDr", etymology, ""])

        loan_set = loan_sets[entry_id]
        if loan_set["Decision"] == "open" and loan_set["Donor_ID"]:
            comparisons.append([
                f"dbia:{entry_id}:{loan_set['Donor_ID']}",
                entry_id,
                loan_set["Donor_ID"],
                "loan",
                "entry-from-compared",
                comparison_confidence(text),
                source,
                text,
            ])

        emitted = 0
        for form_index, (language, form, span) in enumerate(borrower_forms(text), 1):
            key = f"dbia-{number}{letter}-{language}-{form_index}"
            forms.append([
                language, entry_id, form, span, "", "", "", source, "", "",
                key, "", "", "", "loanword",
            ])
            emitted += 1
        audit.append([
            entry_id, number, letter, page, "extracted", emitted,
            " | ".join(form for _lang, form in donor_candidates(text)),
        ])

    for missing in sorted(set(range(1, 338)) - found_numbers):
        audit.append([
            f"dbia{missing}", missing, "", "",
            "OCR entry boundary not recoverable", 0, "",
        ])

    def write(name, header, rows):
        with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if header:
                writer.writerow(header)
            writer.writerows(rows)

    write("params.csv", None, params)
    write("forms.csv", None, forms)
    write("comparisons.csv", [
        "ID", "Entry_ID", "Compared_Entry_ID", "Relation", "Direction",
        "Confidence", "Source", "Evidence",
    ], comparisons)
    write(
        "parse_audit.csv",
        ["DBIA_ID", "Number", "Letter", "Page", "Decision", "Forms", "Candidates"],
        audit,
    )
    print(
        f"wrote {len(params)} loan sets, {len(forms)} conservative forms, "
        f"and {len(comparisons)} comparisons of open sets; "
        f"{337 - len(found_numbers)} boundaries need review"
    )


if __name__ == "__main__":
    write_outputs()
